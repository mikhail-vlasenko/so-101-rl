"""No cluster access. Shell commands, prompt detection and budget races use local fixtures."""
from concurrent.futures import ThreadPoolExecutor
import io
import shlex
import shutil
import sys
import threading
import time

import pytest
import yaml

from snellius import gateway, ledger, commands
from snellius.__main__ import main, run, sync
from snellius.plan import plan


class Fake:
    def __init__(self):
        self.submissions = []
        self.rows = []
        self.cancelled = []

    def request(self, op, **fields):
        if op == "submit":
            self.submissions.append(fields)
            job = str(100+len(self.submissions))
            self.rows.append(dict(job=job, token=fields["token"], state="PENDING",
                                  elapsed=0, node="", exit_code="0:0"))
            return job
        if op == "account":
            return [r for r in self.rows if r["job"] in fields["ids"] or r["token"] == fields["token"]]
        if op == "summary":
            return {"latest": None}
        if op == "cancel":
            self.cancelled.append(fields["job"])
            return fields["job"]
        raise AssertionError(op)


def registry(folder):
    db = ledger.connect(folder)
    with db:
        db.execute("INSERT INTO budgets VALUES ('trial',1200,1)")
    ledger.enqueue(db, "trial", "vision", "a"*40, [["wrist.size=32"], ["wrist.size=64"]], 10)
    return db


def test_parallel_and_budget(tmp_path):
    db = registry(tmp_path)
    fake = Fake()
    with pytest.raises(ValueError, match="exceeds"):
        ledger.enqueue(db, "trial", "another", "b"*40, [[]], 1)
    barrier = threading.Barrier(2)

    def compete():
        other = ledger.connect(tmp_path)
        barrier.wait()
        ledger.dispatch(other, fake, "vision")
        other.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(compete) for _ in range(2)]
        for future in futures:
            future.result()
    assert len(fake.submissions) == 1
    fake.rows[0].update(state="RUNNING", elapsed=80)
    ledger.refresh(db, fake, "vision")
    assert ledger.balance(db, "trial")["reserved"] == 1120
    assert ledger.balance(db, "trial")["available"] == 0
    fake.rows[0].update(state="NODE_FAIL", elapsed=90)
    ledger.refresh(db, fake, "vision")
    assert ledger.balance(db, "trial")["available"] == 510
    assert len(ledger.jobs(db, "vision")) == 2
    assert len(fake.submissions) == 1
    ledger.dispatch(db, fake, "vision")
    assert fake.submissions[-1]["overrides"] == ["wrist.size=64"]
    ledger.cancel(db, fake, "102")
    assert fake.cancelled == ["102"]
    assert ledger.balance(db, "trial")["reserved"] == 600
    fake.rows[1].update(state="CANCELLED")
    ledger.refresh(db, fake, "vision")
    assert ledger.snapshot(tmp_path)["budgets"][0]["reserved"] == 0


def test_lost_reply_is_never_resubmitted(tmp_path):
    db = registry(tmp_path)
    fake = Fake()
    lost = ledger.claim(db, "vision")
    with pytest.raises(RuntimeError, match="Unconfirmed"):
        ledger.refresh(db, fake, "vision")
    ledger.dispatch(db, fake, "vision")
    assert fake.submissions == []
    fake.request("submit", token=lost["token"])
    ledger.refresh(db, fake, "vision")
    assert ledger.jobs(db, "vision")[0]["job"] == "101"
    assert ledger.balance(db, "trial")["available"] == 0
    with pytest.raises(ValueError, match="identity"):
        ledger.record(db, dict(fake.rows[0], job="999"), {})
    ledger.cancel(db, fake, ledger.jobs(db, "vision")[1]["token"])
    assert fake.cancelled == []


def test_plan_pins_git_and_expands_grid(tmp_path):
    example = ledger.ROOT / "snellius/example.yaml"
    result = plan(example)
    assert len(result["rev"]) == 40
    assert len(result["cases"]) == 2
    spec = yaml.safe_load(example.read_text())
    spec["base"]["wrist.ppo.batch"] = 17
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(spec))
    with pytest.raises(ValueError, match="partition"):
        plan(bad)
    spec["retry_infrastructure"] = True
    bad.write_text(yaml.safe_dump(spec))
    with pytest.raises(ValueError, match="Expected exactly"):
        plan(bad)


def test_pane_requires_idle_login():
    assert gateway.PROMPT.search("user@int5 ~/so-101-rl master 7s\n❯\n\n")
    for pane in ("Password:", "Select a system", "user@desktop ~\n❯", "me@int1 ~\n❯ typing"):
        assert not gateway.PROMPT.search(pane)


@pytest.fixture
def local_pane(tmp_path, monkeypatch):
    if not shutil.which("tmux") or not shutil.which("zsh"):
        pytest.skip("needs tmux and zsh")
    monkeypatch.setattr(gateway, "TMUX", ["tmux", "-S", str(tmp_path / "test.sock"), "-f", "/dev/null"])
    pane = gateway.tmux("new-session", "-dP", "-F", "#{pane_id}", "-x", "72", "-y", "16",
                        "-s", "snellius", "zsh", "-f").strip()
    try:
        gateway.tmux("send-keys", "-t", pane, "-l", "PROMPT=$'\\nuser@int5 %~\\n❯ '")
        gateway.tmux("send-keys", "-t", pane, "Enter")
        for _ in range(50):
            if gateway.PROMPT.search(gateway.capture(pane)):
                break
            time.sleep(0.05)
        assert gateway.PROMPT.search(gateway.capture(pane)), gateway.capture(pane)
        with pytest.raises(RuntimeError, match="SSH"):
            gateway.find_pane()
        monkeypatch.setattr(gateway, "find_pane", lambda: pane)
        yield pane
    finally:
        gateway.tmux("kill-server")


def test_plain_shell(local_pane, tmp_path):
    shell = gateway.Gateway(tmp_path).shell
    assert shell("cd /tmp") == ""
    assert shell("pwd") == "/tmp"
    assert shell("pwd") == "/tmp"
    assert shell("echo hello | tr a-z A-Z") == "HELLO"
    assert shell("echo " + "x"*180) == "x"*180
    assert shell("echo problem >&2; false") == "problem"
    assert shell("echo $?") == "1"
    assert shell("seq 1 50").splitlines() == list(map(str, range(1, 51)))
    transcript = gateway.capture(local_pane)
    assert "❯ pwd\n/tmp" in transcript
    assert "❯ echo hello | tr a-z A-Z\nHELLO" in transcript
    assert transcript[transcript.index("❯ cd /tmp"):].count("❯ ") == 8
    assert shell("echo done ;") == "done"
    gateway.tmux("send-keys", "-t", local_pane, "-l", "unfinished")
    with pytest.raises(RuntimeError, match="idle"):
        shell("pwd")
    for bad in ("pwd\nls", "x"*1025, "echo \x03"):
        with pytest.raises(ValueError):
            shell(bad)


def test_case_sync(tmp_path):
    root = tmp_path / "download"
    root.mkdir()
    (root / "final.pt").write_bytes(b"weights")
    log = root / "train.jsonl"
    log.write_text('{"iteration":3}\n')
    dest = tmp_path / "local"
    assert sync(root, dest) == ["train.jsonl"]
    assert (dest / log.name).read_bytes() == log.read_bytes()
    with pytest.raises(ValueError):
        commands.case_name("../other")


def test_sbatch_argv_and_sacct():
    lines = []
    token = "so"+"a"*16

    def fake(line):
        lines.append(line)
        if line.startswith("git show"):
            return "423;snellius"
        if line.startswith("sacct"):
            return f"423|{token}|CANCELLED by 1|140|gcn1|0:15"
        if line == "echo $?":
            return "0"
        return ""

    spec = dict(token=token, revision="a"*40, minutes=12, overrides=["wrist.size=[32,64]"], test=True)
    assert commands.submission(fake, spec) == "validated"
    assert "--test-only" in lines[-2]
    assert commands.submission(fake, dict(spec, test=False)) == "423"
    args = shlex.split(lines[-1])
    assert "--test-only" not in args and "--no-requeue" in args
    assert "--time=12" in args and "--gpus-per-node=1" in args
    assert args[-2:] == ["a"*40, "wrist.size=[32,64]"]
    assert commands.accounting(fake, ["423"], None)[0]["state"] == "CANCELLED"
    with pytest.raises(ValueError, match="name changed"):
        commands.dispatch(fake, "cancel", dict(token=token, job="423"))
    assert not any(line.startswith("scancel") for line in lines)


def test_read_only_cluster_view(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from panel.app import create_app

    monkeypatch.setattr(ledger, "STATE", tmp_path)
    with TestClient(create_app()) as client:
        assert "No tracked experiments" in client.get("/cluster").text
        db = registry(tmp_path)
        fake = Fake()
        ledger.dispatch(db, fake, "vision")
        ledger.record(db, fake.rows[0], {"latest": {"steps": 64, "sps": 29000, "success": 0.6}})
        page = client.get("/cluster")
        assert "29,000" in page.text and "60.0%" in page.text
        assert client.post("/cluster").status_code == 405


def test_failure_stops_dispatch_until_acknowledged(tmp_path):
    db = registry(tmp_path)
    fake = Fake()
    run(db, fake, "vision", False)
    fake.rows[0].update(state="FAILED", exit_code="1:0")
    with pytest.raises(RuntimeError, match="FAILED"):
        run(db, fake, "vision", True)
    assert len(fake.submissions) == 1
    run(db, fake, "vision", False, acknowledge=True)
    assert fake.submissions[-1]["overrides"] == ["wrist.size=64"]


def test_manual_release_requires_no_matching_job(tmp_path):
    db = registry(tmp_path)
    fake = Fake()
    token = ledger.claim(db, "vision")["token"]
    fake.request("submit", token=token)
    with pytest.raises(ValueError, match="Slurm record"):
        ledger.release_unsubmitted(db, fake, token)
    assert ledger.balance(db, "trial")["reserved"] == 1200
    ledger.release_unsubmitted(db, Fake(), token)
    assert ledger.balance(db, "trial")["reserved"] == 600


def test_panel_displays_synced_case_without_a_ledger(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from panel.app import create_app

    monkeypatch.setattr(ledger, "STATE", tmp_path)
    folder = tmp_path / "results/42/area-128"
    folder.mkdir(parents=True)
    (folder / "train.jsonl").write_text('{"seconds":2,"steps":100,"sps":50,"success":0.25}\n')
    with TestClient(create_app()) as client:
        page = client.get("/cluster")
        assert "42/area-128" in page.text and "25.0%" in page.text
        assert "<polyline" in page.text


def test_timeout_never_resends_or_reads_an_old_reply(monkeypatch):
    before = "user@int1 ~\n❯ pwd\n/home/user\nuser@int1 ~\n❯"
    calls = []
    monkeypatch.setattr(gateway, "capture", lambda pane: before)
    monkeypatch.setattr(gateway, "tmux", lambda *args, stdin=None: calls.append((args, stdin)))
    with pytest.raises(TimeoutError):
        gateway.execute("%1", "pwd", timeout=0.01)
    assert [line for _, line in calls if line] == ["pwd"]
    assert sum(args[-1] == "Enter" for args, _ in calls) == 1


def test_results_and_logs_are_plain_commands():
    calls = []

    def shell(line):
        calls.append(line)
        if "find " in line:
            return "final.pt\neval/metrics.json\ntrain.jsonl\narea-32/train.jsonl"
        return '{"steps": 64}'

    result = commands.summary(shell, "42", "")
    assert result == dict(latest={"steps": 64}, checkpoints=["final.pt"],
                          evaluations=["eval/metrics.json"], cases=["area-32"])
    assert calls[-1] == "tail -n 1 ~/so-101-rl/outputs/wrist/snellius-42/train.jsonl"
    commands.dispatch(shell, "logs", {"job": "42"})
    assert calls[-1] == "tail -n 40 ~/so-101-rl/slurm-42.log"


def test_shell_cli(local_pane, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ledger, "STATE", tmp_path)
    monkeypatch.setattr(sys, "argv", ["snellius", "shell", "echo hello"])
    main()
    assert capsys.readouterr().out == "hello\n"
    monkeypatch.setattr(sys, "argv", ["snellius", "shell"])
    monkeypatch.setattr(sys, "stdin", io.StringIO("cd /tmp\npwd\necho world\n"))
    main()
    assert capsys.readouterr().out == "/tmp\nworld\n"
    assert gateway.capture(local_pane).endswith("❯ echo world\nworld\n\nuser@int5 /tmp\n❯")
