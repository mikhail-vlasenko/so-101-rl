"""No cluster access. Requests, protocol framing and budget races use local fixtures."""
import base64
from concurrent.futures import ThreadPoolExecutor
import re
import subprocess
import sys
import threading

import pytest
import yaml

from snellius import gateway, ledger, remote
from snellius.__main__ import run, sync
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
        return remote.dispatch(dict(op=op, **fields))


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


def test_wire_protocol(tmp_path):
    repo = tmp_path / "so-101-rl"
    repo.mkdir()
    log = "output\n" * 100
    (repo / "slurm-42.log").write_text(log)
    payload = base64.b64encode(b'{"op":"logs","job":"42"}').decode()
    run = subprocess.run([sys.executable, "-I", "-", "abc", payload], input=gateway.SOURCE.read_bytes(),
                         env={"HOME": str(tmp_path)}, capture_output=True, check=True)
    match = re.fullmatch(r"SO101-abc:(\S+):(\w+):END", run.stdout.decode().strip())
    assert gateway.decode(match[1], match[2]) == log
    with pytest.raises(ValueError, match="Corrupt"):
        gateway.decode(match[1], "0"*64)


def test_case_sync_and_short_read(tmp_path, monkeypatch):
    monkeypatch.setattr(remote, "OUTPUT", tmp_path / "remote")
    root = remote.folder("42", "area-64")
    root.mkdir(parents=True)
    (root / "final.pt").write_bytes(b"weights")
    log = root / "train.jsonl"
    log.write_text('{"iteration":3}\n'*900+'{"iteration":')
    assert remote.summary("42", "area-64")["latest"] == {"iteration": 3}
    dest = tmp_path / "local"
    assert sync(Fake(), "42", "area-64", dest) == ["train.jsonl"]
    assert (dest / log.name).read_bytes() == log.read_bytes()
    with pytest.raises(ValueError):
        remote.folder("42", "../other")
    with pytest.raises(KeyError):
        remote.dispatch(dict(op="read", job="42", case="area-64", file="final.pt", offset=0))


def test_sbatch_argv_and_sacct(monkeypatch):
    commands = []
    token = "so"+"a"*16

    def fake(*args, stdin=None):
        commands.append((list(args), stdin))
        if args[:2] == ("git", "show"):
            return (ledger.ROOT / "snellius/wrist.sbatch").read_text()
        if args[0] == "sbatch":
            return "423;snellius"
        if args[0] == "sacct":
            return f"423|{token}|CANCELLED by 1|140|gcn1|0:15"
        return ""

    monkeypatch.setattr(remote, "command", fake)
    spec = dict(token=token, revision="a"*40, minutes=12, overrides=["wrist.size=32"], test=True)
    assert remote.submission(spec) == "validated"
    assert "--test-only" in commands[-1][0]
    assert remote.submission(dict(spec, test=False)) == "423"
    args, script = commands[-1]
    assert "--test-only" not in args and "--no-requeue" in args
    assert "--time=12" in args and "--gpus-per-node=1" in args
    assert args[-2:] == ["a"*40, "wrist.size=32"]
    assert "git checkout" in script
    assert remote.accounting(["423"], None)[0]["state"] == "CANCELLED"
    with pytest.raises(ValueError, match="name changed"):
        remote.dispatch(dict(op="cancel", token=token, job="423"))
    assert commands[-1][0][0] != "scancel"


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
