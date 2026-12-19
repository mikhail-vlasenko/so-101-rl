"""Offline budget accounting and isolated local shell tests."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import io
import shutil
import sys
import threading
import time

import pytest

from snellius import gateway, ledger
from snellius.__main__ import main


def registry(folder):
    db = ledger.connect(folder)
    with db:
        db.execute("INSERT INTO budgets VALUES ('trial',1200,1)")
    return db


def test_parallel_and_budget(tmp_path):
    db = registry(tmp_path)
    barrier = threading.Barrier(2)

    def compete():
        other = ledger.connect(tmp_path)
        barrier.wait()
        return ledger.reserve(other, "trial", 10)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(compete) for _ in range(2)]
    winner, = [f for f in futures if not f.exception()]
    loser, = [f for f in futures if f.exception()]
    with pytest.raises(ValueError, match="parallel"):
        loser.result()
    token = winner.result()
    ledger.record(db, token, 101, "RUNNING", 80)
    assert ledger.balance(db, "trial")["reserved"] == 520
    with pytest.raises(ValueError, match="mismatched"):
        ledger.record(db, token, 102, "COMPLETED", 90)
    with pytest.raises(ValueError, match="elapsed"):
        ledger.record(db, token, 101, "COMPLETED", 70)
    with pytest.raises(ValueError, match="unused"):
        ledger.release(db, token)
    ledger.record(db, token, 101, "NODE_FAIL", 90)
    assert ledger.balance(db, "trial")["available"] == 1110
    with pytest.raises(ValueError, match="remaining"):
        ledger.reserve(db, "trial", 19)
    with pytest.raises(ValueError, match="state"):
        ledger.record(db, token, 101, "RUNNING", 100)
    token = ledger.reserve(db, "trial", 18)
    ledger.release(db, token)
    assert ledger.balance(db, "trial")["reserved"] == 0


def test_existing_reservations(tmp_path):
    db = registry(tmp_path)
    with db:
        db.execute("""INSERT INTO jobs(token,budget,experiment,revision,args,minutes,state,job)
                      VALUES('old','trial','vision','abc','[]',10,'PENDING','101')""")
    with pytest.raises(ValueError, match="parallel"):
        ledger.reserve(db, "trial", 5)
    ledger.record(db, "old", 101, "COMPLETED", 123)
    assert ledger.balance(db, "trial")["available"] == 1077


def test_local_accounting_cli(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ledger, "STATE", tmp_path)

    def cli(*args):
        monkeypatch.setattr(sys, "argv", ["snellius", *args])
        main()
        return capsys.readouterr().out.strip()

    cli("budget", "trial", "--minutes", "20", "--parallel", "1")
    token = cli("reserve", "trial", "10")
    assert token in cli("status")
    cli("record", token, "42", "SUBMITTED", "0")
    cli("record", token, "42", "COMPLETED", "42")
    assert '"available": 1158' in cli("status")
    unused = cli("reserve", "trial", "5")
    with pytest.raises(SystemExit):
        cli("release", unused)
    assert '"reserved": 300' in cli("status")
    cli("release", unused, "--confirmed-not-submitted")
    assert '"reserved": 0' in cli("status")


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
    shell = partial(gateway.shell, tmp_path)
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


def test_read_only_cluster_view(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from panel.app import create_app

    monkeypatch.setattr(ledger, "STATE", tmp_path)
    with TestClient(create_app()) as client:
        assert "No GPU budgets" in client.get("/cluster").text
        db = registry(tmp_path)
        token = ledger.reserve(db, "trial", 10)
        ledger.record(db, token, 101, "RUNNING", 80)
        page = client.get("/cluster")
        assert token in page.text and "RUNNING" in page.text
        assert client.post("/cluster").status_code == 405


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
    assert [line for _, line in calls if line] == ["pwd", "\r"]
    assert [args[1] for args, _ in calls if args[0] == "paste-buffer"] == ["-dp", "-d"]
    assert all(args[0] != "send-keys" for args, _ in calls)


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
