"""One local ledger per checkout family. Reservations survive client and SSH failures."""
from contextlib import contextmanager
import json
from pathlib import Path
import secrets
import sqlite3

ROOT = Path(__file__).resolve().parents[1]
# Linked worktrees point at the main checkout's .git/worktrees/NAME.
gitfile = ROOT / ".git"
MAIN = ROOT
if gitfile.is_file():
    gitdir = ROOT / gitfile.read_text().strip().removeprefix("gitdir: ")
    if gitdir.parent.name == "worktrees":
        MAIN = gitdir.resolve().parents[2]
STATE = MAIN / "outputs/snellius/controller"
DONE = {"COMPLETED", "CANCELLED", "FAILED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY",
        "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED", "REJECTED"}

STATES = (DONE - {"REJECTED"}) | {"SUBMITTED", "PENDING", "RUNNING", "COMPLETING"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS budgets (
    name TEXT PRIMARY KEY, seconds INTEGER NOT NULL CHECK(seconds > 0),
    parallel INTEGER NOT NULL CHECK(parallel > 0)
);
CREATE TABLE IF NOT EXISTS jobs (
    token TEXT PRIMARY KEY, job TEXT UNIQUE, budget TEXT REFERENCES budgets(name),
    experiment TEXT NOT NULL, revision TEXT NOT NULL, args TEXT NOT NULL,
    minutes INTEGER NOT NULL CHECK(minutes > 0), state TEXT NOT NULL,
    elapsed INTEGER NOT NULL DEFAULT 0 CHECK(elapsed >= 0), node TEXT, code TEXT, info TEXT,
    checked TEXT
);
CREATE VIEW IF NOT EXISTS balances AS
SELECT b.*, coalesce(sum(j.elapsed),0) AS spent,
       coalesce(sum(CASE WHEN j.state NOT IN (%s)
                    THEN max(0,j.minutes*60-j.elapsed) ELSE 0 END),0) AS reserved
FROM budgets b LEFT JOIN jobs j ON b.name=j.budget GROUP BY b.name;
""" % ",".join(repr(s) for s in sorted(DONE))


def connect(state):
    state.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(state / "jobs.sqlite3", timeout=10)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    db.executescript(SCHEMA)
    return db


@contextmanager
def writing(db):
    with db:
        db.execute("BEGIN IMMEDIATE")
        yield


def balance(db, name):
    row = db.execute("SELECT * FROM balances WHERE name=?", (name,)).fetchone()
    if row is None:
        raise ValueError(f"No budget named {name}")
    return dict(row, available=row["seconds"] - row["spent"] - row["reserved"])


def snapshot(state=STATE):
    path = state / "jobs.sqlite3"
    if not path.exists():
        return {"budgets": [], "jobs": []}
    db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    try:
        db.execute("BEGIN")
        budgets = [balance(db, r[0]) for r in db.execute("SELECT name FROM budgets ORDER BY rowid DESC")]
        jobs = [dict(r, args=json.loads(r["args"]), info=json.loads(r["info"] or "{}"))
                for r in db.execute("SELECT * FROM jobs ORDER BY rowid DESC")]
        return dict(budgets=budgets, jobs=jobs)
    finally:
        db.close()


def reserve(db, budget, minutes):
    """Hold the entire wall limit until the agent confirms final accounting."""
    with writing(db):
        limits = balance(db, budget)
        if minutes < 1 or minutes*60 > limits["available"]:
            raise ValueError("Request must fit the remaining GPU minutes")
        active = sum(row[0] not in DONE for row in db.execute(
            "SELECT state FROM jobs WHERE budget=?", (budget,)))
        if active >= limits["parallel"]:
            raise ValueError("Budget parallel limit reached")
        token = "so" + secrets.token_hex(8)
        # Keep the existing schema so linked worktrees and old reservations coexist.
        db.execute("""INSERT INTO jobs(token,budget,experiment,revision,args,minutes,state)
                      VALUES(?,?,'','','[]',?,'RESERVED')""", (token, budget, minutes))
        return token


def record(db, token, job, state, seconds):
    with writing(db):
        row = db.execute("SELECT job,state,elapsed FROM jobs WHERE token=?", (token,)).fetchone()
        if not row or row["job"] not in (None, str(job)) or job < 1:
            raise ValueError("Unknown reservation or mismatched job")
        if row["state"] in DONE or state not in STATES or seconds < row["elapsed"]:
            raise ValueError("Invalid state or elapsed time for this reservation")
        db.execute("""UPDATE jobs SET job=?,state=?,elapsed=?,checked=datetime('now')
                      WHERE token=?""", (str(job), state, seconds, token))


def release(db, token):
    with writing(db):
        changed = db.execute("""UPDATE jobs SET state='REJECTED',checked=datetime('now')
                                WHERE token=? AND job IS NULL
                                AND state IN ('RESERVED','PLANNED','SUBMITTING')""", (token,))
        if changed.rowcount != 1:
            raise ValueError("Expected an unused reservation")
