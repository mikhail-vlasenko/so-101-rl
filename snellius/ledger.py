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


def enqueue(db, budget, name, rev, cases, minutes):
    with writing(db):
        if db.execute("SELECT 1 FROM jobs WHERE experiment=?", (name,)).fetchone():
            raise ValueError("Experiment already exists. Use resume to dispatch remaining cases.")
        if len(cases)*minutes*60 > balance(db, budget)["available"]:
            raise ValueError("Sweep exceeds unreserved GPU time")
        for args in cases:
            db.execute("""INSERT INTO jobs(token,budget,experiment,revision,args,minutes,state)
                          VALUES(?,?,?,?,?,?,'PLANNED')""",
                       ("so"+secrets.token_hex(8), budget, name, rev, json.dumps(args), minutes))


def jobs(db, experiment):
    rows = db.execute("SELECT * FROM jobs WHERE experiment=? ORDER BY rowid", (experiment,)).fetchall()
    if not rows:
        raise ValueError(f"No such experiment {experiment}")
    return rows


def claim(db, experiment):
    # Commit the unique Slurm name before any I/O. A lost acknowledgement must
    # never make a second worker think the same case is ready to submit.
    with writing(db):
        rows = jobs(db, experiment)
        budget = rows[0]["budget"]
        limits = balance(db, budget)
        active = [r[0] for r in db.execute("SELECT state FROM jobs WHERE budget=?", (budget,))
                  if r[0] not in DONE and r[0] != "PLANNED"]
        if len(active) >= limits["parallel"] or limits["available"] < 0:
            return None
        for row in rows:
            if row["state"] == "PLANNED":
                db.execute("UPDATE jobs SET state='SUBMITTING' WHERE token=?", (row["token"],))
                return row
    return None


def dispatch(db, gateway, experiment):
    while row := claim(db, experiment):
        job = gateway.request("submit", revision=row["revision"], token=row["token"],
                              minutes=row["minutes"], overrides=json.loads(row["args"]),
                              test=False)
        with writing(db):
            db.execute("UPDATE jobs SET job=?,state='SUBMITTED' WHERE token=? AND state='SUBMITTING'",
                       (job, row["token"]))


def record(db, result, info):
    with writing(db):
        row = db.execute("SELECT * FROM jobs WHERE token=?", (result["token"],)).fetchone()
        if not row or row["job"] not in (None, result["job"]):
            raise ValueError("Unexpected Slurm job identity")
        if row["state"] in DONE or row["state"] == "PLANNED":
            return
        state = result["state"]
        db.execute("""UPDATE jobs SET job=?, state=?, elapsed=max(elapsed,?), node=?, code=?, info=?,
                      checked=datetime('now') WHERE token=?""",
                   (result["job"], state, result["elapsed"], result["node"], result["exit_code"],
                    json.dumps(info), row["token"]))


def refresh(db, gateway, experiment):
    rows = [r for r in jobs(db, experiment) if r["state"] not in DONE and r["state"] != "PLANNED"]
    ids = [r["job"] for r in rows if r["job"]]
    results = []
    for i in range(0, len(ids), 12):
        results.extend(gateway.request("account", ids=ids[i:i+12], token=None))
    for row in rows:
        if not row["job"]:
            matches = gateway.request("account", ids=[], token=row["token"])
            if len(matches) != 1:
                raise RuntimeError(f"Unconfirmed submission {row['token']}. Reservation held. Check Slurm.")
            results.extend(matches)
    for result in results:
        info = {}
        if result["state"] in ("RUNNING", "COMPLETED"):
            info = gateway.request("summary", job=result["job"])
        record(db, result, info)


def cancel(db, gateway, token):
    with writing(db):
        row = db.execute("SELECT * FROM jobs WHERE token=? OR job=?", (token, token)).fetchone()
        if not row or row["state"] in DONE:
            raise ValueError("Expected a live controller job or planned token")
        if row["state"] == "PLANNED":
            db.execute("UPDATE jobs SET state='CANCELLED' WHERE token=?", (row["token"],))
            return
        if not row["job"]:
            raise ValueError("Reconcile this submission first")
    gateway.request("cancel", job=row["job"], token=row["token"])


def release_unsubmitted(db, gateway, token):
    """Only after the operator has verified that sbatch did not accept the request."""
    if gateway.request("account", ids=[], token=token):
        raise ValueError("This name has a Slurm record. Refresh the experiment.")
    with writing(db):
        changed = db.execute("""UPDATE jobs SET state='REJECTED'
                                WHERE token=? AND job IS NULL AND state='SUBMITTING'""", (token,))
        if changed.rowcount != 1:
            raise ValueError("Expected an unconfirmed submission token")
