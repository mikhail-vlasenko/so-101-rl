"""Local command interface. Only submit and resume can dispatch work."""
import argparse
import base64
import json
import os
from pathlib import Path
import secrets
import tempfile
import time

from snellius import ledger
from snellius.gateway import Gateway
from snellius.plan import plan
from snellius.remote import MAX_FILE


def print_json(value):
    print(json.dumps(value, indent=2), flush=True)


def sync(gateway, job, case, destination):
    files = gateway.request("manifest", job=job, case=case)
    if not files:
        raise ValueError("No matching metrics. Check the job number and case with results.")
    if any(n > MAX_FILE for n in files.values()):
        raise ValueError("Use Open OnDemand Files for large artifacts")
    for name, size in files.items():
        path = (destination / name).resolve()
        if not path.is_relative_to(destination.resolve()):
            raise ValueError("Unsafe artifact path")
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            part = Path(tmp) / "download"
            with part.open("wb") as stream:
                while stream.tell() < size:
                    chunk = gateway.request("read", job=job, case=case, file=name, offset=stream.tell())
                    data = base64.b64decode(chunk, validate=True)
                    if not data:
                        raise ValueError("Incomplete download")
                    stream.write(data[:size-stream.tell()])
            os.replace(part, path)
    return list(files)


def run(db, gateway, name, watch, acknowledge=False):
    seen = {r["token"] for r in ledger.jobs(db, name) if acknowledge and r["state"] in ledger.DONE}
    while True:
        ledger.refresh(db, gateway, name)
        for row in ledger.jobs(db, name):
            if row["state"] in ledger.DONE - {"COMPLETED"} and row["token"] not in seen:
                raise RuntimeError(f"{row['job'] or row['token']} ended {row['state']} "
                                   f"({row['code']}). Inspect before resuming the remaining cases.")
        ledger.dispatch(db, gateway, name)
        rows = ledger.jobs(db, name)
        for row in rows:
            print(row["job"] or row["token"], row["state"], row["elapsed"], row["args"], flush=True)
        if not watch or all(r["state"] in ledger.DONE for r in rows):
            break
        time.sleep(60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("connect", help="Fetch the helper in the signed-in pane and verify access")
    commands.add_parser("queue", help="Check login and live Slurm queue")
    commands.add_parser("status", help="Show the local ledger, or query one Slurm ID").add_argument(
        "job", type=int, nargs="?")
    grant = commands.add_parser("budget")
    grant.add_argument("name")
    grant.add_argument("--minutes", type=int)
    grant.add_argument("--parallel", type=int)
    for name in ("plan", "check", "submit"):
        sub = commands.add_parser(name)
        sub.add_argument("spec", type=Path)
        if name == "submit":
            sub.add_argument("--watch", action="store_true")
    for name in ("resume", "refresh"):
        sub = commands.add_parser(name)
        sub.add_argument("name")
        if name == "resume":
            sub.add_argument("--watch", action="store_true")
            sub.add_argument("--acknowledge-failures", action="store_true")
    for name in ("logs", "results", "sync"):
        sub = commands.add_parser(name)
        sub.add_argument("job", type=int)
        if name != "logs":
            sub.add_argument("--case", default="")
    commands.add_parser("cancel").add_argument("job")
    release = commands.add_parser("release", help="Release an unaccepted submission after manual verification")
    release.add_argument("token")
    release.add_argument("--confirmed-not-submitted", action="store_true", required=True)
    args = parser.parse_args()
    action = args.command
    gateway = Gateway(ledger.STATE)
    if action == "status":
        if args.job is None:
            print_json(ledger.snapshot())
        else:
            print_json(gateway.request("account", ids=[str(args.job)], token=None))
    elif action in ("connect", "queue"):
        print_json(gateway.request("connect" if action == "connect" else "ping"))
    elif action == "logs":
        print(gateway.request("logs", job=str(args.job)))
    elif action in ("results", "sync"):
        job = str(args.job)
        result = gateway.request("summary", job=job, case=args.case)
        if action == "sync":
            dest = ledger.STATE / "results" / job / args.case
            result["files"] = sync(gateway, job, args.case, dest)
            result["destination"] = str(dest)
        print_json(result)
    elif action in ("plan", "check", "submit"):
        spec = plan(args.spec)
        print_json(dict(spec, maximum_minutes=len(spec["cases"])*spec["minutes"]))
        if action == "plan":
            return
        gateway.request("submit", revision=spec["rev"], token="so"+secrets.token_hex(8),
                        minutes=spec["minutes"], overrides=spec["cases"][0],
                        test=True)
        if action == "check":
            print("Slurm test-only validation passed")
            return
        db = ledger.connect(ledger.STATE)
        ledger.enqueue(db, spec["budget"], spec["name"], spec["rev"], spec["cases"], spec["minutes"])
        run(db, gateway, spec["name"], args.watch)
    else:
        db = ledger.connect(ledger.STATE)
        if action == "budget":
            if args.minutes is not None or args.parallel is not None:
                if not args.minutes or not args.parallel or min(args.minutes, args.parallel) < 1:
                    parser.error("Budget creation needs positive --minutes and --parallel")
                with db:
                    db.execute("INSERT INTO budgets VALUES (?,?,?)", (args.name, args.minutes*60, args.parallel))
            print_json(ledger.balance(db, args.name))
        elif action == "cancel":
            ledger.cancel(db, gateway, args.job)
        elif action == "release":
            ledger.release_unsubmitted(db, gateway, args.token)
        elif action == "refresh":
            ledger.refresh(db, gateway, args.name)
            print_json(ledger.snapshot())
        elif action == "resume":
            run(db, gateway, args.name, args.watch, args.acknowledge_failures)


if __name__ == "__main__":
    main()
