"""Plain Snellius shell and offline single-GPU accounting."""
import argparse
import json
import sys

from snellius import gateway, ledger


def shell(line):
    if line is not None:
        print(gateway.shell(ledger.STATE, line))
        return
    while True:
        try:
            line = input("❯ " if sys.stdin.isatty() else "")
        except EOFError:
            return
        if line.strip():
            output = gateway.shell(ledger.STATE, line)
            if output:
                print(output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("shell", help="Run a quoted command or read until EOF").add_argument(
        "line", nargs="?")
    commands.add_parser("status", help="List local budgets and reservations")
    grant = commands.add_parser("budget", help="Create a shared GPU allowance")
    grant.add_argument("name")
    grant.add_argument("--minutes", type=int, required=True)
    grant.add_argument("--parallel", type=int, required=True)
    reserve = commands.add_parser("reserve", help="Reserve one job and print its Slurm name")
    reserve.add_argument("name")
    reserve.add_argument("minutes", type=int)
    record = commands.add_parser("record", help="Record a Slurm ID, state and elapsed seconds")
    record.add_argument("token")
    record.add_argument("job", type=int)
    record.add_argument("state", choices=sorted(ledger.STATES))
    record.add_argument("seconds", type=int)
    release = commands.add_parser("release", help="Free a verified unused reservation")
    release.add_argument("token")
    release.add_argument("--confirmed-not-submitted", action="store_true", required=True)
    args = parser.parse_args()
    if args.command == "shell":
        shell(args.line)
    elif args.command == "status":
        data = ledger.snapshot(ledger.STATE)
        for budget in data["budgets"]:
            print(json.dumps(budget))
        for row in data["jobs"]:
            print(row["budget"], row["token"], row["job"] or "-", row["state"],
                  f"{row['elapsed']}s / {row['minutes']}min")
    else:
        db = ledger.connect(ledger.STATE)
        if args.command == "budget":
            with db:
                db.execute("INSERT INTO budgets VALUES (?,?,?)", (args.name, args.minutes*60, args.parallel))
        elif args.command == "reserve":
            print(ledger.reserve(db, args.name, args.minutes))
        elif args.command == "record":
            ledger.record(db, args.token, args.job, args.state, args.seconds)
        elif args.command == "release":
            ledger.release(db, args.token)


if __name__ == "__main__":
    main()
