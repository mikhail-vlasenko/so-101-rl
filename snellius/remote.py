"""One request on the login node. Standard library only, no persistent service."""
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
import traceback
import zlib

REPO = Path.home() / "so-101-rl"
OUTPUT = REPO / "outputs/wrist"
CHUNK = 8192
MAX_FILE = 2 * 1024 * 1024


def command(*args, stdin=None):
    proc = subprocess.run(args, cwd=REPO, input=stdin, text=True, capture_output=True,
                          timeout=45, env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
    if proc.returncode:
        raise RuntimeError(f"{args[0]} exited {proc.returncode}: {proc.stderr[-1800:]}")
    return proc.stdout.strip()


def check(value, pattern):
    if not isinstance(value, str) or not re.fullmatch(pattern, value):
        raise ValueError(f"Invalid argument {value!r}")
    return value


def job_number(value):
    return check(value, r"[1-9][0-9]*")


def submission(req):
    rev = check(req["revision"], "[0-9a-f]{40}")
    name = check(req["token"], "so[0-9a-f]{16}")
    minutes = req["minutes"]
    if type(minutes) is not int or minutes < 1:
        raise ValueError("Invalid wall time")
    command("git", "fetch", "--quiet", "--no-tags", "origin", rev)
    script = command("git", "show", rev + ":snellius/wrist.sbatch")
    if "#SBATCH --gpus-per-node=1" not in script or "#SBATCH --nodes=1" not in script:
        raise ValueError("Expected the single-GPU wrist script")
    args = ["sbatch", "--parsable", "--no-requeue", "--nodes=1", "--gpus-per-node=1",
            "--partition=gpu_a100", "--time=" + str(minutes), "--job-name=" + name]
    if req["test"]:
        args.append("--test-only")
    for arg in req["overrides"]:
        check(arg, r"wrist\.[a-zA-Z0-9_.]+=.*")
    result = command(*args, "/dev/stdin", rev, *req["overrides"], stdin=script + "\n")
    return "validated" if req["test"] else job_number(result.split(";")[0])


def accounting(ids, token):
    fields = "JobIDRaw,JobName%64,State%32,ElapsedRaw,NodeList,ExitCode"
    if token:
        where = ["--name", check(token, "so[0-9a-f]{16}"), "-S", "now-30days"]
    else:
        if not ids:
            raise ValueError("Expected job numbers")
        where = ["-j", ",".join(job_number(i) for i in ids)]
    rows = []
    for line in command("sacct", "-X", "-n", "-P", "-o", fields, *where).splitlines():
        job, name, state, elapsed, node, code = line.split("|")
        if token and name != token:
            continue
        rows.append(dict(job=job_number(job), token=name, state=state.split()[0],
                         elapsed=int(elapsed), node=node, exit_code=code))
    return rows


def tail(path, size):
    with path.open("rb") as stream:
        stream.seek(max(0, os.fstat(stream.fileno()).st_size - size))
        return stream.read().decode(errors="replace")


def folder(job, case):
    root = OUTPUT / ("snellius-" + job_number(job))
    if case:
        root = root / check(case, r"[\w][\w.,-]*")
    if not root.resolve().is_relative_to(OUTPUT.resolve()):
        raise ValueError("Run outside wrist outputs")
    return root


def summary(job, case):
    root = folder(job, case)
    log = REPO / f"slurm-{job}.log"
    train = root / "train.jsonl"
    updated = max((p.stat().st_mtime for p in (log, train) if p.is_file()), default=None)
    row = None
    if train.is_file():
        lines = tail(train, 16384).split("\n")[:-1]
        if lines:
            row = json.loads(lines[-1])
    return dict(latest=row, idle_seconds=int(time.time()-updated) if updated else None,
                checkpoints=sorted(p.name for p in root.glob("*.pt")),
                evaluations=sorted(str(p.relative_to(root)) for p in root.glob("eval*/metrics.json")),
                cases=sorted(p.parent.name for p in root.glob("*/train.jsonl")))


def artifacts(root):
    paths = [root / n for n in ("config.yaml", "train.jsonl", "commit.txt", "command.sh")]
    paths.extend(root.glob("eval*/metrics.json"))
    return {str(p.relative_to(root)): p for p in paths
            if p.is_file() and p.resolve().is_relative_to(root.resolve())}


def dispatch(req):
    op = req["op"]
    if op == "ping":
        return dict(host=socket.getfqdn(), revision=command("git", "rev-parse", "HEAD"),
                    queue=command("squeue", "--me", "-h", "-o", "%i|%j|%T|%M|%R").splitlines())
    if op == "submit":
        return submission(req)
    if op == "account":
        return accounting(req["ids"], req["token"])
    job = job_number(req["job"])
    case = req.get("case", "")
    if op == "cancel":
        token = check(req["token"], "so[0-9a-f]{16}")
        if command("squeue", "--me", "-h", "-j", job, "-o", "%j") != token:
            raise ValueError("Job is no longer active or name changed")
        command("scancel", job)
        return job
    if op == "summary":
        return summary(job, case)
    if op == "logs":
        return tail(REPO / f"slurm-{job}.log", 8192)
    root = folder(job, case)
    files = artifacts(root)
    if op == "manifest":
        return {key: p.stat().st_size for key, p in files.items()}
    if op == "read":
        path = files[req["file"]]
        size = path.stat().st_size
        offset = req["offset"]
        if not 0 <= offset < size <= MAX_FILE:
            raise ValueError("Use Open OnDemand Files for large artifacts")
        with path.open("rb") as stream:
            stream.seek(offset)
            return base64.b64encode(stream.read(CHUNK)).decode()
    raise ValueError(f"Unknown operation {op}")


def main():
    key, payload = sys.argv[1:]
    result = {}
    try:
        result["value"] = dispatch(json.loads(base64.b64decode(payload, validate=True)))
    finally:
        if "value" not in result:
            result["error"] = traceback.format_exc()[-2400:]
        data = zlib.compress(json.dumps(result, allow_nan=False).encode())
        print(f"SO101-{key}:{base64.b64encode(data).decode()}:{hashlib.sha256(data).hexdigest()}:END",
              flush=True)


if __name__ == "__main__":
    main()
