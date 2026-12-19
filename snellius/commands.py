"""Build ordinary shell commands locally and interpret their visible output."""
import json
import re
import shlex

REPO = "~/so-101-rl"


def check(value, pattern):
    if not isinstance(value, str) or not re.fullmatch(pattern, value):
        raise ValueError(f"Invalid argument {value!r}")
    return value


def job_number(value):
    return check(value, r"[1-9][0-9]*")


def case_name(value):
    return check(value, r"[\w][\w.,-]*") if value else ""


def checked(shell, command):
    output = shell(command)
    status = shell("echo $?")
    if status != "0":
        raise RuntimeError(f"{command} exited {status}\n{output}")
    return output


def submission(shell, req):
    rev = check(req["revision"], "[0-9a-f]{40}")
    name = check(req["token"], "so[0-9a-f]{16}")
    minutes = req["minutes"]
    if type(minutes) is not int or minutes < 1:
        raise ValueError("Invalid wall time")
    args = ["sbatch", "--parsable", "--no-requeue", "--nodes=1", "--gpus-per-node=1",
            "--partition=gpu_a100", "--time=" + str(minutes), "--job-name=" + name]
    if req["test"]:
        args.append("--test-only")
    for arg in req["overrides"]:
        check(arg, r"wrist\.[a-zA-Z0-9_.]+=.*")
    args.extend(["/dev/stdin", rev, *req["overrides"]])
    checked(shell, f"cd {REPO} && git fetch -q origin {rev}")
    command = f"git show {rev}:snellius/wrist.sbatch | " + shlex.join(args)
    if req["test"]:
        checked(shell, command)
        return "validated"
    return job_number(shell(command).split(";")[0])


def accounting(shell, ids, token):
    fields = "JobIDRaw,JobName%64,State%32,ElapsedRaw,NodeList,ExitCode"
    if token:
        where = ["--name", check(token, "so[0-9a-f]{16}"), "-S", "now-30days"]
    else:
        if not ids:
            raise ValueError("Expected job numbers")
        where = ["-j", ",".join(job_number(i) for i in ids)]
    rows = []
    for line in shell(shlex.join(["sacct", "-XnP", "-o", fields, *where])).splitlines():
        job, name, state, elapsed, node, code = line.split("|")
        if token and name != token:
            continue
        rows.append(dict(job=job_number(job), token=name, state=state.split()[0],
                         elapsed=int(elapsed), node=node, exit_code=code))
    return rows


def summary(shell, job, case):
    root = f"{REPO}/outputs/wrist/snellius-{job_number(job)}"
    if case:
        root += "/" + case_name(case)
    files = shell(f"test -d {root} && find {root} -maxdepth 2 -type f -printf '%P\\n'")
    paths = sorted(files.splitlines())
    last = shell(f"tail -n 1 {root}/train.jsonl") if "train.jsonl" in paths else ""
    latest = json.loads(last) if last else None
    return dict(latest=latest,
                checkpoints=[p for p in paths if "/" not in p and p.endswith(".pt")],
                evaluations=[p for p in paths if re.fullmatch(r"eval[^/]*/metrics.json", p)],
                cases=[p.split("/")[0] for p in paths if p.endswith("/train.jsonl")])


def dispatch(shell, op, req):
    if op == "submit":
        return submission(shell, req)
    if op == "account":
        return accounting(shell, req["ids"], req["token"])
    job = job_number(req["job"])
    if op == "cancel":
        token = check(req["token"], "so[0-9a-f]{16}")
        if shell(f"squeue --me -h -j {job} -o %j") != token:
            raise ValueError("Job is no longer active or name changed")
        checked(shell, f"scancel {job}")
        return job
    if op == "summary":
        return summary(shell, job, req.get("case", ""))
    if op == "logs":
        return shell(f"tail -n 40 {REPO}/slurm-{job}.log")
    raise ValueError(f"Unknown operation {op}")
