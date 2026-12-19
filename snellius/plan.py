"""Plan sweeps using the exact Git revision the compute node will run."""
import io
import itertools
import json
import math
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile

import hydra
import yaml

from snellius.ledger import ROOT


def validate_case(w):
    ticks = w.horizon if w.episode_ticks is None else w.episode_ticks
    seq = ticks if w.episode_ticks is not None or w.gru or w.input_mode != "native" else 1
    if min(w.worlds, ticks, w.ppo.batch, w.size) <= 0 or w.input_mode not in ("area2", "native", "detail2"):
        raise ValueError("Check worlds, episode length, minibatch and camera settings")
    if w.worlds*ticks % w.ppo.batch or w.ppo.batch % seq:
        raise ValueError("PPO minibatches must partition the rollout and contain complete sequences")
    if w.size % (8 if w.input_mode == "native" else 16):
        raise ValueError("Encoder size must be divisible by 8")
    if (w.gru or w.hiwonder.enabled) and not w.alignment:
        raise ValueError("Desk and GRU runs need alignment")
    if w.updates is not None and (type(w.updates) is not int or w.updates < 1):
        raise ValueError("Expected a positive update count")
    if w.seconds <= 0:
        raise ValueError("Expected positive wrist.seconds")


def plan(path):
    spec = yaml.safe_load(path.read_text())
    required = {"name", "budget", "minutes", "revision", "base", "sweep"}
    if not isinstance(spec, dict) or set(spec) != required:
        raise ValueError(f"Expected exactly {sorted(required)}")
    for key in ("name", "budget"):
        if not re.fullmatch(r"[\w.-]{1,64}", spec[key]):
            raise ValueError(f"Invalid {key}")
    if type(spec["minutes"]) is not int or spec["minutes"] < 1:
        raise ValueError("Use positive whole minutes")
    base, sweep = spec["base"], spec["sweep"]
    if not isinstance(base, dict) or not isinstance(sweep, dict) or base.keys() & sweep.keys():
        raise ValueError("Use distinct base and sweep keys")
    if any(not isinstance(v, list) or not v for v in sweep.values()):
        raise ValueError("Each sweep dimension must be a nonempty list")
    if math.prod(map(len, sweep.values())) > 512:
        raise ValueError("Split sweeps larger than 512 cases")
    if not all(re.fullmatch(r"wrist\.\w+(?:\.\w+)*", k) for k in (*base, *sweep)):
        raise ValueError("Only wrist.* overrides are supported")
    rev = subprocess.check_output(["git", "rev-parse", "--verify", "--end-of-options",
                                   spec["revision"]+"^{commit}"], cwd=ROOT, text=True).strip()
    script = subprocess.check_output(["git", "show", rev + ":snellius/wrist.sbatch"], cwd=ROOT, text=True)
    if "#SBATCH --gpus-per-node=1" not in script or "#SBATCH --nodes=1" not in script:
        raise ValueError("Expected the single-GPU wrist script")
    archive = subprocess.check_output(["git", "archive", rev, "conf"], cwd=ROOT)
    cases = []
    with tempfile.TemporaryDirectory() as folder:
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(folder, filter="data")
        with hydra.initialize_config_dir(config_dir=str(Path(folder)/"conf"), version_base=None):
            for values in itertools.product(*sweep.values()):
                settings = base | dict(zip(sweep, values, strict=True))
                args = [k+"="+json.dumps(v, separators=(",", ":"), allow_nan=False)
                        for k, v in settings.items()]
                if any("$" in a or "\n" in a for a in args):
                    raise ValueError("Use literal overrides")
                config = hydra.compose(config_name="config", overrides=["env=lift", *args])
                validate_case(config.wrist)
                if args in cases:
                    raise ValueError("Duplicate case")
                cases.append(args)
    return dict(name=spec["name"], budget=spec["budget"], minutes=spec["minutes"],
                rev=rev, cases=cases)
