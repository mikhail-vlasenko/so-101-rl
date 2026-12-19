"""Interpolate a wrist fine-tune with its parent and retain the child's diagnostic decoder."""
import argparse
import json
from pathlib import Path
import shutil

from omegaconf import OmegaConf
import torch


def blend(run, out, fraction):
    if not 0 < fraction < 1:
        raise ValueError("Choose a fraction strictly between zero and one")
    cfg = OmegaConf.load(run/"config.yaml")
    parent = Path(cfg.init_checkpoint)
    before = torch.load(parent, map_location="cpu", weights_only=True)
    after = torch.load(run/"final.pt", map_location="cpu", weights_only=True)
    if before.keys() != after.keys():
        raise ValueError("Incompatible checkpoint keys")
    weights = {k: torch.lerp(before[k], v, fraction) for k, v in after.items()}
    out.mkdir(parents=True, exist_ok=False)
    torch.save(weights, out/"final.pt")
    # Decoder parameters were initialized independently. Only the policy has
    # a shared initialization. Measure the child's decoder on the new features.
    for name in ("config.yaml", "segmentation.pt", "train.jsonl"):
        shutil.copyfile(run/name, out/name)
    info = dict(parent=str(parent), child=str(run/"final.pt"), child_fraction=fraction,
                decoder_and_training_log=str(run))
    (out/"blend.json").write_text(json.dumps(info, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fraction", type=float, required=True)
    args = parser.parse_args()
    blend(args.run, args.out, args.fraction)
