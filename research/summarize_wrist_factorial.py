"""Summarize paired lift outcomes, clustering repeated visual conditions by start.

Intervals describe variation over test starts for these fixed policies.
They do not measure variation from retraining with different seeds.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from PIL import Image, ImageDraw, ImageFont


VARIANTS = ("32", "64", "32-gru", "64-gru")
CLUTTER = ("notes and rings", "boxes and cups", "busy oak")


def paired(before, after):
    diff = after.astype(float)-before
    se = diff.std(ddof=1)/np.sqrt(diff.size)
    return dict(delta=float(diff.mean()), half_width_95=float(1.96*se))


def read(path):
    return json.loads(path.read_text())


def summarize(root, audit_seed, vision_seed, worlds):
    audit = read(root/f"factor-audit-{audit_seed}.json")
    results = {}
    samples = {}
    reference = None
    for key in VARIANTS:
        run = root/f"factor-{key}"
        folder = run/f"vision_{vision_seed}_{worlds}"
        cfg = OmegaConf.to_container(OmegaConf.load(run/"config.yaml"))
        assert cfg.pop("input_mode") == ("area2" if key.startswith("32") else "detail2")
        assert cfg.pop("gru") == key.endswith("gru")
        vision = read(folder/"metrics.json")
        assert vision["n"] == worlds and vision["seed"] == vision_seed
        if reference is None:
            reference = cfg, vision["inputs"]
        assert reference == (cfg, vision["inputs"]), "Inconsistent config or initial observations"
        log = [json.loads(row) for row in (run/"train.jsonl").read_text().splitlines()]
        assert len(log) == cfg["updates"]
        last = log[-1]
        assert last["steps"] == cfg["updates"]*cfg["worlds"]*cfg["horizon"]
        data, retries = {}, []
        for case in vision["scores"]:
            with np.load(folder/(case.replace(" ", "_")+".npz")) as trials:
                data[case] = trials["success"]
                assert data[case].sum() == vision["scores"][case]["successes"]
                if case in CLUTTER:
                    retries.append((trials["reopens"] >= 2) & ~trials["pinch"])
        all_views = np.stack(list(data.values())).mean(0)
        clutter = np.stack([data[name] for name in CLUTTER]).mean(0)
        row = dict(seconds=last["seconds"], sps=last["sps"], steps=last["steps"],
                   visual=float(all_views.mean()), clutter=float(clutter.mean()),
                   repeated_empty=float(np.mean(retries)),
                   vision={k: float(v.mean()) for k, v in data.items()}, audit=audit[key])
        with np.load(run/f"audit_{audit_seed}"/(key+".npz")) as trials:
            samples[key] = dict(random=trials["success"], early=trials["short"], held=trials["final"],
                                visual=all_views, clutter=clutter)
            row["lifts"] = int(trials["success"].sum())
        if key.endswith("gru"):
            with np.load(run/f"audit_{audit_seed}"/(key+"-reset.npz")) as reset:
                row["reset_success"] = float(reset["success"].mean())
                row["memory_effect"] = paired(reset["success"], samples[key]["random"])
            cleared = []
            for case in CLUTTER:
                with np.load(folder/("reset_"+case.replace(" ", "_")+".npz")) as probe:
                    cleared.append(probe["success"])
            without_history = np.stack(cleared).mean(0)
            row["clutter_reset_success"] = float(without_history.mean())
            row["clutter_memory_effect"] = paired(without_history, clutter)
        if key.startswith("64"):
            with np.load(run/f"audit_{audit_seed}"/(key+"-pooled.npz")) as pooled:
                row["pooled_success"] = float(pooled["success"].mean())
                row["detail_effect"] = paired(pooled["success"], samples[key]["random"])
        results[key] = row
    effects = {}
    for before, after in (("32", "64"), ("32", "32-gru"), ("64", "64-gru"),
                          ("32-gru", "64-gru"), ("32", "64-gru")):
        effects[f"{before} to {after}"] = {
            k: paired(v, samples[after][k]) for k, v in samples[before].items()}
    return dict(audit_seed=audit_seed, audit_n=cfg["worlds"], vision_seed=vision_seed,
                vision_n=worlds, clutter_cases=CLUTTER, parent=audit["parent"],
                results=results, effects=effects)


def scorecard(summary, path):
    rows = list(summary["results"].values())
    def values(field):
        return [r["audit"][field] for r in rows]

    labels = {"trained": "Randomized desk", "notes and rings": "Yellow notes and rings",
              "tan grain": "Wood grain", "white warm": "Warm light", "white cool": "Cool light"}
    entries = [
        (f"RANDOMIZED DESKS     /     {summary['audit_n']:,} starts", None),
        ("Lift by 3.2 s", values("short")), ("Lift by 20 s", values("success")),
        ("Held at end", values("final")),
        (f"VISUAL BENCHMARK     /     {summary['vision_n']} matched starts per condition", None),
        ("All conditions", [r["visual"] for r in rows]),
        ("Difficult clutter", [r["clutter"] for r in rows]),
        *[(labels.get(name, name.capitalize()), [r["vision"][name] for r in rows])
          for name in rows[0]["vision"]],
    ]
    image = Image.new("RGB", (1016, 178+37*len(entries)+75), "#101c29")
    draw = ImageDraw.Draw(image)
    white, muted, teal = "#f4f8fc", "#acc1d4", "#70e7c7"
    def line(x, y, msg, size=19, color=white, anchor="lm"):
        draw.text((x, y), msg, font=ImageFont.load_default(size=size), fill=color, anchor=anchor)
    line(24, 35, "SO-101    /    Wrist camera resolution and memory", 32)
    line(24, 74, f"{rows[0]['steps']:,} steps per policy   •   15 Hz control   •   simulated delays and recovery", 20, muted)
    line(24, 116, "RGB input", 20)
    line(24, 149, "Training steps per second", 18, muted)
    for j, name in enumerate(("32 × 32", "64 × 64", "32 × 32 + GRU", "64 × 64 + GRU")):
        x = 385+176*j
        line(x, 116, name, 20, white, "mm")
        line(x, 149, f"{rows[j]['sps']:,.0f}", 19, muted, "mm")
    for i, (name, numbers) in enumerate(entries):
        y = 189+37*i
        if numbers is None:
            draw.rectangle((0, y-18, 1016, y+18), fill="#24394d")
            line(24, y, name, 18, teal)
            continue
        line(24, y, name)
        for j, value in enumerate(numbers):
            x = 385+176*j
            draw.rectangle((x-83, y-15, x+83, y+15), fill="#1b3042")
            draw.rectangle((x-83, y-15, x-83+166*value, y+15), fill="#205553")
            line(x, y, f"{value:.1%}", 19, white, "mm")
    line(24, image.height-52, "Visual rows show lifts by 20 s. Difficult clutter averages yellow notes, boxes and cups, and busy oak.", 17, muted)
    line(24, image.height-24, "One training seed. Small differences may reflect sampling variation.", 17, muted)
    image.save(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--audit", type=int, required=True)
    parser.add_argument("--vision", type=int, required=True)
    parser.add_argument("--worlds", type=int, required=True)
    args = parser.parse_args()
    result = summarize(args.root, args.audit, args.vision, args.worlds)
    dest = args.root/f"factorial_{args.audit}_{args.vision}"
    dest.mkdir(exist_ok=True)
    (dest/"metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    scorecard(result, dest/"scores.png")
