"""Parallel multi-seed Stage 2 benchmark runner for Mini-Workbench."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np

from mini_workbench.stage2 import ALL_METHODS, Stage2Config, run_stage2


def _run_one(args: tuple[Stage2Config, str]) -> dict[str, object]:
    cfg, ckpt = args
    t0 = time.perf_counter()
    summary, hist = run_stage2(cfg, atomic_ckpt=ckpt)
    dt = time.perf_counter() - t0
    return {
        "summary": summary.to_dict(),
        "history": [asdict(pt) for pt in hist],
        "elapsed_sec": dt,
    }


def run_benchmark(
    tasks: list[str],
    methods: list[str],
    seeds: list[int],
    atomic_ckpt: str,
    out_dir: str | Path,
    total_env_steps: int = 500_000,
    eval_every_steps: int = 20_000,
    workers: int = 8,
    randomize_layout: bool = False,
    rnd_coef: float = 0.15,
    rnd_bn_coef: float = 0.15,
    episodic_coef: float = 0.10,
    noveld_coef: float = 0.25,
) -> dict[str, object]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[Stage2Config, str]] = []
    for task in tasks:
        for method in methods:
            for seed in seeds:
                cfg = Stage2Config(
                    task_name=task,
                    method=method,
                    seed=seed,
                    randomize_layout=randomize_layout,
                    total_env_steps=total_env_steps,
                    eval_every_steps=eval_every_steps,
                    rnd_coef=rnd_coef,
                    rnd_bn_coef=rnd_bn_coef,
                    episodic_coef=episodic_coef,
                    noveld_coef=noveld_coef,
                )
                jobs.append((cfg, atomic_ckpt))

    t0 = time.perf_counter()
    results: list[dict[str, object]] = []
    print(f"Launching {len(jobs)} Stage 2 runs across {workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_run_one, job): job[0] for job in jobs}
        done_count = 0
        for fut in as_completed(futs):
            cfg = futs[fut]
            res = fut.result()
            results.append(res)
            done_count += 1
            s = res["summary"]
            print(
                f"  [{done_count:3d}/{len(jobs)}] {cfg.task_name:22s} {cfg.method:18s} s={cfg.seed} "
                f"disc={str(s['discovered']):5s} 1st={s['steps_to_first_success']:8.0f} "
                f"conv80={str(s['converted_80']):5s} peak={s['peak_eval_success']:.2f} "
                f"last3={s['last3_eval_success']:.2f} coll={str(s['collapsed']):5s} "
                f"dist={s['late_distractor_rate']:.2f} ({res['elapsed_sec']:.1f}s)",
                flush=True,
            )

    # Sort deterministically by (task, method, seed)
    results.sort(key=lambda r: (r["summary"]["task"], methods.index(r["summary"]["method"]), r["summary"]["seed"]))
    payload = {
        "tasks": tasks,
        "methods": methods,
        "seeds": seeds,
        "atomic_ckpt": atomic_ckpt,
        "randomize_layout": randomize_layout,
        "total_env_steps": total_env_steps,
        "eval_every_steps": eval_every_steps,
        "elapsed_sec": time.perf_counter() - t0,
        "runs": results,
    }
    raw_path = out / "benchmark_results.json"
    raw_path.write_text(json.dumps(payload, indent=2))
    print(f"Saved {len(results)} runs to {raw_path} in {payload['elapsed_sec']:.1f}s", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-seed Stage 2 benchmark.")
    parser.add_argument("--atomic-ckpt", type=str, default="outputs/mini_workbench/stage1/atomic_policy.pt")
    parser.add_argument("--out", type=str, default="outputs/mini_workbench/stage2")
    parser.add_argument("--tasks", nargs="+", default=["unlock_open_flip", "unlock_open_pick_place"])
    parser.add_argument("--methods", nargs="+", default=list(ALL_METHODS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--steps", type=int, default=500_000)
    parser.add_argument("--eval-every", type=int, default=20_000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--randomize-layout", action="store_true")
    args = parser.parse_args()
    run_benchmark(
        tasks=args.tasks,
        methods=args.methods,
        seeds=args.seeds,
        atomic_ckpt=args.atomic_ckpt,
        out_dir=args.out,
        total_env_steps=args.steps,
        eval_every_steps=args.eval_every,
        workers=args.workers,
        randomize_layout=args.randomize_layout,
    )


if __name__ == "__main__":
    main()
