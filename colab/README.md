# Running SO-101 wrist training on Google Colab

This directory lets you run `src.train` and `src.eval` on a Google Colab GPU
(e.g. L4 or A100 via Google AI Pro's 200 monthly compute units) straight from
a local checkout or worktree using the official `google-colab-cli`.

## One-time local setup

Install `google-colab-cli` (on headless Linux without a D-Bus keyring, include
`keyrings.alt` so OAuth tokens persist across commands):

```bash
uv tool install --with keyrings.alt google-colab-cli
mkdir -p -m 700 ~/.config/colab-cli ~/.local/share/python_keyring
```

Sign in once and verify your balance:

```bash
colab usage
```

If this is the first time using Colab on that Google account, open
`https://colab.research.google.com/` once in a browser and connect a blank
notebook so Google accepts the Colab Terms of Service (otherwise GPU
assignments return HTTP 503).

## Submitting a run

Like Snellius, commit and push your branch to `origin` first. `colab/submit.py`
verifies the target revision is published on `origin`, provisions a Colab GPU
runtime, clones/fetches from the public GitHub remote and detaches at the exact
commit SHA, creates a pinned Python 3.12 venv matching `snellius/setup.sh` and
`requirements/{warp,torchrl}.txt`, runs training + evaluation, downloads the
run directory into `outputs/policies/`, and stops the VM automatically so no
idle units are burned.

```bash
# Push your branch first
git push -u origin "$(git rev-parse --abbrev-ref HEAD)"

# Short smoke test on an L4 GPU
python3 colab/submit.py --gpu L4 -- lift.updates=10

# Keep the VM alive across multiple runs (reuses the git clone, venv, and Warp cache)
python3 colab/submit.py --gpu L4 --session so101-l4 --keep -- lift.updates=10
python3 colab/submit.py --gpu L4 --session so101-l4 --reuse-session --keep -- lift.seconds=300
colab stop -s so101-l4
```

Pass `--no-eval` to skip `src.eval`, `--revision <ref>` to run a specific
published commit, or `--exec-timeout` to cap silent periods (default `0`
disables the 30 s `colab exec` silence timeout so cold Warp JIT compilation
does not trip it). By default, transient GPU capacity errors (`HTTP 503` /
`Allocation refused`) retry every `--retry-wait 60` seconds for up to
`--alloc-timeout 3000` seconds (50 minutes); pass `--alloc-timeout 0` to fail
fast. Always verify `colab sessions` shows no stray VMs when using `--keep`.

## Measured L4 baseline (`recipe=staged`, 512 worlds × 150 ticks)

- **Burn rate:** `2.73` compute units/hr (~73 hrs per 200-unit monthly grant)
- **Cold setup:** ~51 s for Python 3.12 venv + pinned `torch`/`warp`/`torchrl`
  installs, plus ~1.5–2 min one-time Warp JIT compilation
- **Warm reuse (`--keep` + `--reuse-session`):** 0.0 s venv check, 10.7 s Warp
  cache load
- **Steady-state training speed:** ~12,068 steps/s (~6.1 s/update across updates
  2–10)

## Caveats

- Colab VMs are ephemeral: everything under `/content` (clone, venv, Warp/CUDA
  kernel cache, runs) is lost when the session stops. Use `--keep` +
  `--reuse-session` when running several short jobs back-to-back.
- Standard Pro-tier sessions do not support Pro+ unattended background
  execution, so keep the local launcher running until completion and download
  results at the end.
- Runs stream directly to W&B online when a local `WANDB_API_KEY` or
  `~/.netrc` (`api.wandb.ai`) entry is present (`colab/submit.py` stages a
  temporary `0600` netrc on the VM and removes it on exit). Pass
  `WANDB_MODE=disabled` or `wandb.enabled=false` to skip logging, or backfill
  a downloaded folder later with `python -m src.metrics.wandb outputs/policies/<run-name>`.
