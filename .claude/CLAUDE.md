# FastRHEED (super-repo): notes for Claude

Real-time RHEED spot fitting: FOLO (320×320 frame → 40×40 spot-score grid, 8 px cells) →
TopCrop (5×5 strict local maxima, greedy NMS, top N, 48×48 crops at `8·cell − 20`) → GaussNN
(48×48 crop → 7 params `[cx, cy, sx, sy, sin2θ, cos2θ, I]`, trained self-supervised through a
fixed Gaussian-rendering layer). Software in Python/QKeras, firmware on a Coaxlink frame grabber.

Each submodule has its own `.claude/CLAUDE.md`; read the one for the repo you touch.

| Submodule | Branch | Role |
|---|---|---|
| `Rheed-Folo` | `main` = `abdel_dev` | FOLO training, `run_trials.py` (multi-seed benchmark), `hls_convert.py` |
| `Rheed-Gaussian` | `main` = `abdel_dev` | GaussNN training, `normalize.py` (HW min-max port), `hls_convert.py` |
| `Rheed-Eval` | `main` | `inference.py`: software reference of the whole pipeline |
| `Rheed-HW` | `main` | Coaxlink CustomLogic firmware (VHDL/SV + hls4ml IPs) |

Not in git: `data/` (h5 files), `archive/` (old benchmark campaigns), `.claude/` (this dir),
`.venv/`, `FastRHEED_paper/`, `old_benchmark/`, `some_old_code/`.

## Environment and compute

- Python: always `/pscratch/sd/a/aelabd/FastRHEED/.venv/bin/python` (TF 2.14, QKeras). There is no
  `python`/`conda`/`uv` on PATH. `hls4ml` is **not** in the venv.
- Run training scripts from their submodule dir: config paths such as `../data/...` are relative
  to the cwd. `inference.py` resolves config paths from `Rheed-Eval/` whatever the cwd.
- GPU sweeps: one 4-node × 4-GPU interactive job:
  `salloc -C gpu -q interactive -t 240 --nodes 4 --ntasks-per-node=1 --gpus-per-node=4 -A m2845_g --no-shell`
  (`-C "gpu&hbm80gb"` if memory runs out). The interactive QOS allows 2 jobs per user, and the user
  usually holds the other one: **never touch the user's jobs**. If the account is refused for
  budget, report it and ask; don't switch accounts yourself.
- Wall time is the cost: plan every independent job up front and fill the allocation.

## How benchmarks run (parallelization and pipelining)

`Rheed-Folo/run_trials.py --jobid <id>`:

- builds one slot per (node, GPU) × `--workers-per-gpu` (3 for real data; 2 for hybrid or
  synthetic, which peak in host memory together);
- worker threads pull seeds from a queue and launch each with
  `srun --jobid=<id> --overlap -N1 -n1 -w <node>` (staggered 0.2 s, `TF_FORCE_GPU_ALLOW_GROWTH`);
- each seed trains and then evaluates on its worker, so evals overlap other seeds' training;
- `fcntl` locks per seed make it resumable (rerun the same command) and keep two drivers from
  running the same seed; `--eval-only` re-scores every model after an eval-code change.

Several campaigns (commit chains, variants) run one after another, each filling the whole
allocation. Launch long drivers with `setsid nohup … &` and follow the logs: login nodes change on
reconnect and a detached driver is invisible to `pgrep` from the new node. Never start a second
driver for the same `--out`.

## Benchmark method and provenance

- 30 seeds (0–29) per variant. Single seeds, even 3–7, are too noisy to rank changes; one
  collapsed seed in 10–30 is normal.
- The metric is the synthetic hit rate at 4/8/12/16/20 px over the 24 spots of the 5 frames in
  `Rheed-Eval/synthetic_RHEED/synthetic_ood.h5`: a spot counts as found if a TopCrop-selected FOLO
  cell centre is within r px. 8 px and 12 px are the headline radii; 4 px placement tops out at
  ~25–40%. The 5 real STO frames are judged visually from `topcrop_overlay_real.pdf`.
- GPU training is not deterministic: identical code and seed give uncorrelated per-seed results,
  and reruns differ by up to ~4 spots of 24 between campaigns. So compare with **unpaired**
  standard errors, and rerun the control in the **same campaign** as the variants.
- Provenance:
  - `run_trials.py` writes `trials.json` (arguments, seeds, `git describe --dirty` of Rheed-Folo
    and Rheed-Eval) and stamps it in `hit_rates.md`;
  - `inference.py` writes to `out/benchmarks/<Eval short hash>[-dirty]/` with the resolved
    `config.yaml`, and per-frame npz files carry the scaling, normalization, NMS radius and
    padding;
  - trained models are tracked in git with their `config.yaml`, `history.json` and
    `test_metrics.json`.
- Commit chains: label every run by the primary repo's hash, keep a pairing table for any
  secondary repo, and use an empty commit in the primary when only the secondary changes. The full
  workflow is the `git_diff_forensics` skill (`.claude/skills/`).

## Git conventions

- Commit or push only when asked. Before changing a repo, branch off its tracked branch.
  Folo and Gaussian keep `main` level with `abdel_dev` (`.gitmodules` names `abdel_dev`).
- Don't move submodule pointers in the super-repo unless asked.
- Use **detached** worktrees for parallel variants and remove them afterwards; checking out a
  branch in a worktree locks it for the user.
- When launched from a worktree, pass `run_trials.py` an explicit `--data`, `--synth`, `--gauss`
  and `--eval-dir`.
- Shell: `srun` reads stdin, so inside `while read` loops give it `< /dev/null`. Compute nodes
  can't see the login node's `/tmp`; put `--out` on `$SCRATCH`.

## Decisions already made (don't re-ask)

- When the real-data and synthetic pipelines disagree on a choice (scaling, loss weights, sizes,
  preprocessing, config base), use the real one. Hybrid configs are based on `real.yaml`, with only
  the generator section taken from `synthetic.yaml`.
- FOLO: `norm_none`, i.e. frames / 256 with no per-frame max normalization in training or
  inference. This is `bad_to_good_3` step 4: blob-peak labels, `integer_bits` 2, α-BCE + reward
  loss. Hybrid FOLO is the default model.
- GaussNN: `params.scaling = [48, 48, 10, 10, 1, 1, 1]`, hybrid training at a 0.5 synthetic
  fraction, and `normalization.mode: minmax` (since 2026-11-19, `hybrid_minmax_model`).
- Default NMS radius in software is 6 cells (the firmware uses 8).

## Current state (2026-12-07)

- GaussNN min-max normalization:
  - in software training and inference: done;
  - `hybrid_minmax_model` is the default GaussNN of `benchmark.yaml` and `run_trials.py`
    (Eval `0315770`, Folo `b3e725f`, super-repo `2f0a684`).
- Firmware `main` still feeds GAUS `pixel/256` with no min subtraction, and uses the old FOLO/GAUS
  cores. `pre_gaus_normalizer.sv` was integrated (`b28b2f1`) and reverted the next day
  (`614fd8e`); it survives only on `origin/pre-gaus-normalizer`.
- Open software/firmware differences (`.claude/doc/sw_fw_diff.md`):
  1. ×4 input scale: hls4ml `ap_fixed<16,6>` reads an 8-bit count as count/1024, while training
     uses /256;
  2. NMS radius 6 vs 8;
  3. the 10 px border: software pads 300→320, the firmware sees a native 320 frame;
  4. the host must decode the raw outputs;
  5. which `nms_top5` source is in the Vivado project is unrecorded.

## Docs in this directory

| File | Content |
|---|---|
| `doc/sw_fw_diff.md` | software vs firmware pipeline, stage by stage |
| `doc/diff.md` | FOLO `Rheed-Folo` vs `old_benchmark` differences (forensics phase 1) |
| `doc/folo/synth_real_diff.md` | `train_real.py` vs `train_synthetic.py` for FOLO |
| `plan/bad_to_good_folo*.md` | the forensics commit chains, with their 30-seed results |
| `plan/compare_norm_strat.md` | FOLO normalization study (norm_real / all / none) and results |
| `plan/hybrid_gaussian.md` | plan for GaussNN hybrid training and per-model scaling |
| `handoff/consolidate_folo_10_22_2026.md` | state after the FOLO forensics, with gotchas |
| `skills/git_diff_forensics/` | A→B one-difference-per-commit workflow |

Benchmark outputs of past campaigns are in `archive/` (e.g. `archive/norm_comparison/summary.md`,
`archive/bad_to_good_3/`).
