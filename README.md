# FastRHEED

Real-time RHEED spot fitting on an FPGA. A frame goes through three stages:

1. **FOLO**: a CNN that scores a 40×40 grid of 8 px cells for spots (`Rheed-Folo`)
2. **TopCrop**: picks the N highest local maxima and cuts a 48×48 crop around each
3. **GaussNN**: a CNN that fits a 2D Gaussian to each crop (`Rheed-Gaussian`)

| Submodule | What it is |
|---|---|
| `Rheed-Folo` | FOLO training, multi-seed benchmark (`run_trials.py`) |
| `Rheed-Gaussian` | GaussNN training |
| `Rheed-Eval` | software reference of the full pipeline (`inference.py`) |
| `Rheed-HW` | Coaxlink frame-grabber firmware (Vivado / Vitis HLS) |

## Setup

```bash
git clone --recursive git@github.com:uw-acme/FastRHEED.git
```

Use the shared environment `.venv/bin/python` (TF 2.14, QKeras). The h5 data lives in `data/`
(not in git).

## Train

Run each script from its submodule directory; every script takes one YAML config.

```bash
cd Rheed-Folo     && python train_hybrid.py configs/hybrid.yaml   # -> Models/hybrid_flow_model
cd Rheed-Gaussian && python train_hybrid.py configs/hybrid.yaml   # -> Models/hybrid_minmax_model
```

`train_real.py` and `train_synthetic.py` with `configs/real.yaml` and `configs/synthetic.yaml`
train on one source only.

## Evaluate

```bash
cd Rheed-Eval && python inference.py      # configs/benchmark.yaml
```

This runs the full pipeline on 5 synthetic frames (with ground truth) and 5 real frames, and writes
plots and fitted parameters to `out/benchmarks/<commit>/`.

## Benchmark FOLO over seeds

On a Slurm GPU allocation, `run_trials.py` trains 30 seeds in parallel and scores each model's
hit rate on the synthetic frames:

```bash
cd Rheed-Folo
python run_trials.py --out $SCRATCH/trials/<name> --jobid <id> \
    --train train_hybrid.py --config configs/hybrid.yaml --workers-per-gpu 2
```

See `Rheed-Folo/README.md`.
