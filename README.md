# EMG-ActivityNet

EMG-ActivityNet is a P002-focused prototype for classifying nine exercises from four filtered EMG channels. It simulates near-real-time recognition with one-second windows every 0.5 seconds and reports both rolling and recording-level predictions.

## Install

```powershell
python -m pip install -r requirements.txt
```

## Train and evaluate

```powershell
python -m emg_activitynet.train --data-dir data --output-dir artifacts
```

Training uses only `*_filtered.csv` files (not raw or long-format duplicates). It holds out complete trial numbers across every activity, so overlapping windows from a recording never leak into both train and test sets. The command evaluates an engineered-feature Random Forest and a compact 1D CNN, selects the highest leave-one-trial-out macro-F1 model, and writes:

- `artifacts/emg_activitynet_model.joblib` — selected model plus preprocessing/windowing configuration.
- `artifacts/metrics.json` — fold metrics, class reports, confusion matrices, and the model decision.

## Replay a CSV as a stream

```powershell
python -m emg_activitynet.replay data/emg_P002_trial3_walking_filtered.csv --model artifacts/emg_activitynet_model.joblib
```

This produces `artifacts/replay_predictions.csv` (one prediction per rolling window) and `artifacts/replay_summary.json` (the probability-aggregated recording prediction).

`low_confidence/unknown` means the best known-class probability is below a validation-calibrated threshold. It is a confidence rejection, not proof that the activity is genuinely unseen.

## Test

```powershell
python -m unittest discover -s tests -v
```

## Data limitation

The current dataset has three trials per class from a single participant. Results are valid only as a P002 proof-of-concept; evaluate with new sessions and multiple participants before claiming general-person performance.
