# EMG-ActivityNet v1

A Python/PyQt6 submission project for activity recognition from four filtered EMG channels. The desktop GUI is now a prediction-only workspace: select a recording, predict its activity, and explore the signal and model outputs. It runs on CPU. Existing training and evaluation modules remain available from Python/CLI, but their GUI controls have been removed; future training and raw-data filtering are deferred.

The supplied dataset contains 27 recordings from participant P002: nine activities × three trials. Raw and long-format companions bring the folder to 81 CSVs. Classes are discovered from metadata rather than hardcoded in the application.

## Project layout

```text
emg_activitynet/
    data/          # CSV loading, validation, resampling, windows, and features
    models/        # Classifiers, portable bundles, and artifact loading
    training/      # Experiment configuration, nested evaluation, and CLI
    inference/     # Recording prediction and CSV replay
    evaluation/    # Report export and charts
    ui/            # PyQt6 application and SVG assets
    paths.py       # Shared repository root for GUI defaults and resume paths
    gui.py         # Desktop launch command
    train.py       # Training launch command
    replay.py      # Replay launch command
docs/              # Submission guide and original implementation plan
notebooks/         # Signal exploration and saved-results analysis
tests/             # Data, model, experiment, inference, and GUI checks
data/              # Local dataset (ignored by Git)
artifacts_v1/      # Generated models, metrics, and reports (ignored by Git)
```

Run the commands below from the repository root. The launch modules delegate to
the organized packages, so existing commands and `launch_gui.py` still work.
Use the implementation modules for Python imports, such as
`emg_activitynet.training.experiment`, `emg_activitynet.data.features`, and
`emg_activitynet.models.artifacts`. The `emg_activitynet.data` and
`emg_activitynet.models` package exports preserve recording/model imports,
including the `CNNBundle` path used by existing saved models.

Open [signal exploration](notebooks/plot_emg_signals.ipynb) or
[results analysis](notebooks/results_report.ipynb) with the notebook kernel started
in the repository root or `notebooks/`. Both notebooks locate the repository's
data and artifacts independently of those two working directories. Results
analysis reads `artifacts_v1/metrics.json`; change its `ARTIFACT_DIR` to inspect
a quick preview or another output directory. The original design is in
[docs/plan.md](docs/plan.md).

## Setup and launch

Use Python 3.11–3.13 on Windows. From the repository folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m emg_activitynet.gui
```

To reproduce the saved benchmark environment exactly, install CPU PyTorch and use the version lock:

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

If dependencies are already installed, launch with `python -m emg_activitynet.gui` or double-click `launch_gui.py`.

The GUI defaults to the repository's `data` and `artifacts_v1` directories even when launched from another working directory. Its light theme uses explicit foreground/background colors, independent of Windows dark mode, with bundled fonts, indigo/teal accents, and spaced cards. It does not scan or display the dataset on startup. Choose only the recording you want to predict. On wide windows, signal plots and class probabilities sit side by side; compact windows stack them and scroll.

## Model pipeline

1. Read exercise/trial metadata; align complete four-channel rows and audit acquisition timestamps.
2. Normalize sampling to 1,000 Hz using polyphase resampling when required.
3. Create one-second windows with a 0.5-second hop, retaining recording and trial provenance.
4. Run nested leave-one-trial-out evaluation. The outer trial is reserved for reporting; remaining trials supply inner tuning/validation.
5. Compare the original 40-feature Random Forest and compact CNN against enhanced ExtraTrees, a dual-branch temporal network, and their calibrated probability blend.
6. Select the highest outer-CV macro-F1 candidate and retrain its deployment configuration on all recordings.

**Enhanced ML:** 156 time/frequency/cross-channel features including RMS, MAV, waveform length, slope-sign changes, Hjorth parameters, spectral entropy, spectral bands, percentiles, channel correlations, and log-RMS ratios. ExtraTrees searches feature fraction, leaf size, and tree count on inner trials.

**Enhanced DL:** a strided four-channel signal branch with residual temporal convolutions at dilations 1/2/4, channel attention, and average/max pooling; a dense branch for standardized engineered features; and a shared classifier. Training uses AdamW, class weights, label smoothing, dropout, amplitude/noise/shift/mask augmentation, and inner-trial early stopping. Submission probabilities average seeds 42, 43, and 44. Scalers see only training recordings.

**Ensemble:** temperature calibration and a 0.0–1.0 ML blend weight are chosen using inner predictions. Outer labels never select weights or epochs. Ties favor ML. Deployment uses the modal tree configuration and median inner-derived epochs/calibration/weight across outer folds.

Primary metrics use unsmoothed, non-rejected windows. Recording aggregation and causal EMA smoothing are separate outputs. The acceptance gate requires macro-F1 ≥ 0.80 and improvement over both freshly evaluated baselines. Quick previews are labeled separately.

### Acquisition timing assumption

The P002 files contain packet-local timestamps that overlap or reverse at boundaries, and some incomplete rows inside recordings. Sorting these timestamps would scramble signal order. The loader preserves acquisition row order, keeps complete aligned rows, derives frequency from the median positive timestamp interval, and constructs a uniform sample clock. Removed rows and timestamp reversals/duplicates are exposed in validation and metrics. CSV replay time therefore approximates acquisition time after alignment.

Malformed timestamps, nonnumeric/infinite values, mostly incomplete signals, duplicate activity/trial recordings, and missing class/trial coverage produce actionable errors. Nested evaluation needs at least two activities and three trials, with every activity represented in every trial.

## Train from the CLI

```powershell
python -m emg_activitynet.train --data-dir data --output-dir artifacts_v1
```

Submission defaults: 300 RF trees, 700/1,000 ExtraTrees search, up to 80 temporal epochs with patience 10, 15 baseline CNN epochs, batch size 32, three DL seeds, and two CPU threads. The measured development run took approximately 32 minutes; CPU speed affects runtime. Progress is printed during training. Completed outer folds are checkpointed and reused when settings and data match; `--no-resume` starts fresh. Training is CLI-only; it is not part of the current prediction GUI.

For a small development run:

```powershell
python -m emg_activitynet.train --profile quick
```

Quick outputs go to `artifacts_v1/preview` by default. They use one DL seed, eight maximum epochs, smaller forests, and a reduced tree search. They are not the submission benchmark.

Pass an `ExperimentConfig` JSON to the CLI:

```powershell
python -m emg_activitynet.train --config artifacts_v1/experiment_config.json --json-progress
```

Explicit flags override JSON settings. `--models` can select candidates; the ensemble requires enhanced ML and temporal DL. A full acceptance comparison requires both baselines. `--seed` sets a consecutive three-seed sequence, or specify `--seeds` explicitly.

## Outputs and evaluation

`artifacts_v1` contains:

- `emg_activitynet_model.joblib`: format-version-2 deployment model, preprocessing, ordered class/feature schemas, temperatures, rejection threshold, dependency versions, and content fingerprint.
- `metrics.json`: fold and overall scores, per-class reports, confusion/calibration metrics, recording accuracy, smoothed metrics, split provenance, learning histories, and acceptance status.
- `out_of_fold_predictions.csv`: every window's true activity and held-out predictions for each candidate.
- `experiment_config.json` and `checkpoint.json`: reproducibility and resume state.
- `report/`: a Markdown results summary, JSON/CSV tables, and PNG comparison/confusion/calibration/learning/importance charts.

Evaluation outputs remain inspectable through the Python reporting modules and notebooks, not GUI pages. Existing format-version-1 Random Forest and CNN artifacts remain readable. Model files use joblib/pickle and should come from trusted sources.

## Predict a new recording

Choose a trusted saved model and a new filtered CSV using **Browse recording**, paste its path, or drag and drop the CSV into the window. Select **Predict activity**. The result card shows the recording's predicted activity, model confidence, and acceptance status, with separate duration, model-rate, and window-count cards. Low-confidence results are explicitly marked rather than presented as accepted activities. Inference runs in the background with progress and cancellation; closing waits safely for the current batch. Changing the input, model, or sample rate clears the old result.

CSV inputs must contain four already-filtered EMG channels in mV:

```text
muscle1_filtered_mV,muscle2_filtered_mV,muscle3_filtered_mV,muscle4_filtered_mV
```

Activity/trial comments are optional for prediction. If `datetime_local` exists, timestamps determine the input sampling rate. Otherwise, enter the actual acquisition rate in the GUI (default: 1,000 Hz). Inputs are resampled to the saved model's rate. Do not upload raw EMG under filtered column names. Training still requires labelled exercise/trial metadata and timestamps.

Raw-data filtering and a raw-trained model are not implemented in this GUI update. Use already-filtered measurements in the same units and channel order as the collected data. The saved model and its preprocessing have not changed.

The prediction workspace provides:

- **Signals:** four color-coded muscle channels in mV. Each channel has an independent amplitude scale; display reduction preserves local extrema without changing inference samples.
- **Spectrum:** Welch power density in mV²/Hz at the model's input rate.
- **Activity timeline:** per-window confidence, rejection threshold, accepted/low-confidence decisions, and a separately labelled smoothed estimate.
- **Window results:** timestamps, decisions, confidence percentages, smoothed estimates, and acceptance flags for this input only.
- **Class probabilities:** zero-based percentage bars, averaged over the recording or updated to the current window during playback.

The recording result averages window probabilities and may hide changing activities; use the timeline for mixed recordings. Confidence is not measured accuracy on a fresh session.

## Replay

```powershell
python -m emg_activitynet.replay data/emg_P002_trial3_walking_filtered.csv --model artifacts_v1/emg_activitynet_model.joblib
```

This writes rolling probabilities/predictions to `artifacts_v1/replay_predictions.csv` and recording aggregation to `artifacts_v1/replay_summary.json`.

After prediction in the GUI, playback is optional: use **Play recording**, pause/resume, **Show full recording**, and 0.5×/1×/2×/maximum speed. Signals show a rolling ten-second view; probabilities, timelines, and table rows update as windows are revealed. This is prerecorded playback, not live sensor acquisition. The complete recording result stays visible in its separate card. **Export predictions** saves the complete predictions CSV and summary JSON. **Save chart** exports the active signal, spectrum, or timeline plot to PNG.

`low_confidence/unknown` means a known-class prediction fell below the out-of-fold fifth-percentile confidence threshold. It does not validate recognition of genuinely unseen activities.

## Tests

```powershell
python -m unittest discover -s tests -v
```

The suite exercises feature schemas, sampling, dataset errors, recording leakage boundaries, calibration/inference contracts, normalization, artifacts, resume/cancellation, and Qt workers/replay. Qt tests run offscreen.

After a submission run, validate its saved acceptance gate and replay:

```powershell
$env:EMG_RUN_SUBMISSION_TEST = '1'
python -m unittest discover -s tests -v
```

## Scientific limits

The experiment is a within-person, across-trial proof of concept. Overlapping windows are correlated, and three trials from one participant cannot establish population performance or statistical significance. Model-family selection uses outer CV scores; independent future sessions are needed for confirmation. Replaying the final model on one of its training recordings is a functional demonstration; use out-of-fold scores for performance claims.

See [docs/SUBMISSION.md](docs/SUBMISSION.md) for the observed benchmark, viva/demo sequence, and submission checklist.
