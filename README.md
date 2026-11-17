# EMG-ActivityNet v1

A Python/Tkinter submission project for activity recognition from four filtered EMG channels. The desktop GUI is now a prediction-only workspace: select a recording, predict its activity, and explore the signal and model outputs. It runs on CPU. Existing training and evaluation modules remain available from Python/CLI, but their GUI controls have been removed; future training and raw-data filtering are deferred.

The v1 benchmark used 27 recordings from participant P002: nine activities × three trials. The local `data/` folder now has matching P002, P003, and P004 subfolders (81 wide filtered recordings in total), along with raw and long-format companions. Classes are discovered from metadata rather than hardcoded in the application.

## Project layout

```text
emg_activitynet/
    common.py          # CancelToken and crash-safe atomic file writes
    paths.py           # Repository root shared by GUI defaults and resume paths
    cross_patient.py   # Participant constants, coverage check, windows, and splits shared by the v2 scripts
    data/              # CSV loading, validation, resampling, windows, and features
    models/            # Classifiers, CNNBundle, calibration, and artifact validation
    training/          # ExperimentConfig, the five-stage nested experiment, and its CLI
    inference/         # Recording prediction and CSV replay
    evaluation/        # Metrics shared by every experiment; report export and charts
    ui/                # Tkinter application, user accounts, and chart drawing
    gui.py             # python -m emg_activitynet.gui
    train.py           # python -m emg_activitynet.train
    replay.py          # python -m emg_activitynet.replay
    train_v2.py        # Cross-participant logistic experiment
    train_v1_transfer.py  # Cross-participant refit of the v1 hybrid
notebooks/         # Signal exploration and saved-results analysis
tests/             # Data, model, experiment, inference, account, and GUI checks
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

If dependencies are already installed, launch with `python -m emg_activitynet.gui` or run `launch_gui.py`. The launch module uses package imports, so run it with `python -m`, or use the root `launch_gui.py` when running from an editor. The GUI is built with Tkinter, which ships with Python; chart drawing lives in `emg_activitynet/ui/plotting.py`.

The window asks you to sign in first. Accounts live in a local SQLite file, `users.sqlite3` in the repository root (ignored by Git), with salted scrypt password hashes; use **Create account** on the sign-in dialog the first time. Each completed prediction is recorded for the signed-in user and listed under the **My history** tab; double-click a row to reload that recording and model. The store is `emg_activitynet/ui/accounts.py`.

The GUI defaults to the repository's `data` and `artifacts_v1` directories even when launched from another working directory. It does not scan or display the dataset on startup. Choose only the recording you want to predict. Signal plots and class probabilities sit side by side.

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
python -m emg_activitynet.train --data-dir data/P002 --output-dir artifacts_v1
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

## Retrain the v1 hybrid on P002 and P003

```powershell
python -m emg_activitynet.train_v1_transfer --data-dir data --template-model artifacts_v1/emg_activitynet_model.joblib --output-dir artifacts_v1/p002_p003_transfer
```

This preserves the original v1 benchmark artifact. It fits the same 1,000-tree ExtraTrees and three-seed temporal network architecture on P002 and P003, using the saved v1 training settings. P004 trial 1 selects probability temperatures and the hybrid blend weight; trials 2 and 3 are evaluated separately. The output includes a compatible model, branch-level validation/test metrics, and window predictions. The `calf_raises` label in P003/P004 is mapped to `calf_raise`. Because P004 participates in calibration and all its trials are from one day, this is a patient-adapted same-day evaluation, not a test of untouched-patient generalization.

The completed transfer run chose a 0.5 tree blend weight. On P004 trial 1, the hybrid scored **0.484 window macro-F1 and 6/9 correct recordings**. On trials 2–3, it scored **0.409 and 10/18**. Its ExtraTrees branch scored 0.385 and 10/18 on the test split; its temporal branch scored 0.355 and 8/18. The original P002-only v1 model scored 0.281 and 8/18 on the same recordings. The retained v2 logistic pilot scored 0.436 and 11/18. The transfer model is saved separately under `artifacts_v1/p002_p003_transfer/`.

## V2 cross-person pilot (filtered data)

```powershell
python -m emg_activitynet.train_v2 --data-dir data --baseline-dir artifacts_v2 --output-dir artifacts_v2/accuracy_experiment
```

The initial v2 pilot trained on P002/P003, selected a model using P004 trial 1, and evaluated on P004 trials 2–3. Its selected logistic regression scored 0.502 validation macro-F1, 0.436 test macro-F1, and 11/18 correct test recordings. The retained pilot artifact and report are in `artifacts_v2/`.

The accuracy experiment selects settings using P002↔P003 patient-held-out folds only. It compares 40 versus 156 existing features, three logistic regularization values, equal-window versus equal-recording weights, and the current ExtraTrees reference. It fits the selected recipe on both source patients and scores P004 as an exploratory target. Reports include per-recording confusion and errors, per-trial scores, `signal_audit.csv`, and `activity_signal_summary.csv`. It maps P003/P004's `calf_raises` label to `calf_raise`; raw and long-format files are excluded. A candidate replaces the retained v2 artifact only if source recording accuracy improves, P004 trials 2–3 reach at least 12/18 correct recordings, and P004 window macro-F1 does not fall below 0.436. Otherwise the candidate remains in `artifacts_v2/accuracy_experiment/`.

The first accuracy experiment selected a 40-feature logistic model, but it got only 10/18 P004 recordings correct and 0.368 test macro-F1, so it was **not adopted**. The audit found no CSV label or channel-header mismatches; headers cannot verify physical electrode placement or mV calibration. All available trials for each person are from one day, and P004 has already been inspected during development. These scores cannot establish later-session or independent new-patient performance. The current GUI was not redesigned for v2.

## Predict a new recording

Choose a trusted saved model and a new filtered CSV using **Browse recording** or paste its path. Select **Predict activity**. The result card shows the recording's predicted activity, model confidence, and acceptance status, with separate duration, model-rate, and window-count cards. Low-confidence results are explicitly marked rather than presented as accepted activities. Inference runs in the background with progress and cancellation; closing waits safely for the current batch. Changing the input, model, or sample rate clears the old result.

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
python -m emg_activitynet.replay data/P002/emg_P002_trial3_walking_filtered.csv --model artifacts_v1/emg_activitynet_model.joblib
```

This writes rolling probabilities/predictions to `artifacts_v1/replay_predictions.csv` and recording aggregation to `artifacts_v1/replay_summary.json`.

After prediction in the GUI, playback is optional: use **Play recording**, pause/resume, **Show full recording**, and 0.5×/1×/2×/maximum speed. Signals show a rolling ten-second view; probabilities, timelines, and table rows update as windows are revealed. This is prerecorded playback, not live sensor acquisition. The complete recording result stays visible in its separate card. **Export predictions** saves the complete predictions CSV and summary JSON. **Save chart** exports the active signal, spectrum, or timeline plot to PNG.

`low_confidence/unknown` means a known-class prediction fell below the out-of-fold fifth-percentile confidence threshold. It does not validate recognition of genuinely unseen activities.

## Tests

```powershell
python -m unittest discover -s tests -v
```

The suite exercises feature schemas, sampling, dataset errors, recording leakage boundaries, calibration/inference contracts, normalization, artifacts, resume/cancellation, the Tkinter worker thread and replay, chart units, and user accounts. GUI tests create a hidden Tk window and are skipped when no display is available.

After a submission run, validate its saved acceptance gate and replay:

```powershell
$env:EMG_RUN_SUBMISSION_TEST = '1'
python -m unittest discover -s tests -v
```

## Scientific limits

The experiment is a within-person, across-trial proof of concept. Overlapping windows are correlated, and three trials from one participant cannot establish population performance or statistical significance. Model-family selection uses outer CV scores; independent future sessions are needed for confirmation. Replaying the final model on one of its training recordings is a functional demonstration; use out-of-fold scores for performance claims.

See [docs/SUBMISSION.md](docs/SUBMISSION.md) for the observed benchmark, viva/demo sequence, and submission checklist.
