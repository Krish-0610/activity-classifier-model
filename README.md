# EMG-ActivityNet

A Python/Tkinter project for lower-limb activity recognition from four filtered EMG channels. The desktop GUI is a prediction-only workspace: sign in, select a filtered recording and a saved model, predict its activity, and explore the signals, window decisions, and class probabilities. All training and inference run on CPU. Training and evaluation remain available through Python and the CLI; raw-EMG filtering and cross-participant generalization models are not implemented in this codebase.

The local `data/` folder contains recordings for participants `P002`, `P003`, and `P004` (27 wide filtered recordings per participant—nine activities × three trials—alongside raw and long-format companions, 81 wide filtered files in total). Activity classes are discovered dynamically from each recording's `# exercise=...` metadata header rather than hardcoded (`P002` uses `calf_raise`; `P003` and `P004` use `calf_raises`).

## Project layout

```text
emg_activitynet/
    common.py              # CancelToken, ExperimentCancelled, and atomic JSON/joblib writes
    paths.py               # Repository root shared by CLI/GUI defaults and resume paths
    data/
        recordings.py      # CSV discovery, metadata parsing, timestamp audit, resampling, windowing
        features.py        # 40 baseline features and 156 enhanced time/frequency/cross-channel features
    models/
        classifiers.py     # RandomForest, ExtraTrees, baseline CNN, TemporalNet, CNNBundle, temperature scaling
        artifacts.py       # Trusted joblib artifact loading and contract validation (format v1 and v2)
    training/
        experiment.py      # ExperimentConfig and 5-stage nested leave-one-trial-out experiment
        cli.py             # CLI parser and runner for python -m emg_activitynet.train
    inference/
        replay.py          # Recording prediction, raw-input guard, causal smoothing, and CLI replay
    evaluation/
        metrics.py         # Accuracy, macro-F1, ECE/NLL calibration, causal EMA, recording voting, rejection threshold
        reporting.py       # Markdown/CSV tables and Matplotlib PNG export
    ui/
        application.py     # Tkinter prediction studio (LoginDialog, MainWindow, playback, exports)
        accounts.py        # Local SQLite user accounts (salted scrypt hashes) and prediction history
        plotting.py        # Extrema-preserving signal downsampling and Matplotlib canvas helpers
    gui.py                 # Entry wrapper for python -m emg_activitynet.gui
    train.py               # Entry wrapper for python -m emg_activitynet.train
    replay.py              # Entry wrapper for python -m emg_activitynet.replay
launch_gui.py              # Root script to launch the desktop GUI directly
notebooks/
    plot_emg_signals.ipynb # P002 raw/filtered/long signal exploration and spectral analysis
    results_report.ipynb   # Saved metrics.json and confusion-matrix inspection
tests/
    test_accounts.py       # User registration, authentication, and isolated history checks
    test_data_pipeline.py  # Metadata parsing, window provenance, 40/156 feature schema checks
    test_experiment.py     # Leakage boundaries, resampling consistency, resume, cancel, acceptance gate
    test_gui.py            # End-to-end Tkinter prediction, history, and playback tests
    test_models.py         # CNNBundle legacy path compatibility, RF/ExtraTrees/CNN checks
    test_replay.py         # Deterministic confidence-threshold rejection contract
data/                      # Local EMG datasets (ignored by Git)
artifacts_P002/            # Saved P002 submission run outputs (ignored by Git)
artifacts_P003/            # Saved P003 submission run outputs (ignored by Git)
artifacts_P004/            # Saved P004 submission run outputs (ignored by Git)
```

Run commands from the repository root. The top-level wrappers (`emg_activitynet.gui`, `emg_activitynet.train`, `emg_activitynet.replay`, and [launch_gui.py](launch_gui.py)) preserve the CLI/launch entry points, while `emg_activitynet.data` and `emg_activitynet.models` re-export core symbols (including the `CNNBundle` import path used by saved joblib artifacts).

The notebooks ([plot_emg_signals.ipynb](notebooks/plot_emg_signals.ipynb) and [results_report.ipynb](notebooks/results_report.ipynb)) locate the repository root whether started from the root directory or `notebooks/`. By default, `results_report.ipynb` reads `artifacts_v1/metrics.json`; update its `ARTIFACT_DIR` variable (for example to `artifacts_P002`, `artifacts_P003`, or `artifacts_P004`) to inspect a specific run.

## Setup and launch

Use Python 3.11–3.13. From the repository root on Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m emg_activitynet.gui
```

To reproduce the exact dependency versions recorded for the saved benchmark runs, install CPU PyTorch and the lock file:

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

If dependencies are already installed, launch with `python -m emg_activitynet.gui` or `python launch_gui.py`. Tkinter ships with standard Python installations; Matplotlib embeds charts via [plotting.py](emg_activitynet/ui/plotting.py).

On startup, the GUI prompts you to sign in or click **Create account**. Accounts and per-user prediction histories are stored locally in `users.sqlite3` at the repository root (ignored by Git) using salted `scrypt` password hashes (`emg_activitynet/ui/accounts.py`). Completed predictions are logged under the **My history** tab; double-clicking a history row reloads that recording path and model path.

The GUI defaults its file dialogs to `data/` and `artifacts_v1/` (with default model path `artifacts_v1/emg_activitynet_model.joblib`) regardless of working directory. If you trained into a participant-specific folder such as `artifacts_P002/`, click **Choose model…** to select `artifacts_P002/emg_activitynet_model.joblib`.

## Model pipeline

1. **Load & audit:** `discover_filtered_files()` selects only `*_filtered.csv` wide files (excluding `*_long_filtered.csv` and `*_raw.csv`). `load_recording()` parses `# exercise=...` and `# trial_no=...` headers, aligns complete four-channel rows, and audits acquisition timestamps.
2. **Resample:** `resample_recording()` normalizes signals to `1,000 Hz` via `scipy.signal.resample_poly`.
3. **Window:** `make_windows()` builds 1.0-second windows with a 0.5-second hop (`(n_windows, 4, 1000)`), preserving trial and recording provenance.
4. **Nested leave-one-trial-out CV:** Each outer fold holds out one trial completely for reporting; inner trials exclusively handle hyperparameter search, early stopping, temperature calibration, and ensemble blending.
5. **Candidate comparison & selection:** Evaluates two baselines (`feature_random_forest`, `cnn`) and three enhanced models (`enhanced_extra_trees`, `temporal_feature_net`, `hybrid_ensemble`), selects the non-baseline candidate with the highest overall outer-CV macro-F1, and refits its deployment configuration on all recordings.

Model families:

- **`feature_random_forest` (baseline):** `StandardScaler` + `RandomForestClassifier` (300 trees, `class_weight="balanced_subsample"`) over 40 base features (10 per channel: RMS, MAV, variance, waveform length, zero crossings, peak-to-peak, total power, mean/median/dominant frequency).
- **`cnn` (baseline):** Compact 1D CNN (`Conv1d(4→32)` + `Conv1d(32→64)` + adaptive average pooling + dropout `0.25`) trained with Adam for 15 epochs (batch size 64).
- **`enhanced_extra_trees`:** `ExtraTreesClassifier` (`class_weight="balanced"`) over 156 features (the 40 base features plus 26 distributional/derivative/Hjorth/spectral-entropy/spectral-band/percentile features per channel, 6 pairwise channel correlations, and 6 pairwise log-RMS ratios). Inner trials search `max_features ∈ {0.8, 0.5, 1.0}`, `min_samples_leaf ∈ {1, 2}`, and `n_estimators ∈ {700, 1000}` (single configuration in `quick` profile).
- **`temporal_feature_net`:** Dual-branch PyTorch network combining a strided `Conv1d(4→32, stride=4)` + three dilated residual blocks (`dilation=1, 2, 4`) with channel attention and avg/max pooling against a 156-feature dense branch (`156→64→32`). Trained with AdamW, class-weighted cross-entropy (`label_smoothing=0.05`), gradient clipping (`5.0`), training-batch augmentation (amplitude jitter, Gaussian noise, bounded time shift, short zero-masking), and inner-trial early stopping (`patience=10`, max 80 epochs). Predictions average seeds `42, 43, 44` (`submission` profile); input and feature scalers are fit on training splits only.
- **`hybrid_ensemble`:** Fits scalar temperature calibration (`[0.25, 4.0]`) on inner-trial predictions for `enhanced_extra_trees` and `temporal_feature_net`, then searches blend weight `w ∈ {1.0, 0.9, ..., 0.0}` (`w * ml + (1 - w) * dl`, ties favoring ML) on inner-trial macro-F1. Deployment uses the modal ExtraTrees config and median inner-derived epochs, temperatures, and blend weight across outer folds.

Primary metrics use unsmoothed, non-rejected windows. Recording-level probability averaging and causal exponential moving average smoothing (`alpha=0.5`) are computed separately. The acceptance gate passes when `profile == "submission"`, selected macro-F1 ≥ 0.80, and the selected model outperforms both freshly evaluated baselines.

### Acquisition timing assumption

The recorded CSVs contain packet-local `datetime_local` timestamps that can duplicate or step backward at packet boundaries, as well as partial rows where not all four channels are populated. Sorting by timestamp would scramble signal order. Instead, `load_recording()` preserves acquisition row order, drops incomplete rows, derives the sampling rate from the median positive timestamp delta, and builds a uniform sample clock while recording `edge_rows_removed`, `interior_rows_removed`, `timing_reversals`, and `timing_duplicates` in validation metrics.

Nested evaluation requires at least two activities and three trials, with every activity present in every trial and no duplicate `(exercise, trial_no)` pairs or identical signals.

## Train from the CLI

`discover_filtered_files()` scans the target `--data-dir` non-recursively, so point `--data-dir` at a participant directory containing `*_filtered.csv` files (for example `data/P002`):

```powershell
python -m emg_activitynet.train --data-dir data/P002 --output-dir artifacts_P002
```

Default `submission` settings (`ExperimentConfig`): 300 RF trees, ExtraTrees search over 700/1,000 trees, up to 80 temporal epochs (patience 10), 15 baseline CNN epochs, batch size 32, seeds `(42, 43, 44)`, and 2 CPU threads. Completed outer folds are checkpointed to `checkpoint.json` and automatically resumed when data fingerprint and settings match; pass `--no-resume` to start fresh.

For a fast smoke run (1 seed, 8 temporal epochs, 2 baseline CNN epochs, 100 RF/ExtraTrees, output defaulting to `artifacts_v1/preview`):

```powershell
python -m emg_activitynet.train --data-dir data/P002 --profile quick
```

To load a saved `ExperimentConfig` JSON and emit structured progress lines:

```powershell
python -m emg_activitynet.train --config artifacts_P002/experiment_config.json --json-progress
```

Explicit CLI flags override `--config` values. Use `--models` to run a subset of `(feature_random_forest, cnn, enhanced_extra_trees, temporal_feature_net, hybrid_ensemble)`; `hybrid_ensemble` requires both `enhanced_extra_trees` and `temporal_feature_net`, and the acceptance gate requires both baselines. `--seed` sets three consecutive seeds `(s, s+1, s+2)`, or pass `--seeds` explicitly.

## Outputs and saved benchmark results

Each completed training run writes to its `--output-dir`:

- `emg_activitynet_model.joblib`: format-version-2 artifact with model weights/estimators, preprocessing contract, ordered class and 156-feature schemas, temperatures, 5th-percentile rejection threshold, dataset fingerprint, and dependency versions.
- `metrics.json`: fold and overall metrics, per-class reports, confusion/calibration (`ECE`, `NLL`), recording accuracy, causally smoothed metrics, split provenance, learning histories, feature importances (when tree-based), and acceptance status.
- `out_of_fold_predictions.csv`: per-window true label and held-out predictions/confidences for every model.
- `experiment_config.json` and `checkpoint.json`: configuration and outer-fold resume state.
- `report/`: `summary.md`, `metrics.json`, `model_comparison.csv`, `per_class.csv`, and five PNG charts (`model_comparison.png`, `confusion_matrix.png`, `calibration.png`, `learning_curves.png`, `feature_importance.png`).

Format-version-1 Random Forest and CNN `.joblib` artifacts remain supported by `load_artifact()`. Only load `.joblib` files from trusted sources because `joblib`/`pickle` deserialization can execute arbitrary code.

### Observed per-participant runs (within-participant LOTO CV)

The three local participant runs (`artifacts_P002/`, `artifacts_P003/`, `artifacts_P004/`) all passed the submission acceptance gate (overall unsmoothed window macro-F1 and recording-level accuracy):

| Participant | Windows | Selected Model | RF (F1 / Rec) | CNN (F1 / Rec) | ExtraTrees (F1 / Rec) | TemporalNet (F1 / Rec) | Hybrid (F1 / Rec) |
|---|---:|---|---:|---:|---:|---:|---:|
| `P002` | 1,275 | `hybrid_ensemble` | 0.7595 / 100% | 0.4896 / 74.1% | 0.8168 / 100% | 0.7917 / 100% | **0.8279 / 100%** |
| `P003` | 973 | `temporal_feature_net` | 0.7460 / 100% | 0.4844 / 63.0% | 0.7779 / 100% | **0.8049 / 100%** | 0.8025 / 100% |
| `P004` | 971 | `hybrid_ensemble` | 0.8523 / 100% | 0.5923 / 70.4% | 0.9109 / 100% | 0.8905 / 100% | **0.9110 / 100%** |

## Predict a new recording and replay

In the GUI, select a recording via **Browse recording…** (or paste its path), select a trusted `.joblib` model via **Choose model…**, and click **Predict activity**. Inference runs in a background thread with progress updates and cancellation; changing the CSV path, model, or fallback sample rate clears prior results.

Inputs must provide the four filtered channels in mV:

```text
muscle1_filtered_mV,muscle2_filtered_mV,muscle3_filtered_mV,muscle4_filtered_mV
```

- Activity/trial metadata headers are optional during prediction.
- If `datetime_local` is present, timestamps determine the input sampling rate; otherwise, the GUI's **Sampling rate if no timestamps (Hz)** spinbox is used (default `1,000 Hz`). Inputs are resampled to the saved model's rate.
- Raw-only CSVs (`muscle1_raw_mV`–`muscle4_raw_mV` without filtered columns) are explicitly rejected.

The workspace displays:

- **Signals:** four color-coded muscle channels in mV (`display_trace()` preserves local extrema when downsampling for display without altering inference samples).
- **Window results:** window end time, predicted activity, confidence, causally smoothed activity, and acceptance flag.
- **Class probabilities:** horizontal percentage bars averaged across the recording or updated per window during playback.

After prediction, optional **Play recording** / **Pause recording** / **Show full recording** controls replay windows at `0.5×`, `1×`, `2×`, or `Maximum` speed over a rolling 10-second signal view. **Export predictions…** saves the predictions CSV and summary JSON; **Save chart…** exports the signal plot as PNG.

`low_confidence/unknown` indicates that window confidence fell below the out-of-fold 5th-percentile threshold of correct training-CV predictions; it is a confidence rejection, not verified out-of-distribution or unseen-activity detection.

### CLI replay

```powershell
python -m emg_activitynet.replay data/P002/emg_P002_trial3_walking_filtered.csv --model artifacts_P002/emg_activitynet_model.joblib
```

By default, `--model` points to `artifacts_v1/emg_activitynet_model.joblib`, `--output` writes to `artifacts_v1/replay_predictions.csv`, and `--summary` writes to `artifacts_v1/replay_summary.json`.

## Tests

```powershell
python -m unittest discover -s tests -v
```

The test suite covers user accounts (`test_accounts.py`), metadata/window/feature schemas (`test_data_pipeline.py`), leakage boundaries, resampling, checkpoint resume, cancellation, and packet timing repairs (`test_experiment.py`), the Tkinter GUI worker and replay (`test_gui.py`), artifact serialization (`test_models.py`), and the confidence-rejection contract (`test_replay.py`). GUI tests require an active display and are skipped automatically when no display is available.

To also run `SubmissionAcceptanceTests` (which specifically validates `artifacts_v1/metrics.json` and `artifacts_v1/emg_activitynet_model.joblib`):

```powershell
$env:EMG_RUN_SUBMISSION_TEST = '1'
python -m unittest discover -s tests -v
```

## Scientific limits

Each experiment evaluates within-participant generalization across three trials collected in a single session. Overlapping windows (1.0 s window, 0.5 s hop) are correlated, and three trials per activity cannot establish population-level generalization or statistical significance. Model-family selection uses outer CV scores; independent future sessions and unseen participants are required for external validation. Replaying a deployed model on a recording included in its final refit demonstrates functionality rather than independent test accuracy.
