"""PyQt6 submission application: inspect, train, evaluate, and replay EMG."""

from __future__ import annotations

import importlib.metadata
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import get_data_path
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6.QtCore import QObject, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QFont, QFontDatabase
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from .artifacts import load_artifact
from .data import catalog_dataset
from .experiment import (
    CancelToken,
    ExperimentCancelled,
    ExperimentConfig,
    atomic_json,
    run_experiment,
)
from .replay import predict_recording
from .reporting import (
    calibration_figure,
    comparison_figure,
    confusion_figure,
    export_report,
    importance_figure,
    learning_figure,
)

ROOT = Path(__file__).resolve().parents[1]
STYLE = """
QMainWindow {background:#f4f7fb;}
QTabWidget::pane {border:1px solid #d8e1ed; background:white;}
QTabBar::tab {padding:10px 16px; background:#e8eef5;}
QTabBar::tab:selected {background:#2457a7; color:white;}
QGroupBox {font-weight:600; border:1px solid #d5dde8; border-radius:7px; margin-top:10px; padding:12px;}
QPushButton {background:#2457a7; color:white; border:0; border-radius:5px; padding:8px 12px;}
QPushButton:disabled {background:#9ba9ba;}
QLabel#hero {font-size:26px; font-weight:700; color:#17345f;}
QLabel#metric {font-size:19px; font-weight:700; color:#2457a7;}
QTableWidget {gridline-color:#e4e9ef; alternate-background-color:#f1f5fa;}
"""


def configure_application_font(app):
    font_id = QFontDatabase.addApplicationFont(
        str(Path(get_data_path()) / "fonts/ttf/DejaVuSans.ttf")
    )
    families = QFontDatabase.applicationFontFamilies(font_id) if font_id >= 0 else []
    if families:
        app.setFont(QFont(families[0], 9))


def label(text, metric=False):
    widget = QLabel(text)
    widget.setWordWrap(True)
    if metric:
        widget.setObjectName("metric")
    return widget


def button(text, callback):
    widget = QPushButton(text)
    widget.clicked.connect(callback)
    return widget


def table(headers):
    widget = QTableWidget(0, len(headers))
    widget.setHorizontalHeaderLabels(headers)
    widget.setAlternatingRowColors(True)
    widget.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    widget.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
    widget.horizontalHeader().setSectionResizeMode(
        QHeaderView.ResizeMode.ResizeToContents
    )
    widget.horizontalHeader().setStretchLastSection(True)
    return widget


def fill_table(widget, rows):
    widget.setRowCount(len(rows))
    for row, values in enumerate(rows):
        for column, value in enumerate(values):
            widget.setItem(row, column, QTableWidgetItem(str(value)))


class PlotCanvas(FigureCanvasQTAgg):
    def __init__(self, rows=1):
        figure = Figure(figsize=(8, 4), layout="constrained")
        self.axes = figure.subplots(rows, 1, squeeze=False)[:, 0]
        super().__init__(figure)
        self.setMinimumHeight(200)


class Worker(QObject):
    finished = pyqtSignal(object)
    progress = pyqtSignal(dict)
    failed = pyqtSignal(str)
    cancelled = pyqtSignal()
    done = pyqtSignal()

    def __init__(self, function, token):
        super().__init__()
        self.function = function
        self.token = token

    def run(self):
        try:
            result = self.function(self.progress.emit, self.token)
            self.token.check()
            self.finished.emit(result)
        except ExperimentCancelled:
            self.cancelled.emit()
        except Exception as error:  # noqa: BLE001 - worker boundary must surface all failures to the GUI
            self.failed.emit(f"{type(error).__name__}: {error}")
        finally:
            self.done.emit()


class MainWindow(QMainWindow):
    def __init__(self, auto_load=True):
        super().__init__()
        self.setWindowTitle("EMG-ActivityNet v1 • Activity recognition")
        self.resize(1320, 880)
        self.setStyleSheet(STYLE)
        self.data_dir = ROOT / "data"
        self.output_dir = ROOT / "artifacts_v1"
        self.metrics = None
        self.catalog = None
        self.jobs = {}
        self.close_when_idle = False
        self.replay_frame = self.replay_summary = self.replay_recording = None
        self.replay_index = 0
        self.replay_classes = []
        self.model_path = self.output_dir / "emg_activitynet_model.joblib"
        self.csv_path = None
        self.loaded_config = ExperimentConfig()
        self.tabs = QTabWidget()
        for title, factory in (
            ("Dashboard", self._dashboard_page),
            ("Dataset", self._dataset_page),
            ("Train", self._training_page),
            ("Evaluation", self._results_page),
            ("Replay", self._replay_page),
            ("About", self._about_page),
        ):
            self.tabs.addTab(factory(), title)
        self.setCentralWidget(self.tabs)
        self.statusBar().showMessage("Ready")
        self._refresh_dashboard()
        if auto_load and self.data_dir.exists():
            QTimer.singleShot(0, self._load_dataset)

    def _dashboard_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        title = label("EMG-ActivityNet")
        title.setObjectName("hero")
        layout.addWidget(title)
        layout.addWidget(
            label("Recognize movement from four channels of muscle activity")
        )
        row = QHBoxLayout()
        self.dataset_metric = label("Loading dataset…", True)
        self.model_metric = label("No trained model", True)
        self.score_metric = label("—", True)
        for heading, widget in (
            ("Dataset", self.dataset_metric),
            ("Selected model", self.model_metric),
            ("Macro-F1", self.score_metric),
        ):
            box = QGroupBox(heading)
            inner = QVBoxLayout(box)
            inner.addWidget(widget)
            row.addWidget(box)
        layout.addLayout(row)
        self.dashboard_gate = label(
            "Submission target: macro-F1 ≥ 0.80 and above both baselines."
        )
        layout.addWidget(self.dashboard_gate)
        actions = QHBoxLayout()
        for text, index in (
            ("Inspect dataset", 1),
            ("Train models", 2),
            ("Replay recording", 4),
        ):
            actions.addWidget(
                button(text, lambda _=False, i=index: self.tabs.setCurrentIndex(i))
            )
        layout.addLayout(actions)
        self.dashboard_chart = PlotCanvas()
        layout.addWidget(self.dashboard_chart, 1)
        layout.addWidget(
            label(
                "Evaluation uses complete held-out trials. Final saved models are trained on all recordings for demonstration."
            )
        )
        return page

    def _dataset_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        row = QHBoxLayout()
        row.addWidget(button("Choose dataset", self._choose_data_dir))
        self.validate_button = button("Validate", self._load_dataset)
        row.addWidget(self.validate_button)
        self.data_path_label = label(str(self.data_dir))
        row.addWidget(self.data_path_label, 1)
        row.addWidget(button("Export validation", self._export_validation))
        layout.addLayout(row)
        self.dataset_status = label(
            "CSV files are catalogued by activity, trial, and file type."
        )
        layout.addWidget(self.dataset_status)
        self.dataset_table = table(
            ["Status", "Activity", "Trial", "Duration (s)", "Rate (Hz)", "File"]
        )
        self.dataset_table.cellClicked.connect(self._plot_recording)
        self.signal_canvas = PlotCanvas(4)
        self.raw_overlay = QCheckBox("Compare filtered signal with its raw companion")
        self.raw_overlay.stateChanged.connect(
            lambda _: self._plot_recording(max(0, self.dataset_table.currentRow()))
        )
        layout.addWidget(self.raw_overlay)
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(self.dataset_table)
        splitter.addWidget(self.signal_canvas)
        splitter.setSizes([260, 430])
        layout.addWidget(splitter, 1)
        self.validation_details = label(
            "Select a file to inspect its signals and acquisition diagnostics."
        )
        layout.addWidget(self.validation_details)
        return page

    def _training_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        box = QGroupBox("Training configuration")
        form = QFormLayout(box)
        self.training_data_label = label(str(self.data_dir))
        form.addRow("Dataset", self.training_data_label)
        self.output_label = label(str(self.output_dir))
        row = QWidget()
        rl = QHBoxLayout(row)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(button("Choose output", self._choose_output_dir))
        rl.addWidget(self.output_label, 1)
        form.addRow("Save to", row)
        self.profile = QComboBox()
        self.profile.addItems(["Submission", "Quick preview"])
        self.profile.currentIndexChanged.connect(self._profile_changed)
        form.addRow("Profile", self.profile)
        self.epochs = QSpinBox()
        self.epochs.setRange(1, 80)
        self.epochs.setValue(80)
        self.trees = QSpinBox()
        self.trees.setRange(50, 2000)
        self.trees.setValue(700)
        self.trees.setSingleStep(50)
        self.threads = QSpinBox()
        self.threads.setRange(1, 8)
        self.threads.setValue(2)
        form.addRow("Maximum DL epochs", self.epochs)
        form.addRow("Base ExtraTrees count", self.trees)
        form.addRow("CPU threads", self.threads)
        self.resume = QCheckBox("Resume completed folds when data and settings match")
        self.resume.setChecked(True)
        form.addRow(self.resume)
        choices = QWidget()
        cl = QHBoxLayout(choices)
        cl.setContentsMargins(0, 0, 0, 0)
        self.model_checks = {}
        for name, title in (
            ("feature_random_forest", "RF baseline"),
            ("cnn", "CNN baseline"),
            ("enhanced_extra_trees", "Enhanced ML"),
            ("temporal_feature_net", "Temporal DL"),
            ("hybrid_ensemble", "Ensemble"),
        ):
            checkbox = QCheckBox(title)
            checkbox.setChecked(True)
            cl.addWidget(checkbox)
            self.model_checks[name] = checkbox
        form.addRow("Models", choices)
        layout.addWidget(box)
        self.profile_help = label(
            "Submission: 3 outer trials, inner-only tuning, 3 DL seeds, early stopping. CPU training may take several minutes."
        )
        layout.addWidget(self.profile_help)
        controls = QHBoxLayout()
        self.train_button = button("Train and evaluate", self._start_training)
        self.cancel_button = button("Cancel", self._cancel_training)
        self.cancel_button.setEnabled(False)
        controls.addWidget(self.train_button)
        controls.addWidget(self.cancel_button)
        controls.addWidget(button("Save configuration", self._save_config))
        controls.addWidget(button("Load configuration", self._load_config))
        layout.addLayout(controls)
        self.train_progress = QProgressBar()
        self.train_progress.setRange(0, 100)
        self.training_status = label("Ready")
        self.train_log = QTextEdit()
        self.train_log.setReadOnly(True)
        layout.addWidget(self.train_progress)
        layout.addWidget(self.training_status)
        layout.addWidget(self.train_log, 1)
        return page

    def _profile_changed(self, index):
        self.epochs.setValue(8 if index else 80)
        self.trees.setValue(100 if index else 700)
        if self.output_dir in (ROOT / "artifacts_v1", ROOT / "artifacts_v1/preview"):
            self.output_dir = ROOT / (
                "artifacts_v1/preview" if index else "artifacts_v1"
            )
            self.output_label.setText(str(self.output_dir))
        self.profile_help.setText(
            "Quick preview: smaller tree search, one DL seed, 8 epochs. Scores are preview results."
            if index
            else "Submission: inner-only tuning, three DL seeds, early stopping up to 80 epochs."
        )

    def _results_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        controls = QHBoxLayout()
        controls.addWidget(button("Load results", self._choose_metrics))
        controls.addWidget(button("Export report", self._export_report))
        self.result_model = QComboBox()
        self.result_model.currentTextChanged.connect(self._model_result_changed)
        controls.addWidget(self.result_model, 1)
        layout.addLayout(controls)
        self.result_summary = label(
            "Train or load metrics.json to inspect model performance."
        )
        layout.addWidget(self.result_summary)
        self.results_table = table(
            ["Model", "Accuracy", "Macro-F1", "Fold mean ± SD", "Recording accuracy"]
        )
        self.results_table.setMaximumHeight(200)
        layout.addWidget(self.results_table)
        self.detail_tabs = QTabWidget()
        layout.addWidget(self.detail_tabs, 1)
        self.fold_table = table(
            ["Held-out trial", "Train windows", "Test windows", "Accuracy", "Macro-F1"]
        )
        self.class_table = table(["Activity", "Precision", "Recall", "F1", "Support"])
        self.detail_tabs.addTab(self.fold_table, "Folds")
        self.detail_tabs.addTab(self.class_table, "Per class")
        self.result_canvases = {}
        for title in ("Confusion", "Calibration", "Learning", "Features"):
            canvas = PlotCanvas()
            self.result_canvases[title] = canvas
            self.detail_tabs.addTab(canvas, title)
        return page

    def _replay_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        controls = QHBoxLayout()
        controls.addWidget(button("Choose model", self._choose_replay_model))
        controls.addWidget(button("Choose CSV", self._choose_replay_csv))
        self.play_button = button("Play", self._toggle_replay)
        self.play_button.setEnabled(False)
        controls.addWidget(self.play_button)
        controls.addWidget(button("Reset", self._reset_replay))
        self.speed = QComboBox()
        self.speed.addItems(["0.5×", "1×", "2×", "Maximum"])
        self.speed.setCurrentText("1×")
        self.speed.currentTextChanged.connect(self._set_replay_speed)
        controls.addWidget(label("Speed"))
        controls.addWidget(self.speed)
        controls.addWidget(button("Export replay", self._export_replay))
        layout.addLayout(controls)
        self.replay_source = label(f"Model: {self.model_path.name}")
        layout.addWidget(self.replay_source)
        self.replay_label = label("Choose a recording to start.", True)
        layout.addWidget(self.replay_label)
        self.confidence_gauge = QProgressBar()
        self.confidence_gauge.setRange(0, 100)
        self.confidence_gauge.setFormat("Confidence %p%")
        layout.addWidget(self.confidence_gauge)
        plots = QSplitter(Qt.Orientation.Horizontal)
        self.replay_canvas = PlotCanvas(4)
        self.probability_canvas = PlotCanvas()
        plots.addWidget(self.replay_canvas)
        plots.addWidget(self.probability_canvas)
        plots.setSizes([850, 350])
        self.timeline_canvas = PlotCanvas()
        self.timeline_canvas.setMaximumHeight(230)
        self.replay_table = table(
            ["Window end", "Prediction", "Confidence", "Accepted", "Smoothed"]
        )
        bottom = QTabWidget()
        bottom.addTab(self.timeline_canvas, "Activity timeline")
        bottom.addTab(self.replay_table, "Prediction table")
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(plots)
        splitter.addWidget(bottom)
        splitter.setSizes([420, 220])
        layout.addWidget(splitter, 1)
        self.replay_timer = QTimer(self)
        self.replay_timer.timeout.connect(self._advance_replay)
        self.replay_timer.setInterval(500)
        return page

    def _about_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        text = QTextEdit()
        text.setReadOnly(True)
        versions = "<br>".join(
            f"{name}: {importlib.metadata.version(name)}"
            for name in ("PyQt6", "torch", "scikit-learn", "numpy")
        )
        text.setHtml(
            "<h2>EMG-ActivityNet v1</h2><p>Enhanced EMG features and ExtraTrees, a dual-branch temporal network with channel attention, and a calibrated ensemble.</p>"
            "<p>Model configuration, early stopping, temperature calibration, and blend weights are chosen from inner held-out trials. Outer test trials supply the reported scores.</p>"
            "<p>Acquisition row order is preserved. Packet arrival timestamps in this dataset can reverse; the waveform clock uses the measured median positive interval. Incomplete channel rows are removed and reported.</p>"
            "<p>The dataset has one participant and three trials per activity. Future sessions are needed to confirm generalization. Low-confidence rejection is a confidence rule, not validation of unseen activities.</p>"
            "<p>Replay simulates a CSV stream. Joblib artifacts should be loaded from trusted local sources.</p>"
            f"<h3>Dependencies</h3><p>{versions}</p>"
        )
        layout.addWidget(text)
        return page

    def _start_job(self, name, function, callback):
        if self.jobs:
            self.statusBar().showMessage(
                "Wait for the active operation to finish, or cancel training."
            )
            return False
        token = CancelToken()
        thread = QThread(self)
        worker = Worker(function, token)
        worker.moveToThread(thread)
        self.jobs[name] = (thread, worker, token)
        thread.started.connect(worker.run)
        worker.finished.connect(callback)
        worker.progress.connect(self._progress)
        worker.failed.connect(self._operation_failed)
        worker.cancelled.connect(self._operation_cancelled)
        worker.done.connect(thread.quit)
        worker.done.connect(worker.deleteLater)
        thread.finished.connect(lambda n=name: self._job_finished(n))
        thread.finished.connect(thread.deleteLater)
        self.train_button.setEnabled(False)
        self.validate_button.setEnabled(False)
        self.cancel_button.setEnabled(name == "training")
        self.statusBar().showMessage(f"{name.capitalize()} in progress…")
        thread.start()
        return True

    def _job_finished(self, name):
        self.jobs.pop(name, None)
        self.train_button.setEnabled(True)
        self.validate_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        if self.close_when_idle:
            self.close()

    def _operation_failed(self, message):
        self.train_log.append(message)
        self.statusBar().showMessage("Operation failed")
        self.training_status.setText(message)
        if not self.close_when_idle:
            QMessageBox.critical(self, "Operation failed", message)

    def _operation_cancelled(self):
        self.training_status.setText(
            "Cancelled. Restart with matching settings to resume completed folds."
        )
        self.train_log.append(self.training_status.text())
        self.statusBar().showMessage("Cancelled")

    def _progress(self, event):
        if "percent" in event:
            self.train_progress.setValue(round(event["percent"]))
        elapsed = int(event.get("elapsed_s", 0))
        self.training_status.setText(
            f"{event['message']} · {elapsed // 60:02d}:{elapsed % 60:02d}"
        )
        if "epoch" not in event or event["epoch"] % 5 == 0:
            self.train_log.append(event["message"])

    def _choose_data_dir(self):
        path = QFileDialog.getExistingDirectory(
            self, "Dataset folder", str(self.data_dir)
        )
        if path:
            self.data_dir = Path(path)
            self.data_path_label.setText(path)
            self.training_data_label.setText(path)
            self._load_dataset()

    def _choose_output_dir(self):
        path = QFileDialog.getExistingDirectory(
            self, "Output folder", str(self.output_dir)
        )
        if path:
            self.output_dir = Path(path)
            self.output_label.setText(path)

    def _load_dataset(self):
        directory = self.data_dir
        self._start_job(
            "validation",
            lambda progress, token: catalog_dataset(directory),
            self._dataset_ready,
        )

    def _dataset_ready(self, catalog):
        self.catalog = catalog
        classes = {r.exercise for r in catalog["recordings"]}
        invalid = [e for e in catalog["files"] if e["status"] == "invalid"]
        self.dataset_metric.setText(
            f"{len(catalog['recordings'])} recordings / {len(classes)} activities"
        )
        self.dataset_status.setText(
            f"{len(catalog['recordings'])} usable · {len(invalid)} invalid · {sum(e['status'] == 'excluded' for e in catalog['files'])} raw/long companions"
        )
        rows = [
            [
                e["status"],
                e.get("activity", "—"),
                e.get("trial", "—"),
                f"{e['duration_s']:.1f}" if "duration_s" in e else "—",
                f"{e['sample_rate_hz']:.1f}" if "sample_rate_hz" in e else "—",
                e["file"],
            ]
            for e in catalog["files"]
        ]
        fill_table(self.dataset_table, rows)
        self.statusBar().showMessage("Dataset validation complete")

    def _plot_recording(self, row, _column=0):
        if not self.catalog:
            return
        entry = self.catalog["files"][row]
        if entry["status"] == "invalid":
            self.validation_details.setText(entry["reason"])
            return
        path = Path(entry["path"])
        recordings = {r.path.name: r for r in self.catalog["recordings"]}
        if path.name in recordings:
            recording = recordings[path.name]
            values = recording.samples
            times = recording.times_s
            diagnostics = f"Removed rows: edges {recording.edge_rows_removed}, interior {recording.interior_rows_removed}. Packet timestamp reversals: {recording.timing_reversals}; duplicates: {recording.timing_duplicates}."
        else:
            frame = pd.read_csv(path, comment="#")
            if "channel" in frame:
                series = [
                    frame[frame.channel == i].filtered_mV.to_numpy()
                    for i in range(1, 5)
                ]
                size = min(map(len, series))
                values = np.column_stack([s[:size] for s in series])
            else:
                columns = [f"muscle{i}_raw_mV" for i in range(1, 5)]
                values = frame[columns].dropna().to_numpy()
            times = np.arange(len(values)) / 1000
            diagnostics = "Companion signal preview; raw/long files are excluded from model training."
        self.validation_details.setText(f"{path.name} · {diagnostics}")
        step = max(1, len(values) // 4000)
        for channel, axis in enumerate(self.signal_canvas.axes):
            axis.clear()
            axis.plot(
                times[::step],
                values[::step, channel],
                linewidth=0.7,
                label="Selected signal",
            )
            axis.set_ylabel(f"M{channel + 1}")
            axis.grid(alpha=0.2)
        if self.raw_overlay.isChecked() and path.name in recordings:
            raw_path = path.with_name(path.name.replace("_filtered.csv", "_raw.csv"))
            if raw_path.exists():
                raw = (
                    pd.read_csv(raw_path, comment="#")[
                        [f"muscle{i}_raw_mV" for i in range(1, 5)]
                    ]
                    .dropna()
                    .to_numpy()
                )
                raw_time = np.arange(len(raw)) / recording.sample_rate_hz
                raw_step = max(1, len(raw) // 4000)
                for channel, axis in enumerate(self.signal_canvas.axes):
                    axis.plot(
                        raw_time[::raw_step],
                        raw[::raw_step, channel],
                        color="#b46a40",
                        linewidth=0.5,
                        alpha=0.5,
                        label="Raw",
                    )
                self.signal_canvas.axes[0].legend(loc="upper right")
        self.signal_canvas.axes[-1].set_xlabel("Time (s)")
        self.signal_canvas.draw_idle()

    def _export_validation(self):
        if not self.catalog:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Validation report", "dataset_validation.json", "JSON (*.json)"
        )
        if path:
            atomic_json(path, {"files": self.catalog["files"]})

    def _current_config(self):
        quick = self.profile.currentIndex() == 1
        return replace(
            self.loaded_config,
            data_dir=str(self.data_dir),
            output_dir=str(self.output_dir),
            epochs=self.epochs.value(),
            extra_trees=self.trees.value(),
            cpu_threads=self.threads.value(),
            resume=self.resume.isChecked(),
            profile="quick" if quick else "submission",
            rf_trees=100 if quick else 300,
            baseline_epochs=2 if quick else 15,
            models=tuple(n for n, c in self.model_checks.items() if c.isChecked()),
        )

    def _start_training(self):
        config = self._current_config()
        try:
            config.validate()
        except ValueError as error:
            QMessageBox.warning(self, "Invalid settings", str(error))
            return
        self.train_progress.setValue(0)
        self._start_job(
            "training",
            lambda progress, token: run_experiment(config, progress, token),
            self._training_finished,
        )

    def _cancel_training(self):
        if "training" in self.jobs:
            self.jobs["training"][2].cancel()
            self.cancel_button.setEnabled(False)
            self.training_status.setText("Cancelling after the current batch…")

    def _training_finished(self, result):
        self._render_metrics(result.report)
        self.model_path = result.artifact_path
        self.replay_source.setText(f"Model: {self.model_path}")
        self.train_progress.setValue(100)
        self.tabs.setCurrentIndex(3)
        self.statusBar().showMessage("Training completed")

    def _save_config(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save experiment settings", "experiment_config.json", "JSON (*.json)"
        )
        if path:
            atomic_json(path, asdict(self._current_config()))

    def _load_config(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Load settings", str(self.output_dir), "JSON (*.json)"
        )
        if not path:
            return
        try:
            config = ExperimentConfig.from_dict(
                json.loads(Path(path).read_text(encoding="utf-8"))
            )
            config.validate()
            self.loaded_config = config
            self.data_dir = Path(config.data_dir)
            self.output_dir = Path(config.output_dir)
            self.data_path_label.setText(str(self.data_dir))
            self.training_data_label.setText(str(self.data_dir))
            self.output_label.setText(str(self.output_dir))
            self.profile.setCurrentIndex(1 if config.profile == "quick" else 0)
            self.epochs.setValue(config.epochs)
            self.trees.setValue(config.extra_trees)
            self.threads.setValue(config.cpu_threads)
            self.resume.setChecked(config.resume)
            for name, checkbox in self.model_checks.items():
                checkbox.setChecked(name in config.models)
        except (ValueError, TypeError, OSError) as error:
            QMessageBox.critical(self, "Invalid configuration", str(error))

    def _choose_metrics(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open experiment metrics", str(self.output_dir), "JSON (*.json)"
        )
        if path:
            try:
                self._render_metrics(json.loads(Path(path).read_text(encoding="utf-8")))
            except (ValueError, KeyError, TypeError, OSError) as error:
                QMessageBox.critical(self, "Invalid results", str(error))

    def _set_figure(self, canvas, figure):
        old = canvas.figure
        canvas.figure = figure
        figure.set_canvas(canvas)
        canvas.axes = np.asarray(figure.axes)
        old.clear()
        canvas.draw_idle()

    def _render_metrics(self, report):
        if not {"models", "dataset", "selected_model"} <= report.keys():
            raise ValueError("Expected experiment metrics.json")
        self.metrics = report
        rows = []
        for name, model in report["models"].items():
            overall = model["overall"]
            recording = model.get("recording_level", {}).get("accuracy")
            rows.append(
                [
                    name,
                    f"{overall['accuracy']:.3f}",
                    f"{overall['macro_f1']:.3f}",
                    f"{model.get('mean_fold_macro_f1', overall['macro_f1']):.3f} ± {model.get('std_fold_macro_f1', 0):.3f}",
                    f"{recording:.3f}" if recording is not None else "—",
                ]
            )
        fill_table(self.results_table, rows)
        selected = report["selected_model"]
        score = report["models"][selected]["overall"]["macro_f1"]
        self.model_metric.setText(selected.replace("_", " "))
        self.score_metric.setText(f"{score:.3f}")
        acceptance = report.get("acceptance", {})
        gate = (
            "PASS"
            if acceptance.get("passed") and acceptance.get("submission_profile")
            else "PREVIEW / NOT VERIFIED"
        )
        self.dashboard_gate.setText(
            f"Submission gate: {gate} · target macro-F1 0.80 with improvement over both baselines"
        )
        self.result_summary.setText(
            f"Selected: {selected} · macro-F1 {score:.3f} · {gate}"
        )
        self.result_model.blockSignals(True)
        self.result_model.clear()
        self.result_model.addItems(report["models"])
        self.result_model.setCurrentText(selected)
        self.result_model.blockSignals(False)
        self._set_figure(self.dashboard_chart, comparison_figure(report))
        self._model_result_changed(selected)

    def _model_result_changed(self, name):
        if not self.metrics or name not in self.metrics["models"]:
            return
        model = self.metrics["models"][name]
        fill_table(
            self.fold_table,
            [
                [
                    f["held_out_trial"],
                    f["train_windows"],
                    f["test_windows"],
                    f"{f['accuracy']:.3f}",
                    f"{f['macro_f1']:.3f}",
                ]
                for f in model["folds"]
            ],
        )
        report = model["overall"]["classification_report"]
        fill_table(
            self.class_table,
            [
                [
                    c,
                    f"{report[c]['precision']:.3f}",
                    f"{report[c]['recall']:.3f}",
                    f"{report[c]['f1-score']:.3f}",
                    int(report[c]["support"]),
                ]
                for c in self.metrics["dataset"]["classes"]
            ],
        )
        for title, figure in (
            ("Confusion", confusion_figure(self.metrics, name)),
            ("Calibration", calibration_figure(self.metrics, name)),
            ("Learning", learning_figure(self.metrics)),
            ("Features", importance_figure(self.metrics)),
        ):
            self._set_figure(self.result_canvases[title], figure)

    def _export_report(self):
        if not self.metrics:
            return
        path = QFileDialog.getExistingDirectory(
            self, "Export report folder", str(self.output_dir)
        )
        if path:
            report = self.metrics
            self._start_job(
                "export",
                lambda progress, token: export_report(report, path),
                lambda _: self.statusBar().showMessage("Report exported"),
            )

    def _choose_replay_model(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose trusted local model", str(self.output_dir), "Model (*.joblib)"
        )
        if path:
            self.model_path = Path(path)
            self._prepare_replay_if_ready()

    def _choose_replay_csv(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Replay filtered CSV", str(self.data_dir), "CSV (*.csv)"
        )
        if path:
            self.csv_path = Path(path)
            self._prepare_replay_if_ready()

    def _prepare_replay_if_ready(self):
        if self.jobs:
            self.statusBar().showMessage(
                "Wait for the current operation before preparing replay."
            )
            return
        self.replay_timer.stop()
        self.play_button.setEnabled(False)
        self.replay_frame = self.replay_summary = self.replay_recording = None
        self.replay_index = 0
        self.replay_table.setRowCount(0)
        if self.csv_path is None:
            return
        if not self.model_path.exists():
            self.replay_label.setText("Choose an existing trained model first.")
            return
        model_path, csv_path = self.model_path, self.csv_path
        self.replay_label.setText("Preparing recording…")

        def prepare(progress, token):
            artifact = load_artifact(model_path)
            return predict_recording(csv_path, artifact, progress, token), artifact[
                "class_names"
            ]

        self._start_job("replay", prepare, self._replay_ready)

    def _replay_ready(self, value):
        result, classes = value
        self.replay_frame = result.frame
        self.replay_summary = result.summary
        self.replay_recording = result.recording
        self.replay_classes = classes
        self._reset_replay()
        self.play_button.setEnabled(True)
        self.replay_source.setText(
            f"Model: {self.model_path.name} · CSV: {self.csv_path.name}"
        )
        self.replay_label.setText(
            f"Ready · {len(result.frame)} rolling windows · final prediction appears after replay"
        )
        self.statusBar().showMessage("Replay ready")

    def _toggle_replay(self):
        if self.replay_frame is None:
            return
        if self.replay_timer.isActive():
            self.replay_timer.stop()
            self.play_button.setText("Play")
        else:
            if self.replay_index >= len(self.replay_frame):
                self._reset_replay()
            self._set_replay_speed(self.speed.currentText())
            self.replay_timer.start()
            self.play_button.setText("Pause")

    def _set_replay_speed(self, value):
        interval = {"0.5×": 1000, "1×": 500, "2×": 250, "Maximum": 20}[value]
        self.replay_timer.setInterval(interval)

    def _draw_replay_signal(self, seconds):
        if self.replay_recording is None:
            return
        r = self.replay_recording
        mask = (r.times_s <= seconds) & (r.times_s >= max(0, seconds - 10))
        times = r.times_s[mask]
        values = r.samples[mask]
        step = max(1, len(times) // 2000)
        for channel, axis in enumerate(self.replay_canvas.axes):
            axis.clear()
            axis.plot(
                times[::step], values[::step, channel], color="#2457a7", linewidth=0.7
            )
            axis.set_xlim(max(0, seconds - 10), max(10, seconds))
            axis.set_ylabel(f"M{channel + 1}")
            axis.grid(alpha=0.2)
        self.replay_canvas.axes[-1].set_xlabel("Acquisition time (s)")
        self.replay_canvas.draw_idle()

    def _advance_replay(self):
        if self.replay_frame is None or self.replay_index >= len(self.replay_frame):
            self.replay_timer.stop()
            return
        item = self.replay_frame.iloc[self.replay_index]
        row = self.replay_table.rowCount()
        self.replay_table.insertRow(row)
        for column, value in enumerate(
            [
                f"{item.window_end_s:.2f}",
                item.predicted_activity,
                f"{item.confidence:.3f}",
                "yes" if item.accepted else "no",
                item.smoothed_activity,
            ]
        ):
            self.replay_table.setItem(row, column, QTableWidgetItem(str(value)))
        self.replay_table.scrollToBottom()
        self.confidence_gauge.setValue(round(item.confidence * 100))
        self.replay_label.setText(
            f"{item.predicted_activity.replace('_', ' ')} · confidence {item.confidence:.1%}"
        )
        self._draw_replay_signal(float(item.window_end_s))
        axis = self.probability_canvas.axes[0]
        axis.clear()
        probabilities = [item[f"probability_{c}"] for c in self.replay_classes]
        axis.barh(
            [c.replace("_", " ") for c in self.replay_classes],
            probabilities,
            color="#2457a7",
        )
        axis.set_xlim(0, 1)
        axis.set_title("Class probability")
        self.probability_canvas.draw_idle()
        self.replay_index += 1
        history = self.replay_frame.iloc[: self.replay_index]
        mapping = {c: i for i, c in enumerate(self.replay_classes)}
        mapping["low_confidence/unknown"] = len(self.replay_classes)
        axis = self.timeline_canvas.axes[0]
        axis.clear()
        axis.step(
            history.window_end_s,
            [mapping[c] for c in history.predicted_activity],
            where="post",
            label="Rolling",
        )
        axis.step(
            history.window_end_s,
            [mapping[c] for c in history.smoothed_activity],
            where="post",
            alpha=0.6,
            label="Smoothed",
        )
        axis.set_yticks(range(len(mapping)), [c.replace("_", " ") for c in mapping])
        axis.set_xlabel("Time (s)")
        axis.legend(loc="upper right")
        self.timeline_canvas.draw_idle()
        if self.replay_index >= len(self.replay_frame):
            self.replay_timer.stop()
            self.play_button.setText("Replay again")
            summary = self.replay_summary
            self.replay_label.setText(
                f"Recording: {summary['trial_prediction'].replace('_', ' ')} · confidence {summary['trial_confidence']:.1%} · {'accepted' if summary['trial_accepted'] else 'low confidence'}"
            )

    def _reset_replay(self):
        self.replay_timer.stop()
        self.replay_index = 0
        self.play_button.setText("Play")
        self.replay_table.setRowCount(0)
        self.confidence_gauge.setValue(0)
        self._draw_replay_signal(0)
        if self.replay_frame is not None:
            self.replay_label.setText(
                f"Ready · {len(self.replay_frame)} rolling windows"
            )
        for canvas in (self.probability_canvas, self.timeline_canvas):
            canvas.axes[0].clear()
            canvas.draw_idle()

    def _export_replay(self):
        if self.replay_frame is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Replay predictions", "replay_predictions.csv", "CSV (*.csv)"
        )
        if path:
            self.replay_frame.to_csv(path, index=False)
            atomic_json(
                Path(path).with_name(f"{Path(path).stem}_summary.json"),
                self.replay_summary,
            )
            self.statusBar().showMessage("Replay exported")

    def _refresh_dashboard(self):
        path = self.output_dir / "metrics.json"
        if path.exists():
            try:
                self._render_metrics(json.loads(path.read_text(encoding="utf-8")))
            except (ValueError, KeyError, TypeError):
                self.statusBar().showMessage("Saved metrics could not be loaded")

    def closeEvent(self, event):
        if self.jobs:
            self.close_when_idle = True
            for _, _, token in self.jobs.values():
                token.cancel()
            self.statusBar().showMessage(
                "Finishing the current operation before closing…"
            )
            event.ignore()
        else:
            self.replay_timer.stop()
            event.accept()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("EMG-ActivityNet v1")
    configure_application_font(app)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
