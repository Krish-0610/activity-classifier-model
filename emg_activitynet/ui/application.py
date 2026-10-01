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
from PyQt6.QtGui import QColor, QFont, QFontDatabase, QPalette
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
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ..data.recordings import catalog_dataset
from ..evaluation.reporting import (
    MODEL_TITLES,
    calibration_figure,
    comparison_figure,
    confusion_figure,
    export_report,
    importance_figure,
    learning_figure,
)
from ..inference.replay import predict_recording
from ..models.artifacts import load_artifact
from ..paths import PROJECT_ROOT as ROOT
from ..training.experiment import (
    CancelToken,
    ExperimentCancelled,
    ExperimentConfig,
    atomic_json,
    run_experiment,
)

CHANNEL_COLORS = ("#6366f1", "#0891b2", "#f59e0b", "#e45791")
STYLE = """
QWidget {color:#1e293b; selection-background-color:#4f46e5; selection-color:#ffffff;}
QMainWindow, QStatusBar {background:#f3f5fc; color:#475569;}
QTabWidget::pane {border:1px solid #dce3f0; border-radius:12px; background:#f8faff;}
QTabBar::tab {padding:12px 20px; margin:4px 4px 6px 0; background:#e8edf8; color:#334155; border-radius:8px; font-weight:600;}
QTabBar::tab:hover {background:#e0e7ff; color:#3730a3;}
QTabBar::tab:selected {background:#4f46e5; color:#ffffff;}
QGroupBox {background:#ffffff; font-weight:600; border:1px solid #dce3f0; border-radius:12px; margin-top:14px; padding:14px;}
QGroupBox::title {subcontrol-origin:margin; left:14px; padding:0 6px; color:#334155;}
QGroupBox[accent="teal"] {background:#ecfdf5; border-color:#a7e5d6;}
QGroupBox[accent="amber"] {background:#fff7ed; border-color:#fed7aa;}
QGroupBox[accent="indigo"] {background:#eef2ff; border-color:#c7d2fe;}
QGroupBox#heroPanel {background:qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 #eef2ff,stop:1 #e6f9f5); border-color:#d4ddf5; margin-top:0; padding:20px;}
QGroupBox#predictionCard {background:#ecfdf5; border-color:#a7e5d6;}
QGroupBox#predictionCard[state="uncertain"] {background:#fff7ed; border-color:#fed7aa;}
QPushButton {background:#4f46e5; color:#ffffff; border:1px solid #4f46e5; border-radius:8px; padding:9px 14px; font-weight:600;}
QPushButton:hover {background:#4338ca; border-color:#4338ca;}
QPushButton:pressed {background:#3730a3;}
QPushButton:focus {border:2px solid #0891b2;}
QPushButton[variant="secondary"] {background:#ffffff; color:#3730a3; border:1px solid #c7d2fe;}
QPushButton[variant="secondary"]:hover {background:#eef2ff;}
QPushButton[variant="teal"] {background:#0f766e; border-color:#0f766e; color:#ffffff;}
QPushButton[variant="teal"]:hover {background:#115e59;}
QPushButton:disabled {background:#e2e8f0; border-color:#cbd5e1; color:#64748b;}
QLabel {background:transparent; color:#1e293b;}
QLabel#hero {font-size:30px; font-weight:700; color:#312e81;}
QLabel#pageTitle {font-size:23px; font-weight:700; color:#312e81;}
QLabel#metric {font-size:23px; font-weight:700; color:#3730a3;}
QLabel#prediction {font-size:25px; font-weight:700; color:#115e59;}
QLabel#muted {color:#475569;}
QLabel#tag {background:#e0e7ff; color:#3730a3; border-radius:8px; padding:7px 10px; font-weight:600;}
QLineEdit, QTextEdit, QSpinBox, QComboBox {background:#ffffff; color:#1e293b; border:1px solid #cbd5e1; border-radius:7px; padding:7px;}
QLineEdit:focus, QTextEdit:focus, QSpinBox:focus, QComboBox:focus {border:1px solid #6366f1;}
QLineEdit:disabled, QSpinBox:disabled, QComboBox:disabled {background:#f1f5f9; color:#64748b;}
QComboBox QAbstractItemView {background:#ffffff; color:#1e293b; selection-background-color:#4f46e5; selection-color:#ffffff; border:1px solid #c7d2fe;}
QCheckBox {color:#334155; spacing:8px; background:transparent;}
QCheckBox::indicator {width:16px; height:16px; border:1px solid #94a3b8; border-radius:4px; background:#ffffff;}
QCheckBox::indicator:checked {background:#4f46e5; border-color:#4f46e5; image:url("__CHECK_ICON__");}
QComboBox::drop-down {border:0; width:24px;}
QComboBox::down-arrow, QSpinBox::down-arrow {image:url("__DOWN_ICON__"); width:10px; height:10px;}
QSpinBox::up-arrow {image:url("__UP_ICON__"); width:10px; height:10px;}
QSpinBox::up-button, QSpinBox::down-button {width:22px; background:#eef2ff; border:0;}
QProgressBar {background:#e2e8f0; color:#1e293b; border:0; border-radius:7px; text-align:center; min-height:19px;}
QProgressBar::chunk {background:#99dace; border-radius:7px;}
QTableWidget {background:#ffffff; color:#1e293b; gridline-color:#e2e8f0; alternate-background-color:#f0f4fc; border:1px solid #dce3f0; border-radius:8px; selection-background-color:#e0e7ff; selection-color:#312e81;}
QHeaderView::section {background:#e8edf8; color:#334155; padding:9px; border:0; border-bottom:1px solid #dce3f0; font-weight:600;}
QTableCornerButton::section {background:#e8edf8; border:0;}
QSplitter::handle {background:#e2e8f0;}
QToolTip {background:#1e293b; color:#ffffff; border:0; padding:6px;}
QMessageBox {background:#f8faff; color:#1e293b;}
QScrollArea {background:#f8faff; border:0;}
"""
for icon in ("check", "down", "up"):
    STYLE = STYLE.replace(
        f"__{icon.upper()}_ICON__",
        (Path(__file__).parent / "assets" / f"{icon}.svg").as_posix(),
    )


def configure_application_theme(app):
    """Use explicit surface/text roles, even when Windows is in dark mode."""
    app.setStyle("Fusion")
    palette = QPalette()
    for role, color in (
        (QPalette.ColorRole.Window, "#f8faff"),
        (QPalette.ColorRole.WindowText, "#1e293b"),
        (QPalette.ColorRole.Base, "#ffffff"),
        (QPalette.ColorRole.AlternateBase, "#f0f4fc"),
        (QPalette.ColorRole.Text, "#1e293b"),
        (QPalette.ColorRole.Button, "#eef2ff"),
        (QPalette.ColorRole.ButtonText, "#1e293b"),
        (QPalette.ColorRole.Highlight, "#4f46e5"),
        (QPalette.ColorRole.HighlightedText, "#ffffff"),
        (QPalette.ColorRole.ToolTipBase, "#1e293b"),
        (QPalette.ColorRole.ToolTipText, "#ffffff"),
        (QPalette.ColorRole.PlaceholderText, "#64748b"),
    ):
        palette.setColor(role, QColor(color))
    for role in (
        QPalette.ColorRole.Text,
        QPalette.ColorRole.WindowText,
        QPalette.ColorRole.ButtonText,
    ):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor("#64748b"))
    app.setPalette(palette)
    app.setStyleSheet(STYLE)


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


def button(text, callback, variant="primary"):
    widget = QPushButton(text)
    widget.setProperty("variant", variant)
    widget.setCursor(Qt.CursorShape.PointingHandCursor)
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
        figure = Figure(figsize=(8, 4), layout="constrained", facecolor="#ffffff")
        self.axes = figure.subplots(rows, 1, squeeze=False)[:, 0]
        super().__init__(figure)
        self.placeholder = None
        self.setMinimumHeight(200)

    def show_placeholder(self, text):
        self.activate_axes()
        for axis in self.axes:
            axis.clear()
            axis.set_axis_off()
        self.placeholder = self.figure.text(
            0.5, 0.5, text, ha="center", va="center", color="#64748b", fontsize=11
        )
        self.draw_idle()

    def activate_axes(self):
        if self.placeholder is not None:
            self.placeholder.remove()
            self.placeholder = None
        for axis in self.axes:
            axis.set_axis_on()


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
        configure_application_theme(QApplication.instance())
        self.setWindowTitle("EMG-ActivityNet v1 • Activity recognition")
        self.resize(1360, 960)
        self.setMinimumSize(1080, 820)
        self.setStyleSheet(STYLE)
        self.data_dir = ROOT / "data"
        self.output_dir = ROOT / "artifacts_v1"
        self.metrics = None
        self.catalog = None
        self.usable_entries = []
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
            ("Recordings", self._dataset_page),
            ("Training", self._training_page),
            ("Results", self._results_page),
            ("Predict activity", self._replay_page),
            ("About", self._about_page),
        ):
            page = factory()
            page.layout().setContentsMargins(20, 18, 20, 18)
            page.layout().setSpacing(12)
            if title == "Predict activity":
                # Keep charts legible; scroll rather than clip them on small screens.
                page.setMinimumHeight(1020)
                scroll = QScrollArea()
                scroll.setWidgetResizable(True)
                scroll.setWidget(page)
                page = scroll
            self.tabs.addTab(page, title)
        self.setCentralWidget(self.tabs)
        self.statusBar().showMessage("Ready")
        self._refresh_dashboard()
        if auto_load and self.data_dir.exists():
            QTimer.singleShot(0, self._load_dataset)

    def _dashboard_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        banner = QGroupBox()
        banner.setObjectName("heroPanel")
        banner_layout = QVBoxLayout(banner)
        title_row = QHBoxLayout()
        title = label("EMG-ActivityNet")
        title.setObjectName("hero")
        title_row.addWidget(title, 1)
        tag = label("FOUR CHANNELS · CPU READY")
        tag.setObjectName("tag")
        title_row.addWidget(tag)
        banner_layout.addLayout(title_row)
        banner_layout.addWidget(
            label(
                "From muscle signals to movement. Explore your recordings, compare models, and predict a new activity."
            )
        )
        layout.addWidget(banner)
        row = QHBoxLayout()
        self.dataset_metric = label("No recordings loaded", True)
        self.model_metric = label("No trained model", True)
        self.score_metric = label("—", True)
        for heading, widget, accent in (
            ("Usable recordings", self.dataset_metric, "indigo"),
            ("Selected model", self.model_metric, "teal"),
            ("Held-out macro-F1", self.score_metric, "amber"),
        ):
            box = QGroupBox(heading)
            box.setProperty("accent", accent)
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
            ("Explore usable recordings", 1),
            ("Train models", 2),
            ("Predict a new activity", 4),
        ):
            actions.addWidget(
                button(
                    text,
                    lambda _=False, i=index: self.tabs.setCurrentIndex(i),
                    "teal" if index == 4 else "primary",
                )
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
        heading = label("Your usable recordings")
        heading.setObjectName("pageTitle")
        layout.addWidget(heading)
        layout.addWidget(
            label(
                "Only validated, filtered recordings appear here. Select a row to preview all four muscle channels."
            )
        )
        row = QHBoxLayout()
        row.addWidget(button("Choose dataset", self._choose_data_dir))
        self.validate_button = button("Validate", self._load_dataset)
        row.addWidget(self.validate_button)
        self.data_path_label = label(str(self.data_dir))
        row.addWidget(self.data_path_label, 1)
        row.addWidget(
            button(
                "Export full validation report", self._export_validation, "secondary"
            )
        )
        layout.addLayout(row)
        self.dataset_status = label(
            "Choose a dataset folder to find usable recordings."
        )
        layout.addWidget(self.dataset_status)
        self.dataset_table = table(
            ["Activity", "Trial", "Duration (s)", "Rate (Hz)", "Recording"]
        )
        self.dataset_table.cellClicked.connect(self._plot_recording)
        self.signal_canvas = PlotCanvas(4)
        self.signal_canvas.show_placeholder(
            "Choose a dataset folder to preview usable EMG recordings."
        )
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
            "Submission: held-out trials, inner-only tuning, three DL seeds, and early stopping. The development CPU run took about 32 minutes."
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
        heading = label("Predict a new activity")
        heading.setObjectName("pageTitle")
        layout.addWidget(heading)
        inputs = QGroupBox("1 · Add your input")
        input_layout = QVBoxLayout(inputs)
        paths = QHBoxLayout()
        for heading, name, callback in (
            (
                "Trained model · trusted local files only",
                "model",
                self._choose_replay_model,
            ),
            ("New recording · filtered EMG in mV", "csv", self._choose_replay_csv),
        ):
            column = QVBoxLayout()
            column.addWidget(label(heading))
            row = QHBoxLayout()
            field = QLineEdit(str(self.model_path) if name == "model" else "")
            field.setMinimumWidth(240)
            if name == "model":
                field.setReadOnly(True)
                self.input_model = field
            else:
                field.setPlaceholderText("Browse for a CSV or paste its path")
                self.input_csv = field
                field.textChanged.connect(self._input_csv_changed)
            row.addWidget(field, 1)
            browse = button("Browse…", callback, "secondary")
            if name == "model":
                self.choose_model_button = browse
            else:
                self.choose_csv_button = browse
            row.addWidget(browse)
            column.addLayout(row)
            paths.addLayout(column, 1)
        input_layout.addLayout(paths)
        options = QHBoxLayout()
        options.addWidget(label("Sample rate (if no timestamps)"))
        self.input_rate = QSpinBox()
        self.input_rate.setRange(1, 20000)
        self.input_rate.setValue(1000)
        self.input_rate.setSuffix(" Hz")
        self.input_rate.valueChanged.connect(self._invalidate_prediction)
        options.addWidget(self.input_rate)
        options.addStretch()
        self.predict_button = button(
            "Predict activity", self._prepare_replay_if_ready, "teal"
        )
        options.addWidget(self.predict_button)
        input_layout.addLayout(options)
        hint = label(
            "Required columns: muscle1_filtered_mV through muscle4_filtered_mV. Activity labels are not needed. datetime_local is optional; otherwise set the recording’s sample rate above."
        )
        hint.setObjectName("muted")
        input_layout.addWidget(hint)
        layout.addWidget(inputs)
        self.prediction_card = QGroupBox("2 · Recording prediction")
        self.prediction_card.setObjectName("predictionCard")
        card_layout = QHBoxLayout(self.prediction_card)
        self.prediction_label = label("Waiting for your recording")
        self.prediction_label.setObjectName("prediction")
        card_layout.addWidget(self.prediction_label, 1)
        self.prediction_details = label(
            "Choose a CSV, then select Predict activity.\nThe complete recording result appears here."
        )
        card_layout.addWidget(self.prediction_details, 1)
        layout.addWidget(self.prediction_card)
        controls = QHBoxLayout()
        controls.addWidget(label("Optional · watch window-by-window predictions"), 1)
        self.play_button = button("Play replay", self._toggle_replay)
        self.play_button.setEnabled(False)
        controls.addWidget(self.play_button)
        controls.addWidget(button("Reset", self._reset_replay, "secondary"))
        self.speed = QComboBox()
        self.speed.addItems(["0.5×", "1×", "2×", "Maximum"])
        self.speed.setCurrentText("1×")
        self.speed.currentTextChanged.connect(self._set_replay_speed)
        controls.addWidget(label("Speed"))
        controls.addWidget(self.speed)
        self.export_prediction_button = button(
            "Export predictions", self._export_replay, "secondary"
        )
        self.export_prediction_button.setEnabled(False)
        controls.addWidget(self.export_prediction_button)
        layout.addLayout(controls)
        self.replay_source = label(
            "Load a recording to inspect its signals and class probabilities."
        )
        self.replay_source.setObjectName("muted")
        self.replay_label = label("Replay not started")
        info = QHBoxLayout()
        info.addWidget(self.replay_source, 1)
        info.addWidget(self.replay_label, 1)
        layout.addLayout(info)
        self.confidence_gauge = QProgressBar()
        self.confidence_gauge.setRange(0, 100)
        self.confidence_gauge.setFormat("Confidence %p%")
        layout.addWidget(self.confidence_gauge)
        plots = QSplitter(Qt.Orientation.Horizontal)
        self.replay_canvas = PlotCanvas(4)
        self.replay_canvas.setMinimumHeight(320)
        self.probability_canvas = PlotCanvas()
        plots.addWidget(self.replay_canvas)
        plots.addWidget(self.probability_canvas)
        plots.setSizes([850, 350])
        self.timeline_canvas = PlotCanvas()
        self.timeline_canvas.setMinimumHeight(140)
        self.timeline_canvas.setMaximumHeight(180)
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
        self.replay_canvas.show_placeholder(
            "Load a recording to preview its four EMG channels."
        )
        self.probability_canvas.show_placeholder(
            "Activity probabilities appear after prediction."
        )
        self.timeline_canvas.show_placeholder(
            "Play replay to view the activity timeline."
        )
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
        self._set_prediction_inputs_enabled(False)
        self.statusBar().showMessage(f"{name.capitalize()} in progress…")
        thread.start()
        return True

    def _job_finished(self, name):
        self.jobs.pop(name, None)
        self.train_button.setEnabled(True)
        self.validate_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self._set_prediction_inputs_enabled(True)
        if self.close_when_idle:
            self.close()

    def _operation_failed(self, message):
        self.train_log.append(message)
        self.statusBar().showMessage("Operation failed")
        self.training_status.setText(message)
        if "replay" in self.jobs:
            self.prediction_label.setText("Could not read this input")
            self.prediction_details.setText(message)
        if not self.close_when_idle:
            QMessageBox.critical(self, "Operation failed", message)

    def _operation_cancelled(self):
        self.training_status.setText(
            "Cancelled. Restart with matching settings to resume completed folds."
        )
        self.train_log.append(self.training_status.text())
        self.statusBar().showMessage("Cancelled")

    def _progress(self, event):
        if "replay" in self.jobs:
            self.prediction_details.setText(event["message"])
            self.statusBar().showMessage(event["message"])
            return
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
            f"{len(catalog['recordings'])} usable recordings · {len(classes)} activities. Raw/long companions are hidden."
            + (
                f" {len(invalid)} invalid files were excluded; see the full validation report."
                if invalid
                else ""
            )
        )
        self.usable_entries = [e for e in catalog["files"] if e["status"] == "usable"]
        rows = [
            [
                e.get("activity", "—").replace("_", " ").title(),
                e.get("trial", "—"),
                f"{e['duration_s']:.1f}" if "duration_s" in e else "—",
                f"{e['sample_rate_hz']:.1f}" if "sample_rate_hz" in e else "—",
                e["file"],
            ]
            for e in self.usable_entries
        ]
        fill_table(self.dataset_table, rows)
        self.statusBar().showMessage("Dataset validation complete")
        if rows:
            self.dataset_table.selectRow(0)
            self._plot_recording(0)
        else:
            self.validation_details.setText(
                "No usable recordings found. Export validation to review missing columns, metadata, or invalid signals."
            )
            for axis in self.signal_canvas.axes:
                axis.clear()
            self.signal_canvas.draw_idle()

    def _plot_recording(self, row, _column=0):
        if not self.catalog or not 0 <= row < len(self.usable_entries):
            return
        entry = self.usable_entries[row]
        path = Path(entry["path"])
        recordings = {r.path.resolve(): r for r in self.catalog["recordings"]}
        recording = recordings[path.resolve()]
        values = recording.samples
        times = recording.times_s
        diagnostics = f"Removed rows: edges {recording.edge_rows_removed}, interior {recording.interior_rows_removed}. Packet timestamp reversals: {recording.timing_reversals}; duplicates: {recording.timing_duplicates}."
        self.validation_details.setText(f"{path.name} · {diagnostics}")
        step = max(1, len(values) // 4000)
        self.signal_canvas.activate_axes()
        for channel, axis in enumerate(self.signal_canvas.axes):
            axis.clear()
            axis.plot(
                times[::step],
                values[::step, channel],
                linewidth=0.7,
                color=CHANNEL_COLORS[channel],
                label="Selected signal",
            )
            axis.set_ylabel(f"M{channel + 1}")
            axis.grid(alpha=0.2)
            axis.tick_params(labelbottom=channel == 3)
        if self.raw_overlay.isChecked():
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
        self.input_model.setText(str(self.model_path))
        self._invalidate_prediction()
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
        canvas.placeholder = None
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
                    MODEL_TITLES.get(name, name.replace("_", " ").title()),
                    f"{overall['accuracy']:.3f}",
                    f"{overall['macro_f1']:.3f}",
                    f"{model.get('mean_fold_macro_f1', overall['macro_f1']):.3f} ± {model.get('std_fold_macro_f1', 0):.3f}",
                    f"{recording:.3f}" if recording is not None else "—",
                ]
            )
        fill_table(self.results_table, rows)
        selected = report["selected_model"]
        score = report["models"][selected]["overall"]["macro_f1"]
        self.model_metric.setText(
            MODEL_TITLES.get(selected, selected.replace("_", " ").title())
        )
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
            f"Selected: {MODEL_TITLES.get(selected, selected)} · macro-F1 {score:.3f} · {gate}"
        )
        self.result_model.blockSignals(True)
        self.result_model.clear()
        for name in report["models"]:
            self.result_model.addItem(
                MODEL_TITLES.get(name, name.replace("_", " ").title()), name
            )
        self.result_model.setCurrentIndex(self.result_model.findData(selected))
        self.result_model.blockSignals(False)
        self._set_figure(self.dashboard_chart, comparison_figure(report))
        self._model_result_changed(selected)

    def _model_result_changed(self, name):
        if self.metrics and name not in self.metrics["models"]:
            name = self.result_model.currentData()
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
            self.input_model.setText(path)
            self._invalidate_prediction()

    def _choose_replay_csv(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Choose a new filtered EMG recording",
            str(self.data_dir),
            "CSV (*.csv)",
        )
        if path:
            self.input_csv.setText(path)

    def _set_prediction_inputs_enabled(self, enabled):
        for widget in (
            self.input_csv,
            self.input_rate,
            self.choose_model_button,
            self.choose_csv_button,
            self.predict_button,
        ):
            widget.setEnabled(enabled)

    def _input_csv_changed(self, text):
        text = text.strip().strip('"')
        self.csv_path = Path(text) if text else None
        self._invalidate_prediction()

    def _prediction_state(self, state):
        self.prediction_card.setProperty("state", state)
        self.prediction_card.style().unpolish(self.prediction_card)
        self.prediction_card.style().polish(self.prediction_card)
        self.prediction_card.update()

    def _invalidate_prediction(self, *_):
        self.replay_frame = self.replay_summary = self.replay_recording = None
        self.replay_classes = []
        self._reset_replay()
        self.play_button.setEnabled(False)
        self.export_prediction_button.setEnabled(False)
        self.prediction_label.setText(
            "Ready to predict" if self.csv_path else "Waiting for your recording"
        )
        self.prediction_details.setText(
            "Select Predict activity to analyze this input.\nInput changes clear the previous result."
        )
        self._prediction_state("idle")
        self.replay_label.setText("Replay not started")
        self.replay_source.setText("No prediction for the current input yet.")
        self.replay_canvas.show_placeholder(
            "Load a recording to preview its four EMG channels."
        )

    def _prepare_replay_if_ready(self):
        if self.jobs:
            self.statusBar().showMessage(
                "Wait for the current operation before preparing replay."
            )
            return
        if self.csv_path is None:
            self.prediction_details.setText(
                "Browse for a CSV or paste its path before predicting."
            )
            self.input_csv.setFocus()
            return
        if not self.model_path.is_file():
            self.prediction_details.setText(
                "Choose an existing trained .joblib model first."
            )
            return
        if not self.csv_path.is_file():
            self.prediction_details.setText(
                "This CSV path does not exist. Please choose a recording file."
            )
            self.input_csv.setFocus()
            return
        model_path, csv_path = self.model_path, self.csv_path
        sample_rate = self.input_rate.value()
        self._invalidate_prediction()
        self.prediction_label.setText("Analyzing your recording…")
        self.prediction_details.setText(
            "Validating four channels and calculating activity probabilities."
        )

        def prepare(progress, token):
            artifact = load_artifact(model_path)
            return predict_recording(
                csv_path, artifact, progress, token, sample_rate_hz=sample_rate
            ), artifact["class_names"]

        self._start_job("replay", prepare, self._replay_ready)

    def _replay_ready(self, value):
        result, classes = value
        self.replay_frame = result.frame
        self.replay_summary = result.summary
        self.replay_recording = result.recording
        self.replay_classes = classes
        self._reset_replay()
        self.play_button.setEnabled(True)
        self.export_prediction_button.setEnabled(True)
        summary = result.summary
        accepted = summary["trial_accepted"]
        activity = summary["trial_prediction"].replace("_", " ").title()
        self.prediction_label.setText(activity if accepted else "Low confidence")
        self.prediction_details.setText(
            f"{'Predicted activity' if accepted else 'Most likely (not accepted)'}: {activity} · confidence {summary['trial_confidence']:.1%}\n"
            f"{len(result.frame)} windows · {result.recording.sample_rate_hz:.0f} Hz · {'Above' if accepted else 'Below'} the model’s {summary['confidence_threshold']:.1%} confidence threshold"
        )
        self._prediction_state("accepted" if accepted else "uncertain")
        self._draw_replay_signal(float(result.recording.times_s[-1]))
        self._draw_probabilities(
            [result.frame[f"probability_{c}"].mean() for c in classes],
            "Recording probabilities",
        )
        self.replay_source.setText(
            f"Model: {self.model_path.name} · CSV: {self.csv_path.name}"
        )
        self.replay_label.setText(
            f"Ready · {len(result.frame)} windows · select Play replay to explore"
        )
        self.statusBar().showMessage(
            "Prediction complete. Replay and export are optional."
        )

    def _toggle_replay(self):
        if self.replay_frame is None:
            return
        if self.replay_timer.isActive():
            self.replay_timer.stop()
            self.play_button.setText("Play replay")
        else:
            if self.replay_index >= len(self.replay_frame):
                self._reset_replay()
            self._set_replay_speed(self.speed.currentText())
            self.replay_timer.start()
            self.play_button.setText("Pause replay")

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
        self.replay_canvas.activate_axes()
        for channel, axis in enumerate(self.replay_canvas.axes):
            axis.clear()
            axis.plot(
                times[::step],
                values[::step, channel],
                color=CHANNEL_COLORS[channel],
                linewidth=0.7,
            )
            axis.set_xlim(max(0, seconds - 10), max(10, seconds))
            axis.set_ylabel(f"M{channel + 1}")
            axis.grid(alpha=0.2)
            axis.tick_params(labelbottom=channel == 3)
        self.replay_canvas.axes[-1].set_xlabel("Acquisition time (s)")
        self.replay_canvas.draw_idle()

    def _draw_probabilities(self, probabilities, title="Window probabilities"):
        self.probability_canvas.activate_axes()
        axis = self.probability_canvas.axes[0]
        axis.clear()
        best = int(np.argmax(probabilities))
        axis.barh(
            [c.replace("_", " ").title() for c in self.replay_classes],
            probabilities,
            color=[
                "#0f766e" if i == best else "#a5b4fc" for i in range(len(probabilities))
            ],
        )
        axis.set_xlim(0, 1)
        axis.set_title(title, color="#334155")
        axis.grid(axis="x", alpha=0.15)
        self.probability_canvas.draw_idle()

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
        self.confidence_gauge.setFormat("Window confidence %p%")
        self.replay_label.setText(
            f"{item.predicted_activity.replace('_', ' ')} · confidence {item.confidence:.1%}"
        )
        self._draw_replay_signal(float(item.window_end_s))
        probabilities = [item[f"probability_{c}"] for c in self.replay_classes]
        self._draw_probabilities(probabilities)
        self.replay_index += 1
        history = self.replay_frame.iloc[: self.replay_index]
        mapping = {c: i for i, c in enumerate(self.replay_classes)}
        mapping["low_confidence/unknown"] = len(self.replay_classes)
        axis = self.timeline_canvas.axes[0]
        self.timeline_canvas.activate_axes()
        axis.clear()
        axis.step(
            history.window_end_s,
            [mapping[c] for c in history.predicted_activity],
            where="post",
            color="#6366f1",
            label="Rolling",
        )
        axis.step(
            history.window_end_s,
            [mapping[c] for c in history.smoothed_activity],
            where="post",
            alpha=0.6,
            color="#0f766e",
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
        self.play_button.setText("Play replay")
        self.replay_table.setRowCount(0)
        self.confidence_gauge.setFormat(
            "Recording confidence %p%" if self.replay_summary else "Confidence %p%"
        )
        self.confidence_gauge.setValue(
            round(self.replay_summary["trial_confidence"] * 100)
            if self.replay_summary
            else 0
        )
        self._draw_replay_signal(0)
        if self.replay_frame is not None:
            self.replay_label.setText(
                f"Ready · {len(self.replay_frame)} rolling windows"
            )
        self.probability_canvas.show_placeholder(
            "Activity probabilities appear after prediction."
        )
        if self.replay_frame is not None:
            self._draw_probabilities(
                [
                    self.replay_frame[f"probability_{c}"].mean()
                    for c in self.replay_classes
                ],
                "Recording probabilities",
            )
        self.timeline_canvas.show_placeholder(
            "Play replay to view the activity timeline."
        )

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
