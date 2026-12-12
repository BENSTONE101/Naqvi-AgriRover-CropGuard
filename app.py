"""CropGuard AI v2 Pro — Live Crop Disease Detector & Precision Pesticide Spray System.

Modes:
  1. Live Camera (Laptop / USB webcam / Wi-Fi Phone IP Webcam / RTSP + Phone Focus Box)
  2. Video Analyzer (Upload leaf video, live playback/scrub, Color-Coded Spray Timeline Bar,
     Multi-Zone 3x2 Boom Scanner, Export Annotated MP4 & CSV/HTML Reports)
  3. Image & Batch Inspector (Single photo + Full Folder Batch Inspection with report export)
  4. FYP Metrics & Tank Manager (In-app Ablation/Confusion Matrix viewer + Editable Spray Tanks 1-4)
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QDragEnterEvent, QDropEvent, QIcon, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QProgressDialog,
    QPushButton,
    QScrollArea,
    QSlider,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from engine import (
    CropGuardEngine,
    PredictionResult,
    SerialSprayer,
    draw_hud,
    export_annotated_video,
    export_session_csv,
    export_session_excel,
    export_session_html,
    inspect_image_folder,
    resolve_assets_dir,
)
from spray_config import SprayChannel

try:
    import winsound
except ImportError:
    winsound = None


DARK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #0b1120;
    color: #e2e8f0;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 13px;
}
QFrame#Card {
    background-color: #131c31;
    border: 1px solid #1e293b;
    border-radius: 10px;
}
QFrame#HeaderBar {
    background-color: #0f172a;
    border-bottom: 1px solid #1e293b;
}
QLabel#Viewport {
    background-color: #050914;
    border: 1px solid #1e293b;
    border-radius: 10px;
    color: #64748b;
    font-size: 15px;
}
QPushButton {
    background-color: #1e293b;
    color: #f1f5f9;
    border: 1px solid #334155;
    border-radius: 7px;
    padding: 7px 13px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #283548;
    border-color: #475569;
}
QPushButton:pressed {
    background-color: #0f172a;
}
QPushButton:disabled {
    color: #475569;
    background-color: #111827;
    border-color: #1e293b;
}
QPushButton#PrimaryBtn {
    background-color: #0284c7;
    border-color: #0ea5e9;
    color: #ffffff;
}
QPushButton#PrimaryBtn:hover {
    background-color: #0369a1;
}
QPushButton#SuccessBtn {
    background-color: #059669;
    border-color: #10b981;
    color: #ffffff;
}
QPushButton#SuccessBtn:hover {
    background-color: #047857;
}
QPushButton#DangerBtn {
    background-color: #dc2626;
    border-color: #ef4444;
    color: #ffffff;
}
QPushButton#ModeBtn {
    background-color: #131c31;
    border: 1px solid #26344d;
    padding: 8px 15px;
    border-radius: 8px;
    color: #94a3b8;
}
QPushButton#ModeBtn[active="true"] {
    background-color: #0284c7;
    border-color: #38bdf8;
    color: #ffffff;
}
QComboBox, QLineEdit {
    background-color: #1e293b;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 5px 10px;
    color: #f1f5f9;
}
QComboBox QAbstractItemView {
    background-color: #1e293b;
    selection-background-color: #0284c7;
    color: #f1f5f9;
}
QProgressBar {
    background-color: #0f172a;
    border: 1px solid #1e293b;
    border-radius: 5px;
    text-align: center;
    color: #f8fafc;
    font-weight: 600;
    height: 16px;
}
QProgressBar::chunk {
    background-color: #38bdf8;
    border-radius: 4px;
}
QSlider::groove:horizontal {
    height: 6px;
    background: #1e293b;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #38bdf8;
    width: 14px;
    margin: -4px 0;
    border-radius: 7px;
}
QTableWidget {
    background-color: #0f172a;
    border: 1px solid #1e293b;
    border-radius: 8px;
    gridline-color: #1e293b;
    font-size: 12px;
}
QHeaderView::section {
    background-color: #131c31;
    color: #94a3b8;
    border: none;
    border-bottom: 1px solid #1e293b;
    padding: 6px;
    font-weight: 600;
}
QCheckBox {
    spacing: 7px;
    color: #cbd5e1;
}
QScrollBar:vertical {
    background: #0b1120;
    width: 10px;
    margin: 2px;
    border-radius: 5px;
}
QScrollBar::handle:vertical {
    background: #334155;
    min-height: 28px;
    border-radius: 5px;
}
QScrollBar::handle:vertical:hover {
    background: #475569;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
QScrollBar:horizontal {
    background: #0b1120;
    height: 10px;
    margin: 2px;
    border-radius: 5px;
}
QScrollBar::handle:horizontal {
    background: #334155;
    min-width: 28px;
    border-radius: 5px;
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
    width: 0px;
}
"""


class SprayTimelineBar(QWidget):
    """Compact color-coded strip beneath the video seek slider showing spray channels across time."""

    def __init__(self, channels: dict[int, SprayChannel]):
        super().__init__()
        self.channels = channels
        self.total_frames = 1
        self.frame_map: dict[int, int] = {}
        self.setFixedHeight(10)

    def set_data(self, total_frames: int, frame_map: dict[int, int]) -> None:
        self.total_frames = max(1, total_frames)
        self.frame_map = frame_map
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor("#0f172a"))
        if not self.frame_map or w <= 0:
            return
        step = max(1, self.total_frames // max(1, w))
        for f_idx, sid in self.frame_map.items():
            x = int(f_idx * w / self.total_frames)
            bw = max(2, int(step * w / self.total_frames) + 1)
            ch = self.channels.get(sid, self.channels[0])
            p.fillRect(x, 0, bw, h, QColor(ch.color_hex))


class VideoExportWorker(QThread):
    progress = Signal(int, int)
    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, input_path: Path, output_path: Path, conf_threshold: float, leaf_gate: bool, show_heatmap: bool, multizone: bool):
        super().__init__()
        self.input_path = input_path
        self.output_path = output_path
        self.conf_threshold = conf_threshold
        self.leaf_gate = leaf_gate
        self.show_heatmap = show_heatmap
        self.multizone = multizone

    def run(self) -> None:
        try:
            worker_engine = CropGuardEngine()
            stats = export_annotated_video(
                worker_engine,
                self.input_path,
                self.output_path,
                conf_threshold=self.conf_threshold,
                leaf_gate=self.leaf_gate,
                show_heatmap=self.show_heatmap,
                multizone=self.multizone,
                progress_cb=lambda cur, tot: self.progress.emit(cur, tot),
            )
            self.finished_ok.emit(stats)
        except Exception as exc:
            self.failed.emit(str(exc))


class BatchFolderWorker(QThread):
    progress = Signal(int, int)
    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, folder_path: Path, conf_threshold: float):
        super().__init__()
        self.folder_path = folder_path
        self.conf_threshold = conf_threshold

    def run(self) -> None:
        try:
            worker_engine = CropGuardEngine()
            stats = inspect_image_folder(
                worker_engine,
                self.folder_path,
                conf_threshold=self.conf_threshold,
                progress_cb=lambda cur, tot: self.progress.emit(cur, tot),
            )
            self.finished_ok.emit(stats)
        except Exception as exc:
            self.failed.emit(str(exc))


class NozzleCard(QFrame):
    test_requested = Signal(int)

    def __init__(self, ch: SprayChannel):
        super().__init__()
        self.spray_id = ch.spray_id
        self.ch = ch
        self.setObjectName("Card")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 7, 10, 7)
        layout.setSpacing(10)

        self.led = QLabel()
        self.led.setFixedSize(14, 14)
        layout.addWidget(self.led)

        text_col = QVBoxLayout()
        text_col.setSpacing(1)
        self.title_lbl = QLabel()
        self.title_lbl.setWordWrap(True)
        self.title_lbl.setStyleSheet("font-weight: 700; font-size: 12px; color: #f8fafc;")
        self.chem_lbl = QLabel()
        self.chem_lbl.setWordWrap(True)
        self.chem_lbl.setStyleSheet("font-size: 11px; color: #94a3b8;")
        text_col.addWidget(self.title_lbl)
        text_col.addWidget(self.chem_lbl)
        layout.addLayout(text_col, 1)

        self.state_lbl = QLabel("STANDBY")
        self.state_lbl.setStyleSheet("font-size: 11px; font-weight: 700; color: #64748b;")
        layout.addWidget(self.state_lbl)

        self.test_btn = QPushButton("Test")
        self.test_btn.setFixedWidth(46)
        self.test_btn.setStyleSheet("padding: 3px 6px; font-size: 11px;")
        self.test_btn.clicked.connect(lambda: self.test_requested.emit(self.spray_id))
        layout.addWidget(self.test_btn)

        self.update_channel(ch)
        self.set_active(False)

    def update_channel(self, ch: SprayChannel) -> None:
        self.ch = ch
        self.title_lbl.setText(f"{ch.code} — {ch.title}")
        self.chem_lbl.setText(f"{ch.chemical} ({ch.base_dosage})")

    def set_active(self, active: bool) -> None:
        if active:
            self.setStyleSheet(
                f"QFrame#Card {{ background-color: #17253d; border: 2px solid {self.ch.color_hex}; border-radius: 9px; }}"
            )
            self.led.setStyleSheet(
                f"background-color: {self.ch.color_hex}; border-radius: 7px; border: 1px solid #ffffff;"
            )
            self.state_lbl.setText("SPRAYING")
            self.state_lbl.setStyleSheet(f"font-size: 11px; font-weight: 800; color: {self.ch.color_hex};")
        else:
            self.setStyleSheet(
                "QFrame#Card { background-color: #131c31; border: 1px solid #1e293b; border-radius: 9px; }"
            )
            self.led.setStyleSheet("background-color: #334155; border-radius: 7px;")
            self.state_lbl.setText("STANDBY")
            self.state_lbl.setStyleSheet("font-size: 11px; font-weight: 600; color: #64748b;")


class CropGuardWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("CropGuard AI v2 — Precision Crop Disease Detector & Smart Pesticide Sprayer")
        self.resize(1400, 880)
        self.setMinimumSize(1140, 730)
        self.setAcceptDrops(True)

        ico = resolve_assets_dir() / "cropguard_icon.ico"
        if ico.exists():
            self.setWindowIcon(QIcon(str(ico)))

        self.engine = CropGuardEngine()
        self.sprayer = SerialSprayer()
        self.mode = "video"  # "camera", "video", "image", "metrics"

        self.cap: cv2.VideoCapture | None = None
        self.video_path: Path | None = None
        self.video_fps: float = 25.0
        self.video_total_frames: int = 0
        self.video_frame_idx: int = 0
        self.video_playing: bool = False
        self.slider_dragging: bool = False
        self.cam_running: bool = False
        self.cam_start_time: float = 0.0
        self.cam_frame_idx: int = 0
        self.current_image_bgr: np.ndarray | None = None
        self.last_annotated_bgr: np.ndarray | None = None
        self.manual_test_until: float = 0.0
        self.manual_test_channel: int = 0
        self.logged_events_count: int = 0
        self._last_beep_channel: int = 0
        self._last_beep_time: float = 0.0
        self._export_worker: VideoExportWorker | None = None
        self._batch_worker: BatchFolderWorker | None = None

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._on_tick)

        self._build_ui()
        self._switch_mode("video")

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        main_v = QVBoxLayout(root)
        main_v.setContentsMargins(0, 0, 0, 0)
        main_v.setSpacing(0)

        # ---- Top Header Bar ----
        header = QFrame()
        header.setObjectName("HeaderBar")
        header.setFixedHeight(66)
        h_lay = QHBoxLayout(header)
        h_lay.setContentsMargins(16, 8, 16, 8)

        brand_col = QVBoxLayout()
        brand_col.setSpacing(0)
        title = QLabel("CropGuard AI v2")
        title.setStyleSheet("font-size: 20px; font-weight: 800; color: #38bdf8;")
        subtitle = QLabel("Dual-Backbone Leaf Disease Detector & 4-Channel Precision Sprayer")
        subtitle.setStyleSheet("font-size: 11px; color: #94a3b8;")
        brand_col.addWidget(title)
        brand_col.addWidget(subtitle)
        h_lay.addLayout(brand_col)
        h_lay.addSpacing(20)

        self.btn_mode_camera = QPushButton("Live Camera")
        self.btn_mode_video = QPushButton("Video Analyzer")
        self.btn_mode_image = QPushButton("Image && Batch")
        self.btn_mode_metrics = QPushButton("Metrics && Tanks")
        self.btn_mode_about = QPushButton("About Project")
        for b, m in [
            (self.btn_mode_camera, "camera"),
            (self.btn_mode_video, "video"),
            (self.btn_mode_image, "image"),
            (self.btn_mode_metrics, "metrics"),
            (self.btn_mode_about, "about"),
        ]:
            b.setObjectName("ModeBtn")
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda checked=False, mode=m: self._switch_mode(mode))
            h_lay.addWidget(b)

        h_lay.addStretch(1)

        metrics = self.engine.meta.get("metrics", {})
        pv_acc = metrics.get("plantvillage_val_acc", 0.0)
        wild_spray = metrics.get("wild_field_spray_acc", 0.0)
        prov_short = self.engine.active_provider.replace("ExecutionProvider", "").replace("Dml", "DirectML GPU")
        self.status_pill = QLabel(f"{prov_short}  |  Lab {pv_acc:.1f}%  |  Wild Spray {wild_spray:.1f}%")
        self.status_pill.setStyleSheet(
            "background-color: #131c31; border: 1px solid #1e293b; border-radius: 14px; "
            "padding: 5px 12px; font-size: 11px; color: #38bdf8; font-weight: 600;"
        )
        h_lay.addWidget(self.status_pill)
        main_v.addWidget(header)

        # ---- Main Stacked Pages (Page 0: Live Workspace | Page 1: FYP Metrics & Tank Manager) ----
        self.pages = QStackedWidget()
        main_v.addWidget(self.pages, 1)

        # ================== PAGE 0: LIVE WORKSPACE ==================
        body_wrap = QWidget()
        body_lay = QHBoxLayout(body_wrap)
        body_lay.setContentsMargins(14, 14, 14, 14)
        body_lay.setSpacing(14)

        splitter = QSplitter(Qt.Horizontal)
        body_lay.addWidget(splitter)

        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setFrameShape(QFrame.NoFrame)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        left_panel = QWidget()
        left_v = QVBoxLayout(left_panel)
        left_v.setContentsMargins(0, 0, 6, 4)
        left_v.setSpacing(10)

        self.viewport = QLabel("Drag & drop a leaf video or photo here, or use the buttons below.")
        self.viewport.setObjectName("Viewport")
        self.viewport.setAlignment(Qt.AlignCenter)
        self.viewport.setMinimumSize(600, 390)
        left_v.addWidget(self.viewport, 4)

        # Contextual Action Toolbar Card
        ctrl_card = QFrame()
        ctrl_card.setObjectName("Card")
        ctrl_v = QVBoxLayout(ctrl_card)
        ctrl_v.setContentsMargins(12, 10, 12, 10)
        ctrl_v.setSpacing(8)

        # Camera bar (includes Wi-Fi Phone IP Webcam / RTSP!)
        self.camera_bar = QWidget()
        cam_v = QVBoxLayout(self.camera_bar)
        cam_v.setContentsMargins(0, 0, 0, 0)
        cam_v.setSpacing(6)
        cam_r1 = QHBoxLayout()
        cam_r1.addWidget(QLabel("Source:"))
        self.cam_combo = QComboBox()
        self.cam_combo.addItems(["Camera 0 (Laptop)", "Camera 1 (USB / DroidCam)", "Camera 2", "Wi-Fi Phone URL (IP Webcam / RTSP)"])
        self.cam_combo.currentIndexChanged.connect(lambda idx: self.ip_url_edit.setVisible(idx == 3))
        cam_r1.addWidget(self.cam_combo)
        self.ip_url_edit = QLineEdit("")
        self.ip_url_edit.setPlaceholderText("http://<phone-ip>:8080/video or rtsp://...")
        self.ip_url_edit.setVisible(False)
        cam_r1.addWidget(self.ip_url_edit, 1)
        self.btn_cam_toggle = QPushButton("Start Live Camera")
        self.btn_cam_toggle.setObjectName("SuccessBtn")
        self.btn_cam_toggle.clicked.connect(self._toggle_camera)
        cam_r1.addWidget(self.btn_cam_toggle)
        self.btn_snapshot = QPushButton("Snapshot")
        self.btn_snapshot.clicked.connect(self._save_snapshot)
        cam_r1.addWidget(self.btn_snapshot)
        self.chk_focus_box = QCheckBox("Phone Focus Box")
        self.chk_focus_box.setChecked(True)
        cam_r1.addWidget(self.chk_focus_box)
        cam_r1.addStretch(1)
        cam_v.addLayout(cam_r1)
        ctrl_v.addWidget(self.camera_bar)

        # Video Analyzer bar
        self.video_bar = QWidget()
        vid_v = QVBoxLayout(self.video_bar)
        vid_v.setContentsMargins(0, 0, 0, 0)
        vid_v.setSpacing(6)

        vid_row1 = QHBoxLayout()
        self.btn_upload_video = QPushButton("Upload Leaf Video")
        self.btn_upload_video.setObjectName("PrimaryBtn")
        self.btn_upload_video.clicked.connect(self._open_video)
        vid_row1.addWidget(self.btn_upload_video)

        self.btn_play_pause = QPushButton("Play")
        self.btn_play_pause.setEnabled(False)
        self.btn_play_pause.clicked.connect(self._toggle_video_play)
        vid_row1.addWidget(self.btn_play_pause)

        vid_row1.addWidget(QLabel("Speed:"))
        self.speed_combo = QComboBox()
        self.speed_combo.addItems(["0.5x", "1.0x", "1.5x", "2.0x"])
        self.speed_combo.setCurrentIndex(1)
        self.speed_combo.currentIndexChanged.connect(self._update_video_timer_interval)
        vid_row1.addWidget(self.speed_combo)

        self.btn_export_video = QPushButton("Export Annotated MP4")
        self.btn_export_video.setObjectName("SuccessBtn")
        self.btn_export_video.setEnabled(False)
        self.btn_export_video.clicked.connect(self._export_video)
        vid_row1.addWidget(self.btn_export_video)

        self.btn_export_excel = QPushButton("Export Excel (.xlsx)")
        self.btn_export_excel.setObjectName("PrimaryBtn")
        self.btn_export_excel.clicked.connect(self._export_excel)
        vid_row1.addWidget(self.btn_export_excel)

        self.btn_export_report = QPushButton("CSV + HTML")
        self.btn_export_report.clicked.connect(self._export_report)
        vid_row1.addWidget(self.btn_export_report)
        vid_row1.addStretch(1)
        vid_v.addLayout(vid_row1)

        vid_row2 = QHBoxLayout()
        self.lbl_time = QLabel("00:00 / 00:00")
        self.lbl_time.setStyleSheet("color: #94a3b8; font-weight: 600; min-width: 90px;")
        slider_col = QVBoxLayout()
        slider_col.setSpacing(3)
        self.video_slider = QSlider(Qt.Horizontal)
        self.video_slider.setEnabled(False)
        self.video_slider.sliderPressed.connect(lambda: setattr(self, "slider_dragging", True))
        self.video_slider.sliderReleased.connect(self._on_video_seek)
        self.timeline_bar = SprayTimelineBar(self.engine.spray_channels)
        slider_col.addWidget(self.video_slider)
        slider_col.addWidget(self.timeline_bar)
        vid_row2.addWidget(self.lbl_time)
        vid_row2.addLayout(slider_col, 1)
        vid_v.addLayout(vid_row2)
        ctrl_v.addWidget(self.video_bar)

        # Image & Batch Inspector bar
        self.image_bar = QWidget()
        img_h = QHBoxLayout(self.image_bar)
        img_h.setContentsMargins(0, 0, 0, 0)
        self.btn_upload_image = QPushButton("Upload Leaf Image")
        self.btn_upload_image.setObjectName("PrimaryBtn")
        self.btn_upload_image.clicked.connect(self._open_image)
        img_h.addWidget(self.btn_upload_image)
        self.btn_batch_folder = QPushButton("Batch Inspect Folder")
        self.btn_batch_folder.setObjectName("SuccessBtn")
        self.btn_batch_folder.clicked.connect(self._batch_inspect_folder)
        img_h.addWidget(self.btn_batch_folder)
        self.btn_save_img = QPushButton("Save Annotated Image")
        self.btn_save_img.clicked.connect(self._save_snapshot)
        img_h.addWidget(self.btn_save_img)
        btn_img_xlsx = QPushButton("Export Excel (.xlsx)")
        btn_img_xlsx.setObjectName("PrimaryBtn")
        btn_img_xlsx.clicked.connect(self._export_excel)
        img_h.addWidget(btn_img_xlsx)
        btn_img_rep = QPushButton("CSV + HTML")
        btn_img_rep.clicked.connect(self._export_report)
        img_h.addWidget(btn_img_rep)
        img_h.addStretch(1)
        ctrl_v.addWidget(self.image_bar)

        left_v.addWidget(ctrl_card)

        # Live Spray Event Timeline Table (scrollable vertically & horizontally!)
        log_hdr = QHBoxLayout()
        lbl_log = QLabel("Precision Spray Event Timeline (Scrollable)")
        lbl_log.setStyleSheet("font-weight: 700; color: #cbd5e1;")
        log_hdr.addWidget(lbl_log)
        log_hdr.addStretch(1)
        btn_tl_xlsx = QPushButton("Export Excel (.xlsx)")
        btn_tl_xlsx.setObjectName("PrimaryBtn")
        btn_tl_xlsx.setStyleSheet("padding: 4px 10px; font-size: 11px;")
        btn_tl_xlsx.clicked.connect(self._export_excel)
        log_hdr.addWidget(btn_tl_xlsx)
        btn_clear_log = QPushButton("Reset Session")
        btn_clear_log.setStyleSheet("padding: 4px 10px; font-size: 11px;")
        btn_clear_log.clicked.connect(self._reset_stats)
        log_hdr.addWidget(btn_clear_log)
        left_v.addLayout(log_hdr)

        self.event_table = QTableWidget(0, 6)
        self.event_table.setHorizontalHeaderLabels(["Time / File", "Diagnosis", "Conf.", "Severity", "Spray Channel", "Chemical / Rate"])
        hdr_tbl = self.event_table.horizontalHeader()
        hdr_tbl.setSectionResizeMode(QHeaderView.Interactive)
        hdr_tbl.setStretchLastSection(True)
        self.event_table.setColumnWidth(0, 92)
        self.event_table.setColumnWidth(1, 210)
        self.event_table.setColumnWidth(2, 62)
        self.event_table.setColumnWidth(3, 125)
        self.event_table.setColumnWidth(4, 108)
        self.event_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.event_table.setVerticalScrollMode(QTableWidget.ScrollPerPixel)
        self.event_table.setHorizontalScrollMode(QTableWidget.ScrollPerPixel)
        self.event_table.setMinimumHeight(230)
        left_v.addWidget(self.event_table, 2)

        left_scroll.setWidget(left_panel)
        splitter.addWidget(left_scroll)

        # === RIGHT SIDEBAR ===
        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setFrameShape(QFrame.NoFrame)
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        right_scroll.setMinimumWidth(425)

        right_container = QWidget()
        right_v = QVBoxLayout(right_container)
        right_v.setContentsMargins(2, 0, 6, 0)
        right_v.setSpacing(9)

        # 1. Active Diagnosis Card
        diag_card = QFrame()
        diag_card.setObjectName("Card")
        dc_v = QVBoxLayout(diag_card)
        dc_v.setContentsMargins(13, 11, 13, 11)
        dc_v.setSpacing(7)

        self.spray_banner = QLabel("NO SPRAY — STANDBY")
        self.spray_banner.setAlignment(Qt.AlignCenter)
        self.spray_banner.setFixedHeight(46)
        self.spray_banner.setStyleSheet(
            "background-color: #10b981; color: #ffffff; font-size: 16px; font-weight: 900; border-radius: 8px;"
        )
        dc_v.addWidget(self.spray_banner)

        self.lbl_disease = QLabel("Waiting for leaf input...")
        self.lbl_disease.setWordWrap(True)
        self.lbl_disease.setStyleSheet("font-size: 16px; font-weight: 800; color: #f8fafc;")
        dc_v.addWidget(self.lbl_disease)

        self.lbl_meta = QLabel("Pathogen: —  |  Confidence: —  |  Latency: —")
        self.lbl_meta.setStyleSheet("font-size: 12px; color: #94a3b8;")
        dc_v.addWidget(self.lbl_meta)

        sev_row = QHBoxLayout()
        self.lbl_severity = QLabel("Severity: —")
        self.lbl_severity.setStyleSheet("font-size: 12px; font-weight: 700; color: #cbd5e1;")
        self.sev_bar = QProgressBar()
        self.sev_bar.setRange(0, 100)
        self.sev_bar.setValue(0)
        sev_row.addWidget(self.lbl_severity)
        sev_row.addWidget(self.sev_bar, 1)
        dc_v.addLayout(sev_row)

        self.lbl_prescription = QLabel("Prescription: Standby")
        self.lbl_prescription.setWordWrap(True)
        self.lbl_prescription.setStyleSheet(
            "background-color: #0f172a; border: 1px solid #1e293b; border-radius: 7px; "
            "padding: 8px 10px; font-size: 12px; color: #cbd5e1;"
        )
        dc_v.addWidget(self.lbl_prescription)

        lbl_t3 = QLabel("Top-3 Model Predictions")
        lbl_t3.setStyleSheet("font-size: 11px; font-weight: 700; color: #94a3b8;")
        dc_v.addWidget(lbl_t3)
        self.top3_rows: list[tuple[QLabel, QProgressBar]] = []
        for _ in range(3):
            r_v = QVBoxLayout()
            r_v.setSpacing(2)
            l_name = QLabel("—")
            l_name.setStyleSheet("font-size: 11px; color: #cbd5e1;")
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(0)
            bar.setFixedHeight(13)
            r_v.addWidget(l_name)
            r_v.addWidget(bar)
            dc_v.addLayout(r_v)
            self.top3_rows.append((l_name, bar))

        right_v.addWidget(diag_card)

        # 2. 4-Nozzle Precision Sprayer Bank
        nozzle_hdr = QHBoxLayout()
        lbl_nz = QLabel("Precision Spray Nozzle Bank (Channels 1–4)")
        lbl_nz.setStyleSheet("font-weight: 700; color: #cbd5e1;")
        nozzle_hdr.addWidget(lbl_nz)
        self.lbl_saved = QLabel("Chemical Saved: 100%")
        self.lbl_saved.setStyleSheet("font-weight: 800; color: #10b981; font-size: 12px;")
        nozzle_hdr.addWidget(self.lbl_saved)
        right_v.addLayout(nozzle_hdr)

        self.nozzle_cards: dict[int, NozzleCard] = {}
        for sid in (1, 2, 3, 4):
            card = NozzleCard(self.engine.spray_channels[sid])
            card.test_requested.connect(self._manual_test_nozzle)
            self.nozzle_cards[sid] = card
            right_v.addWidget(card)

        # 3. Detection & Hardware Controls Card
        set_card = QFrame()
        set_card.setObjectName("Card")
        sv = QVBoxLayout(set_card)
        sv.setContentsMargins(12, 10, 12, 10)
        sv.setSpacing(7)

        lbl_set = QLabel("AI Controls & Hardware Relay")
        lbl_set.setStyleSheet("font-weight: 700; color: #cbd5e1;")
        sv.addWidget(lbl_set)

        t_grid = QGridLayout()
        t_grid.setSpacing(6)
        self.chk_heatmap = QCheckBox("AI Lesion Heatmap (CAM)")
        self.chk_heatmap.setChecked(True)
        self.chk_heatmap.stateChanged.connect(self._rerun_image_if_active)

        self.chk_multizone = QCheckBox("Multi-Zone Boom (3x2)")
        self.chk_multizone.setChecked(False)
        self.chk_multizone.setToolTip("Scans 6 field zones in parallel for wide crop videos")
        self.chk_multizone.stateChanged.connect(self._rerun_image_if_active)

        self.chk_leaf_gate = QCheckBox("Strict Color Gate")
        self.chk_leaf_gate.setChecked(False)  # Neural No-Leaf class handles non-leaves cleanly!
        self.chk_leaf_gate.setToolTip("Extra HSV green check (optional; Neural No-Leaf class is always active)")
        self.chk_leaf_gate.stateChanged.connect(self._rerun_image_if_active)

        self.chk_audio = QCheckBox("Spray Beep Alert")
        self.chk_audio.setChecked(False)

        t_grid.addWidget(self.chk_heatmap, 0, 0)
        t_grid.addWidget(self.chk_multizone, 0, 1)
        t_grid.addWidget(self.chk_leaf_gate, 1, 0)
        t_grid.addWidget(self.chk_audio, 1, 1)
        sv.addLayout(t_grid)

        conf_row = QHBoxLayout()
        self.lbl_conf = QLabel("Confidence Gate: 55%")
        self.lbl_conf.setStyleSheet("font-size: 12px; color: #94a3b8; min-width: 135px;")
        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setRange(35, 90)
        self.conf_slider.setValue(55)
        self.conf_slider.valueChanged.connect(self._on_conf_changed)
        conf_row.addWidget(self.lbl_conf)
        conf_row.addWidget(self.conf_slider, 1)
        sv.addLayout(conf_row)

        hw_grid = QGridLayout()
        hw_grid.setSpacing(6)
        hw_lbl = QLabel("Arduino / ESP32 4-Relay Serial (115200 baud):")
        hw_lbl.setStyleSheet("font-size: 11px; font-weight: 700; color: #94a3b8;")
        hw_grid.addWidget(hw_lbl, 0, 0, 1, 3)

        self.port_combo = QComboBox()
        self._refresh_ports()
        hw_grid.addWidget(self.port_combo, 1, 0)

        btn_ref = QPushButton("Refresh")
        btn_ref.clicked.connect(self._refresh_ports)
        hw_grid.addWidget(btn_ref, 1, 1)

        self.btn_serial = QPushButton("Connect")
        self.btn_serial.clicked.connect(self._toggle_serial)
        hw_grid.addWidget(self.btn_serial, 1, 2)
        sv.addLayout(hw_grid)

        right_v.addWidget(set_card)
        right_v.addStretch(1)

        right_scroll.setWidget(right_container)
        splitter.addWidget(right_scroll)
        splitter.setSizes([890, 465])
        self.pages.addWidget(body_wrap)

        # ================== PAGE 1: FYP METRICS & TANK MANAGER ==================
        self.pages.addWidget(self._build_metrics_and_tanks_page())

        # ================== PAGE 2: ABOUT PROJECT ==================
        self.pages.addWidget(self._build_about_page())

    def _build_metrics_and_tanks_page(self) -> QWidget:
        page = QWidget()
        lay = QHBoxLayout(page)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(16)

        # Left 60%: Model Metrics & Built-in Thesis Plot Viewer (scrollable for smaller screens)
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setFrameShape(QFrame.NoFrame)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        left_card = QFrame()
        left_card.setObjectName("Card")
        lv = QVBoxLayout(left_card)
        lv.setContentsMargins(16, 14, 16, 14)
        lv.setSpacing(10)

        arch = self.engine.meta.get("model_arch", "CropGuard AI")
        m = self.engine.meta.get("metrics", {})
        hdr = QLabel(f"Model Evaluation & FYP Defense Benchmarks\n{arch}")
        hdr.setWordWrap(True)
        hdr.setStyleSheet("font-size: 14px; font-weight: 800; color: #38bdf8;")
        lv.addWidget(hdr)

        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(8)
        for lbl, val, col in [
            ("Lab Val Acc", f"{m.get('plantvillage_val_acc', 0):.2f}%", "#38bdf8"),
            ("Wild Field Acc", f"{m.get('wild_field_test_acc', 0):.2f}%", "#f59e0b"),
            ("Wild Spray Acc", f"{m.get('wild_field_spray_acc', 0):.2f}%", "#10b981"),
            ("No-Leaf Safety", f"{m.get('non_leaf_rejection_acc', 0):.1f}%", "#a855f7"),
            ("Combined Acc", f"{m.get('combined_acc', 0):.2f}%", "#e2e8f0"),
        ]:
            box = QFrame()
            box.setObjectName("KpiBox")
            box.setStyleSheet("QFrame#KpiBox { background-color: #0f172a; border: 1px solid #1e293b; border-radius: 8px; }")
            bv = QVBoxLayout(box)
            bv.setContentsMargins(10, 8, 10, 8)
            bv.setSpacing(2)
            l1 = QLabel(lbl)
            l1.setStyleSheet("font-size: 11px; color: #94a3b8; background: transparent;")
            l2 = QLabel(val)
            l2.setStyleSheet(f"font-size: 19px; font-weight: 900; color: {col}; background: transparent;")
            bv.addWidget(l1)
            bv.addWidget(l2)
            kpi_row.addWidget(box)
        lv.addLayout(kpi_row)

        plot_bar = QHBoxLayout()
        plot_bar.addWidget(QLabel("Select Evaluation Chart:"))
        self.plot_combo = QComboBox()
        self.plot_files = [
            ("Architecture & Ensemble Ablation Study", "model_comparison.png"),
            ("5-Channel Precision Spray Reliability Matrix", "spray_confusion_matrix.png"),
            ("Training & Validation Curves", "training_curves.png"),
            ("Per-Class F1 Score Breakdown (27 Classes)", "per_class_f1.png"),
            ("Full 27-Class Confusion Matrix", "confusion_matrix.png"),
        ]
        for label, _ in self.plot_files:
            self.plot_combo.addItem(label)
        self.plot_combo.currentIndexChanged.connect(self._show_selected_plot)
        plot_bar.addWidget(self.plot_combo, 1)
        lv.addLayout(plot_bar)

        self._current_plot_pix: QPixmap | None = None
        self.plot_view = QLabel("Chart preview")
        self.plot_view.setAlignment(Qt.AlignCenter)
        self.plot_view.setMinimumSize(460, 380)
        self.plot_view.setStyleSheet("background-color: #050914; border: 1px solid #1e293b; border-radius: 8px; padding: 6px;")
        lv.addWidget(self.plot_view, 1)

        left_scroll.setWidget(left_card)
        lay.addWidget(left_scroll, 3)

        # Right 40%: Scrollable Editable Spray Tank Configurator (properly scoped CSS — zero squishing!)
        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setFrameShape(QFrame.NoFrame)
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        right_card = QFrame()
        right_card.setObjectName("Card")
        rv = QVBoxLayout(right_card)
        rv.setContentsMargins(16, 14, 16, 14)
        rv.setSpacing(12)

        thdr = QLabel("Editable Precision Spray Tank Manager (Channels 1–4)")
        thdr.setWordWrap(True)
        thdr.setStyleSheet("font-size: 15px; font-weight: 800; color: #10b981;")
        rv.addWidget(thdr)

        tsub = QLabel("Customize tank chemical formulas & dosages for your local crops. Changes apply immediately to HUD, nozzles & Excel reports.")
        tsub.setWordWrap(True)
        tsub.setStyleSheet("font-size: 12px; color: #94a3b8;")
        rv.addWidget(tsub)

        self.tank_inputs: dict[int, tuple[QLineEdit, QLineEdit, QLineEdit]] = {}
        for sid in (1, 2, 3, 4):
            ch = self.engine.spray_channels[sid]
            grp = QFrame()
            grp.setObjectName(f"TankBox{sid}")
            grp.setStyleSheet(
                f"QFrame#TankBox{sid} {{ background-color: #0f172a; border: 1px solid #1e293b; "
                f"border-left: 5px solid {ch.color_hex}; border-radius: 8px; }}"
            )
            gv = QVBoxLayout(grp)
            gv.setContentsMargins(12, 10, 12, 10)
            gv.setSpacing(8)

            lbl_h = QLabel(f"{ch.code}  —  {ch.target_group}")
            lbl_h.setWordWrap(True)
            lbl_h.setStyleSheet(f"font-size: 13px; font-weight: 800; color: {ch.color_hex}; background: transparent;")
            gv.addWidget(lbl_h)

            fl = QFormLayout()
            fl.setContentsMargins(0, 0, 0, 0)
            fl.setSpacing(7)
            e_title = QLineEdit(ch.title)
            e_chem = QLineEdit(ch.chemical)
            e_dose = QLineEdit(ch.base_dosage)
            for ed in (e_title, e_chem, e_dose):
                ed.setMinimumHeight(30)
            for label_txt, widget in [("Tank Label:", e_title), ("Chemical:", e_chem), ("Dosage:", e_dose)]:
                ql = QLabel(label_txt)
                ql.setStyleSheet("color: #cbd5e1; font-weight: 600; background: transparent;")
                fl.addRow(ql, widget)
            gv.addLayout(fl)

            self.tank_inputs[sid] = (e_title, e_chem, e_dose)
            rv.addWidget(grp)

        btn_save_tanks = QPushButton("Save & Apply Tank Configuration")
        btn_save_tanks.setObjectName("SuccessBtn")
        btn_save_tanks.setMinimumHeight(38)
        btn_save_tanks.clicked.connect(self._save_tank_presets)
        rv.addWidget(btn_save_tanks)
        rv.addStretch(1)

        right_scroll.setWidget(right_card)
        lay.addWidget(right_scroll, 2)

        self._show_selected_plot(0)
        return page

    def _build_about_page(self) -> QWidget:
        """Scrollable FYP Project Overview page discussing datasets, architecture, spray logic & results."""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        wrap = QWidget()
        v = QVBoxLayout(wrap)
        v.setContentsMargins(24, 18, 24, 24)
        v.setSpacing(14)

        def _section(title: str, color: str, body_html: str) -> QFrame:
            card = QFrame()
            card.setObjectName("Card")
            cv = QVBoxLayout(card)
            cv.setContentsMargins(18, 14, 18, 16)
            cv.setSpacing(8)
            t = QLabel(title)
            t.setStyleSheet(f"font-size: 16px; font-weight: 800; color: {color};")
            cv.addWidget(t)
            b = QLabel(body_html)
            b.setWordWrap(True)
            b.setTextFormat(Qt.RichText)
            b.setStyleSheet("font-size: 13px; color: #cbd5e1; line-height: 1.5;")
            cv.addWidget(b)
            return card

        hero = QFrame()
        hero.setObjectName("Card")
        hv = QVBoxLayout(hero)
        hv.setContentsMargins(20, 16, 20, 16)
        hv.setSpacing(6)
        ht = QLabel("About CropGuard AI — Final Year Project (FYP)")
        ht.setStyleSheet("font-size: 21px; font-weight: 900; color: #38bdf8;")
        hs = QLabel(
            "Real-Time Computer Vision Crop Leaf Disease Detection & Automated 4-Channel Precision Pesticide Spraying System"
        )
        hs.setWordWrap(True)
        hs.setStyleSheet("font-size: 14px; font-weight: 600; color: #94a3b8;")
        hv.addWidget(ht)
        hv.addWidget(hs)
        v.addWidget(hero)

        v.addWidget(
            _section(
                "1. Project Motivation & Problem Solved",
                "#38bdf8",
                "Conventional agriculture relies on <b>blanket pesticide spraying</b> across entire fields—wasting expensive "
                "chemicals on healthy plants, harming soil ecosystems, and applying the wrong agent (for example, spraying "
                "fungicide on a bacterial infection). <b>CropGuard AI</b> solves this by continuously analyzing live camera "
                "feeds, smartphone streams, uploaded crop videos, or leaf photos in real time, identifying the exact leaf "
                "pathology, estimating lesion severity, and activating <b>only the specific pesticide spray channel needed</b> "
                "(or locking all nozzles OFF on healthy leaves and non-leaf backgrounds).",
            )
        )

        v.addWidget(
            _section(
                "2. Unified 3-Dataset Engineering & Leakage Prevention",
                "#10b981",
                "We audited, cleaned, and unified <b>3 crop-leaf datasets</b> plus a dedicated <b>Non-Leaf Safety Class</b> "
                "into <b>27 canonical classes</b>:<br>"
                "• <b>PlantVillage (Deduplicated)</b>: Caught and excluded a 100% duplicate nested folder "
                "(<i>PlantVillage/PlantVillage</i>) to guarantee zero train/validation leakage (<b>20,638 unique images</b> "
                "across Bell Pepper, Potato, and Tomato).<br>"
                "• <b>PlantDoc (Real-World Field)</b>: <b>2,572 in-the-wild field images</b> with natural backgrounds and "
                "lighting variations (official test split strictly held out for unbiased real-world evaluation).<br>"
                "• <b>High-Resolution Wild Apple Dataset</b>: <b>150 DSLR field photos</b> (Apple Healthy, Apple Powdery Mildew, "
                "and Cedar Apple Rust).<br>"
                "• <b>27th Neural Safety Class (Background / Non-Plant)</b>: <b>1,840 non-leaf images</b> (real indoor/object "
                "photos + hard-negative green shirts, desks, faces, and text screens) so non-leaf objects achieve "
                "<b>100% safe NO-SPRAY rejection</b> while severely brown/necrotic leaves are still detected cleanly.",
            )
        )

        v.addWidget(
            _section(
                "3. AI Architecture, Domain Bridging & Explainable Heatmaps",
                "#a855f7",
                "• <b>Dual-Backbone Fused Ensemble (v2)</b>: Trained both <b>ConvNeXt-Tiny (ImageNet-22K pretrained)</b> "
                "for global blight/leaf structure and <b>EfficientNetV2-S (ImageNet-21K pretrained)</b> for fine-grained "
                "leaf spots at <b>288×288</b> resolution on a CUDA GPU using FP16 mixed precision, Mixup + CutMix, "
                "Model EMA, and domain-aware balanced sampling.<br>"
                "• <b>Studio-to-Wild Background Compositing</b>: 42% of studio PlantVillage leaves were dynamically segmented "
                "and composited onto real-world clutter and simulated smartphone glare during training—jumping real-world "
                "wild field accuracy from <b>74.81% (v1 baseline)</b> to <b>81.20% (v2 ensemble)</b>.<br>"
                "• <b>Zero-Latency Explainable AI (CAM Heatmap)</b>: Exported both backbones + a Class Activation Map (CAM) "
                "head into a single fused <b>ONNX DirectML GPU</b> model (28–53 FPS live) that highlights exact diseased "
                "lesions on the leaf with zero extra latency.",
            )
        )

        v.addWidget(
            _section(
                "4. Precision 4-Channel Spray Matrix & Variable-Rate Dosing",
                "#f59e0b",
                "• <b>NO SPRAY (Channel 0)</b>: Healthy leaves or Non-Leaf/Background — valves locked closed to maximize chemical savings.<br>"
                "• <b>SPRAY 1 — Broad-Spectrum Fungicide</b> (<i>Mancozeb 75% WP / Azoxystrobin</i>): Early/Late Blight, Septoria Leaf Spot, Target Spot, Leaf Mold, Apple Scab, Corn Leaf Blight, Grape Black Rot.<br>"
                "• <b>SPRAY 2 — Copper Bactericide</b> (<i>Copper Hydroxide / Oxychloride</i>): Bell Pepper & Tomato Bacterial Spot (agronomically separated from fungicides).<br>"
                "• <b>SPRAY 3 — Sulfur / Triazole Fungicide</b> (<i>Wettable Sulfur / Myclobutanil</i>): Apple & Squash Powdery Mildew, Cedar Apple Rust, Corn Common Rust.<br>"
                "• <b>SPRAY 4 — Miticide & Vector Control</b> (<i>Abamectin / Neem Oil</i>): Spider Mites & Insect-Vectored Viruses (paired with a quarantine advisory).<br>"
                "• <b>Variable-Rate Severity Control</b>: Estimates diseased lesion area % to adjust spray rate: "
                "<b>Mild (&lt;12% → 0.7× pulse)</b>, <b>Moderate (12–32% → 1.0× pulse)</b>, <b>Severe (&gt;32% → 1.3× pulse)</b>.",
            )
        )

        v.addWidget(
            _section(
                "5. Key System Features, Verified Results & Hardware Integration",
                "#38bdf8",
                "• <b>Verified Benchmarks (3,647 held-out images)</b>: <b>99.55%</b> Lab Val Acc · <b>81.20%</b> Wild Field "
                "Disease Acc · <b>92.86%</b> Wild Field Spray-Tank Acc · <b>100.0%</b> Non-Leaf Rejection · "
                "<b>99.18%</b> Overall 5-Channel Spray Matrix Reliability.<br>"
                "• <b>Live & Offline Modes</b>: Laptop/USB Webcam + Wi-Fi Phone IP Camera streaming, Video Analyzer with "
                "anti-flicker temporal hysteresis & color-coded Spray Timeline, Multi-Zone 3×2 Field Boom Scanner, "
                "Single/Batch Image Inspector, and 1-click export to <b>Annotated MP4</b>, <b>Excel (.xlsx)</b>, <b>CSV</b>, and <b>HTML</b>.<br>"
                "• <b>Hardware-Ready Sprayer</b>: Sends live <code>SPRAY:0</code>..<code>SPRAY:4</code> commands over USB Serial "
                "(115200 baud) to our included <b>Arduino / ESP32 4-Relay Firmware</b> (<code>arduino_sprayer.ino</code>) with "
                "a 3-second failsafe auto-shutoff watchdog.",
            )
        )

        v.addStretch(1)
        scroll.setWidget(wrap)
        return scroll

    def _show_selected_plot(self, idx: int) -> None:
        if idx < 0 or idx >= len(self.plot_files):
            return
        fname = self.plot_files[idx][1]
        p = self.engine.models_dir / fname
        if p.exists():
            self._current_plot_pix = QPixmap(str(p))
            self._render_plot_pixmap()
        else:
            self._current_plot_pix = None
            self.plot_view.setText(f"Plot not found: {fname}")

    def _render_plot_pixmap(self) -> None:
        if self._current_plot_pix is None:
            return
        avail_w = max(440, self.plot_view.width() - 18)
        avail_h = max(340, self.plot_view.height() - 18)
        self.plot_view.setPixmap(
            self._current_plot_pix.scaled(avail_w, avail_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        )

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if getattr(self, "mode", "") == "metrics":
            self._render_plot_pixmap()

    def _save_tank_presets(self) -> None:
        updated = dict(self.engine.spray_channels)
        for sid, (e_title, e_chem, e_dose) in self.tank_inputs.items():
            base = updated[sid]
            updated[sid] = SprayChannel(
                spray_id=base.spray_id,
                code=base.code,
                title=e_title.text().strip() or base.title,
                chemical=e_chem.text().strip() or base.chemical,
                active_ingredient=base.active_ingredient,
                base_dosage=e_dose.text().strip() or base.base_dosage,
                target_group=base.target_group,
                color_hex=base.color_hex,
                bgr=base.bgr,
                serial_cmd=base.serial_cmd,
            )
            self.nozzle_cards[sid].update_channel(updated[sid])
        self.engine.save_presets(updated)
        QMessageBox.information(self, "Saved", "Spray tank presets updated and saved to spray_presets.json!")

    # ---------------- Drag & Drop ----------------
    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        urls = event.mimeData().urls()
        if not urls:
            return
        path = Path(urls[0].toLocalFile())
        ext = path.suffix.lower()
        if ext in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
            self._switch_mode("video")
            self._load_video_path(path)
        elif ext in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            self._switch_mode("image")
            self._load_image_path(path)

    # ---------------- Mode Switching ----------------
    def _switch_mode(self, mode: str) -> None:
        self._stop_all_streams()
        self.mode = mode
        for btn, m in [
            (self.btn_mode_camera, "camera"),
            (self.btn_mode_video, "video"),
            (self.btn_mode_image, "image"),
            (self.btn_mode_metrics, "metrics"),
            (self.btn_mode_about, "about"),
        ]:
            btn.setProperty("active", m == mode)
            btn.style().unpolish(btn)
            btn.style().polish(btn)

        if mode == "metrics":
            self.pages.setCurrentIndex(1)
            self._show_selected_plot(self.plot_combo.currentIndex())
            return
        if mode == "about":
            self.pages.setCurrentIndex(2)
            return

        self.pages.setCurrentIndex(0)
        self.engine.reset_session()
        self._clear_event_table()
        self.timeline_bar.set_data(1, {})

        self.camera_bar.setVisible(mode == "camera")
        self.video_bar.setVisible(mode == "video")
        self.image_bar.setVisible(mode == "image")

        if mode == "camera":
            self.viewport.setText("Click 'Start Live Camera' (supports Laptop Cam, USB Cam, or Wi-Fi Phone IP Webcam).")
        elif mode == "video":
            self.viewport.setText("Click 'Upload Leaf Video' or drag & drop any .mp4/.avi/.mov/.mkv video here.")
        else:
            self.viewport.setText("Click 'Upload Leaf Image', 'Batch Inspect Folder', or drag & drop a leaf photo here.")

    def _stop_all_streams(self) -> None:
        self.timer.stop()
        self.cam_running = False
        self.video_playing = False
        self.btn_cam_toggle.setText("Start Live Camera")
        self.btn_cam_toggle.setObjectName("SuccessBtn")
        self.btn_cam_toggle.style().polish(self.btn_cam_toggle)
        self.btn_play_pause.setText("Play")
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.sprayer.send_channel(0, force=True)

    # ---------------- Camera Mode ----------------
    def _toggle_camera(self) -> None:
        if self.cam_running:
            self._stop_all_streams()
            return
        idx = self.cam_combo.currentIndex()
        if idx == 3:
            src = self.ip_url_edit.text().strip()
            cap = cv2.VideoCapture(src)
        else:
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(idx)
        if not cap.isOpened():
            QMessageBox.warning(self, "Camera Unavailable", "Could not open camera/stream. Check camera index, permissions, or IP URL.")
            return
        if idx != 3:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap = cap
        self.cam_running = True
        self.cam_start_time = time.monotonic()
        self.cam_frame_idx = 0
        self.engine.reset_session()
        self._clear_event_table()
        self.btn_cam_toggle.setText("Stop Camera")
        self.btn_cam_toggle.setObjectName("DangerBtn")
        self.btn_cam_toggle.style().polish(self.btn_cam_toggle)
        self.timer.start(30)

    # ---------------- Video Analyzer Mode ----------------
    def _open_video(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(
            self, "Select Leaf Video", "", "Video Files (*.mp4 *.avi *.mov *.mkv *.webm);;All Files (*)"
        )
        if path_str:
            self._load_video_path(Path(path_str))

    def _load_video_path(self, path: Path) -> None:
        self._stop_all_streams()
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            QMessageBox.warning(self, "Video Error", "Unable to open the selected video file.")
            return

        self.video_path = path
        self.cap = cap
        self.video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.video_total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        self.video_frame_idx = 0
        self.engine.reset_session()
        self._clear_event_table()
        self.timeline_bar.set_data(self.video_total_frames, {})

        self.video_slider.setRange(0, max(0, self.video_total_frames - 1))
        self.video_slider.setValue(0)
        self.video_slider.setEnabled(True)
        self.btn_play_pause.setEnabled(True)
        self.btn_export_video.setEnabled(True)

        self.video_playing = True
        self.btn_play_pause.setText("Pause")
        self._update_video_timer_interval()
        self._on_tick()

    def _toggle_video_play(self) -> None:
        if self.cap is None:
            return
        if self.video_playing:
            self.video_playing = False
            self.timer.stop()
            self.btn_play_pause.setText("Play")
            self.sprayer.send_channel(0, force=True)
        else:
            if self.video_frame_idx >= self.video_total_frames - 1:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self.video_frame_idx = 0
                self.engine.reset_session()
                self._clear_event_table()
            self.video_playing = True
            self.btn_play_pause.setText("Pause")
            self._update_video_timer_interval()

    def _update_video_timer_interval(self) -> None:
        if not self.video_playing:
            return
        speed = {0: 0.5, 1: 1.0, 2: 1.5, 3: 2.0}.get(self.speed_combo.currentIndex(), 1.0)
        self.timer.start(max(12, int(1000.0 / (self.video_fps * speed))))

    def _on_video_seek(self) -> None:
        self.slider_dragging = False
        if self.cap is None:
            return
        target = self.video_slider.value()
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        self.video_frame_idx = target
        ok, frame = self.cap.read()
        if ok:
            self._process_and_display(frame, target / self.video_fps, target, use_focus_box=False, smooth_alpha=0.5, dwell=1)

    def _export_video(self) -> None:
        if self.video_path is None:
            return
        default_out = str(self.video_path.with_name(f"{self.video_path.stem}_cropguard_annotated.mp4"))
        out_str, _ = QFileDialog.getSaveFileName(self, "Save Annotated Video", default_out, "MP4 Video (*.mp4)")
        if not out_str:
            return
        if self.video_playing:
            self._toggle_video_play()

        dlg = QProgressDialog("Analyzing and exporting annotated video...", "Cancel", 0, 100, self)
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.setValue(0)

        self._export_worker = VideoExportWorker(
            self.video_path,
            Path(out_str),
            conf_threshold=self.conf_slider.value() / 100.0,
            leaf_gate=self.chk_leaf_gate.isChecked(),
            show_heatmap=self.chk_heatmap.isChecked(),
            multizone=self.chk_multizone.isChecked(),
        )
        self._export_worker.progress.connect(lambda c, t: dlg.setValue(int(c * 100 / max(1, t))))
        self._export_worker.finished_ok.connect(
            lambda st: (
                dlg.close(),
                QMessageBox.information(
                    self,
                    "Export Complete",
                    f"Annotated video saved:\n{out_str}\n\n"
                    f"Frames Analyzed: {st.total_frames}\n"
                    f"Spray Events Logged: {len(st.events)}\n"
                    f"Estimated Pesticide Saved: {st.chemical_saved_pct:.1f}%",
                ),
            )
        )
        self._export_worker.failed.connect(lambda err: (dlg.close(), QMessageBox.critical(self, "Export Failed", err)))
        self._export_worker.start()

    def _export_excel(self) -> None:
        if self.engine.stats.total_frames == 0:
            QMessageBox.information(self, "No Data Yet", "Analyze a video, folder, or live camera session first.")
            return
        stamp = time.strftime("%Y%m%d_%H%M%S")
        default_name = f"cropguard_spray_data_{stamp}.xlsx"
        out_str, _ = QFileDialog.getSaveFileName(self, "Export Excel Workbook", default_name, "Excel Workbook (*.xlsx)")
        if not out_str:
            return
        if not out_str.lower().endswith(".xlsx"):
            out_str += ".xlsx"
        src = self.video_path.name if self.video_path else f"{self.mode.title()} Session"
        try:
            export_session_excel(
                self.engine.stats,
                Path(out_str),
                source_name=src,
                channels=self.engine.spray_channels,
            )
            QMessageBox.information(
                self,
                "Excel Exported",
                f"Saved formatted Excel workbook:\n{out_str}\n\n"
                "Includes 3 sheets:\n• Summary & Analytics\n• Spray Event Timeline\n• Spray Tank Matrix",
            )
        except Exception as exc:
            QMessageBox.critical(self, "Excel Export Error", str(exc))

    def _export_report(self) -> None:
        if self.engine.stats.total_frames == 0:
            QMessageBox.information(self, "No Data Yet", "Analyze a video, folder, or live session first.")
            return
        folder = QFileDialog.getExistingDirectory(self, "Select Folder for Spray Reports (Excel + CSV + HTML)")
        if not folder:
            return
        stamp = time.strftime("%Y%m%d_%H%M%S")
        out_dir = Path(folder)
        xlsx_path = out_dir / f"cropguard_report_{stamp}.xlsx"
        csv_path = out_dir / f"cropguard_report_{stamp}.csv"
        html_path = out_dir / f"cropguard_report_{stamp}.html"
        src = self.video_path.name if self.video_path else f"{self.mode.title()} Session"
        export_session_excel(self.engine.stats, xlsx_path, source_name=src, channels=self.engine.spray_channels)
        export_session_csv(self.engine.stats, csv_path)
        export_session_html(self.engine.stats, html_path, source_name=src)
        QMessageBox.information(self, "Reports Saved", f"Saved:\n• {xlsx_path.name}\n• {csv_path.name}\n• {html_path.name}")

    # ---------------- Image & Batch Inspector Mode ----------------
    def _open_image(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(
            self, "Select Leaf Image", "", "Images (*.jpg *.jpeg *.png *.bmp *.webp);;All Files (*)"
        )
        if path_str:
            self._load_image_path(Path(path_str))

    def _load_image_path(self, path: Path) -> None:
        data = np.fromfile(str(path), dtype=np.uint8)
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if bgr is None:
            QMessageBox.warning(self, "Image Error", "Could not decode the selected image.")
            return
        self.current_image_bgr = bgr
        self.engine.reset_session()
        self._clear_event_table()
        self._process_and_display(bgr, 0.0, 0, use_focus_box=False, smooth_alpha=1.0, dwell=1, source_file=path.name)

    def _batch_inspect_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Folder of Leaf Images to Inspect")
        if not folder:
            return
        dlg = QProgressDialog("Running batch leaf disease inspection...", "Cancel", 0, 100, self)
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.setValue(0)

        self._batch_worker = BatchFolderWorker(Path(folder), conf_threshold=self.conf_slider.value() / 100.0)
        self._batch_worker.progress.connect(lambda c, t: dlg.setValue(int(c * 100 / max(1, t))))

        def _done(stats):
            dlg.close()
            self.engine.stats = stats
            self._clear_event_table()
            self._sync_event_table()
            self.lbl_saved.setText(f"Chemical Saved: {stats.chemical_saved_pct:.1f}%")
            out_dir = Path(folder)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            xlsx_p = out_dir / f"batch_spray_report_{stamp}.xlsx"
            csv_p = out_dir / f"batch_spray_report_{stamp}.csv"
            html_p = out_dir / f"batch_spray_report_{stamp}.html"
            export_session_excel(stats, xlsx_p, source_name=Path(folder).name, channels=self.engine.spray_channels)
            export_session_csv(stats, csv_p)
            export_session_html(stats, html_p, source_name=Path(folder).name)
            QMessageBox.information(
                self,
                "Batch Inspection Complete",
                f"Inspected {stats.total_frames} images!\n"
                f"Healthy: {stats.healthy_frames} | Diseased (Sprayed): {stats.sprayed_frames}\n"
                f"Chemical Saved vs Blanket Spraying: {stats.chemical_saved_pct:.1f}%\n\n"
                f"Reports automatically saved inside folder:\n• {xlsx_p.name}\n• {csv_p.name}\n• {html_p.name}",
            )

        self._batch_worker.finished_ok.connect(_done)
        self._batch_worker.failed.connect(lambda err: (dlg.close(), QMessageBox.critical(self, "Batch Error", err)))
        self._batch_worker.start()

    def _rerun_image_if_active(self) -> None:
        if self.mode == "image" and self.current_image_bgr is not None:
            self.engine.reset_session()
            self._clear_event_table()
            self._process_and_display(self.current_image_bgr, 0.0, 0, use_focus_box=False, smooth_alpha=1.0, dwell=1)

    def _save_snapshot(self) -> None:
        if self.last_annotated_bgr is None:
            QMessageBox.information(self, "No Frame", "No analyzed frame to save yet.")
            return
        out_str, _ = QFileDialog.getSaveFileName(self, "Save Annotated Image", "cropguard_snapshot.png", "PNG (*.png);;JPEG (*.jpg)")
        if not out_str:
            return
        ok, buf = cv2.imencode(Path(out_str).suffix or ".png", self.last_annotated_bgr)
        if ok:
            buf.tofile(out_str)

    # ---------------- Core Frame Tick & UI Update ----------------
    def _on_tick(self) -> None:
        if self.cap is None:
            return
        ok, frame = self.cap.read()
        if not ok:
            if self.mode == "video":
                self.video_playing = False
                self.timer.stop()
                self.btn_play_pause.setText("Replay")
                self.sprayer.send_channel(0, force=True)
            return

        if self.mode == "camera":
            ts = time.monotonic() - self.cam_start_time
            self.cam_frame_idx += 1
            self._process_and_display(
                frame, ts, self.cam_frame_idx,
                use_focus_box=self.chk_focus_box.isChecked() and not self.chk_multizone.isChecked(),
                smooth_alpha=0.38, dwell=3,
            )
        elif self.mode == "video":
            self.video_frame_idx = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
            ts = self.video_frame_idx / max(1.0, self.video_fps)
            if not self.slider_dragging:
                self.video_slider.setValue(min(self.video_frame_idx, self.video_total_frames - 1))
            tot_s = self.video_total_frames / max(1.0, self.video_fps)
            self.lbl_time.setText(f"{self._fmt_time(ts)} / {self._fmt_time(tot_s)}")
            self._process_and_display(frame, ts, self.video_frame_idx, use_focus_box=False, smooth_alpha=0.38, dwell=3)
            self.timeline_bar.set_data(self.video_total_frames, self.engine.stats.frame_spray_map)

    def _process_and_display(
        self,
        frame_bgr: np.ndarray,
        timestamp_s: float,
        frame_idx: int,
        *,
        use_focus_box: bool,
        smooth_alpha: float,
        dwell: int,
        source_file: str = "",
    ) -> None:
        res = self.engine.predict_frame(
            frame_bgr,
            conf_threshold=self.conf_slider.value() / 100.0,
            leaf_gate=self.chk_leaf_gate.isChecked(),
            use_focus_box=use_focus_box,
            multizone=self.chk_multizone.isChecked(),
            smooth_alpha=smooth_alpha,
            dwell_frames=dwell,
            record_stats=True,
            timestamp_s=timestamp_s,
            frame_idx=frame_idx,
            source_file=source_file,
        )

        annotated = draw_hud(
            frame_bgr,
            res,
            show_heatmap=self.chk_heatmap.isChecked(),
            show_focus_box=use_focus_box,
        )
        self.last_annotated_bgr = annotated
        self._render_bgr_to_viewport(annotated)
        self._update_sidebar(res)

        if time.monotonic() < self.manual_test_until:
            active_sid = self.manual_test_channel
        else:
            active_sid = res.spray.spray_id
        for sid, card in self.nozzle_cards.items():
            card.set_active(sid == active_sid)
        self.sprayer.send_channel(active_sid)

        # Optional non-blocking distinct audio alert on spray activation
        if self.chk_audio.isChecked() and winsound is not None and active_sid > 0:
            now = time.monotonic()
            if active_sid != self._last_beep_channel or (now - self._last_beep_time) > 3.0:
                self._last_beep_channel = active_sid
                self._last_beep_time = now
                freq = 650 + active_sid * 140
                threading.Thread(target=lambda f=freq: winsound.Beep(f, 90), daemon=True).start()
        elif active_sid == 0:
            self._last_beep_channel = 0

    def _render_bgr_to_viewport(self, bgr: np.ndarray) -> None:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
        pix = QPixmap.fromImage(qimg).scaled(self.viewport.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.viewport.setPixmap(pix)

    def _update_sidebar(self, res: PredictionResult) -> None:
        ch = res.spray
        self.spray_banner.setText(f"{ch.code} — {ch.title.upper()}")
        self.spray_banner.setStyleSheet(
            f"background-color: {ch.color_hex}; color: #ffffff; font-size: 15px; "
            f"font-weight: 900; border-radius: 8px; padding: 4px;"
        )

        if res.status == "NO_LEAF":
            self.lbl_disease.setText("No Leaf Detected (Background / Object)")
            self.lbl_meta.setText(f"Neural Safety Gate Active  |  {res.inference_ms:.0f} ms")
            self.lbl_severity.setText("Severity: None")
            self.sev_bar.setValue(0)
            self.lbl_prescription.setText(
                "Hold a real leaf or phone screen showing a leaf in frame. "
                "All pesticide nozzles remain safely locked OFF."
            )
        elif res.status == "UNCERTAIN":
            guess = res.disease_info.display_name if res.disease_info else "Unknown"
            self.lbl_disease.setText(f"Uncertain ({res.confidence:.1f}%) — Move Closer")
            self.lbl_meta.setText(f"Best Guess: {guess}  |  {res.inference_ms:.0f} ms")
            self.lbl_severity.setText("Severity: —")
            self.sev_bar.setValue(0)
            self.lbl_prescription.setText("Confidence is below safety gate. Adjust focus/lighting or lower the slider.")
        else:
            info = res.disease_info
            self.lbl_disease.setText(info.display_name)
            self.lbl_meta.setText(f"Pathogen: {info.pathogen}  |  Conf: {res.confidence:.1f}%  |  {res.inference_ms:.0f} ms")
            self.lbl_severity.setText(f"Severity: {res.severity_label} ({res.lesion_pct:.0f}%)")
            self.sev_bar.setValue(int(res.lesion_pct))
            self.lbl_prescription.setText(
                f"Chemical: {ch.chemical} ({ch.base_dosage})\n"
                f"Rate: {res.rate_recommendation}\n"
                f"Advisory: {info.advisory}"
            )

        for i, (lbl, bar) in enumerate(self.top3_rows):
            if i < len(res.top3):
                name, pct, sid = res.top3[i]
                lbl.setText(f"{i+1}. {name}  [{self.engine.spray_channels[sid].code}]")
                bar.setValue(int(pct))
                bar.setFormat(f"{pct:.1f}%")
            else:
                lbl.setText("—")
                bar.setValue(0)
                bar.setFormat("0%")

        self.lbl_saved.setText(f"Chemical Saved: {self.engine.stats.chemical_saved_pct:.1f}%")
        self._sync_event_table()

    def _sync_event_table(self) -> None:
        events = self.engine.stats.events
        while self.logged_events_count < len(events):
            ev = events[self.logged_events_count]
            self.logged_events_count += 1
            row = 0
            self.event_table.insertRow(row)
            t_txt = ev.source_file if ev.source_file else f"{ev.timestamp_s:.1f}s"
            items = [
                QTableWidgetItem(t_txt),
                QTableWidgetItem(ev.disease_name),
                QTableWidgetItem(f"{ev.confidence:.0f}%"),
                QTableWidgetItem(f"{ev.severity_label} ({ev.lesion_pct:.0f}%)"),
                QTableWidgetItem(ev.spray_code),
                QTableWidgetItem(f"{ev.chemical} — {ev.rate_recommendation}"),
            ]
            items[4].setForeground(QColor(self.engine.spray_channels[ev.spray_id].color_hex))
            for col, it in enumerate(items):
                self.event_table.setItem(row, col, it)

    def _clear_event_table(self) -> None:
        self.event_table.setRowCount(0)
        self.logged_events_count = 0

    def _reset_stats(self) -> None:
        self.engine.reset_session()
        self._clear_event_table()
        self.timeline_bar.set_data(max(1, self.video_total_frames), {})
        self.lbl_saved.setText("Chemical Saved: 100.0%")

    def _on_conf_changed(self, val: int) -> None:
        self.lbl_conf.setText(f"Confidence Gate: {val}%")
        self._rerun_image_if_active()

    def _manual_test_nozzle(self, spray_id: int) -> None:
        self.manual_test_channel = spray_id
        self.manual_test_until = time.monotonic() + 1.5
        for sid, card in self.nozzle_cards.items():
            card.set_active(sid == spray_id)
        self.sprayer.send_channel(spray_id, force=True)
        QTimer.singleShot(1550, self._clear_manual_test)

    def _clear_manual_test(self) -> None:
        if time.monotonic() >= self.manual_test_until and not (self.cam_running or self.video_playing):
            for card in self.nozzle_cards.values():
                card.set_active(False)
            self.sprayer.send_channel(0, force=True)

    # ---------------- Hardware Serial ----------------
    def _refresh_ports(self) -> None:
        self.port_combo.clear()
        ports = SerialSprayer.list_ports()
        self.port_combo.addItems(ports if ports else ["Simulation Mode (No COM)"])

    def _toggle_serial(self) -> None:
        if self.sprayer.connected:
            self.sprayer.disconnect()
            self.btn_serial.setText("Connect")
            return
        port = self.port_combo.currentText()
        if port.startswith("Simulation"):
            QMessageBox.information(
                self,
                "Simulation Mode",
                "No USB Arduino/ESP32 detected — running in full Visual Nozzle Simulation mode.\n"
                "Flash arduino_sprayer.ino onto an Arduino/ESP32 connected to a 4-channel relay module and click Refresh.",
            )
            return
        try:
            self.sprayer.connect(port)
            self.btn_serial.setText("Disconnect")
        except Exception as exc:
            QMessageBox.warning(self, "Serial Connection Error", str(exc))

    @staticmethod
    def _fmt_time(sec: float) -> str:
        s = max(0, int(sec))
        return f"{s // 60:02d}:{s % 60:02d}"

    def closeEvent(self, event) -> None:
        self._stop_all_streams()
        self.sprayer.disconnect()
        super().closeEvent(event)


def main() -> None:
    app = QApplication(sys.argv)
    app.setStyleSheet(DARK_STYLESHEET)
    try:
        win = CropGuardWindow()
    except Exception as exc:
        QMessageBox.critical(None, "Startup Error", str(exc))
        sys.exit(1)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
