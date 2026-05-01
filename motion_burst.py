# /// script
# dependencies = [
#   "gphoto2",
#   "numpy",
#   "opencv-python",
#   "PySide6",
# ]
# ///

import gphoto2 as gp
import cv2
import numpy as np
import os
import time
import json
import sys
import threading
import queue

from PySide6.QtCore import QEvent, Qt, QThread, QRectF, Signal
from PySide6.QtGui import QAction, QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

# --- 全局常量与清理 ---

CONFIG_FILE = "camera_configs.json"
PREVIEW_TARGET_FPS = 24
BG_INITIAL_VARIANCE = 25.0
BG_MAX_VARIANCE = 3600.0
BG_STD_WEIGHT = 2.5
BG_VARIANCE_LEARN_MULTIPLIER = 2.0
MOTION_OPEN_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def clear_mac_usb_processes():
    """极其强力地清理 macOS 占用相机的进程（不等待，直接抢占）"""
    processes = ["ptpcamerad", "Photos", "Image Capture", "SonyImagingEdge", "PTPCamera"]
    for _ in range(2):
        for p in processes:
            os.system(f"killall -9 \"{p}\" 2>/dev/null")


def put_latest(target_queue, item):
    try:
        while True:
            target_queue.get_nowait()
    except queue.Empty:
        pass
    try:
        target_queue.put_nowait(item)
    except queue.Full:
        pass


class CameraThread(QThread):
    def __init__(self, camera, rotation_getter, motion_thread, preview_thread):
        super().__init__()
        self.camera = camera
        self.rotation_getter = rotation_getter
        self.motion_thread = motion_thread
        self.preview_thread = preview_thread
        self.trigger_queue = queue.Queue(maxsize=1)
        self.last_capture_time = 0
        self.capture_cooldown = 0.25
        self.running = True

    def request_capture(self):
        put_latest(self.trigger_queue, time.time())

    def stop(self):
        self.running = False

    def run(self):
        while self.running:
            frame_raw = self.get_frame_raw()
            self.quick_drain_events()
            self.handle_capture_requests()

            if frame_raw is None:
                time.sleep(0.01)
                continue

            self.motion_thread.submit_frame(frame_raw)
            self.preview_thread.submit_frame(frame_raw)

    def handle_capture_requests(self):
        try:
            self.trigger_queue.get_nowait()
        except queue.Empty:
            return

        now = time.time()
        if (now - self.last_capture_time) <= self.capture_cooldown:
            return

        try:
            self.camera.trigger_capture()
            self.last_capture_time = now
        except Exception:
            self.quick_drain_events(500)

    def quick_drain_events(self, timeout_ms=1):
        try:
            start = time.time()
            while (time.time() - start) < (timeout_ms / 1000.0):
                event_type, _ = self.camera.wait_for_event(1)
                if event_type == gp.GP_EVENT_TIMEOUT:
                    break
        except Exception:
            pass

    def get_frame_raw(self):
        try:
            camera_file = self.camera.capture_preview()
            img = cv2.imdecode(
                np.frombuffer(camera_file.get_data_and_size(), dtype=np.uint8),
                cv2.IMREAD_COLOR,
            )
            rotation_state = self.rotation_getter()
            if rotation_state == 1:
                return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
            if rotation_state == 2:
                return cv2.rotate(img, cv2.ROTATE_180)
            if rotation_state == 3:
                return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
            return img
        except Exception:
            return None


class MotionThread(QThread):
    feedback_ready = Signal(object, bool)

    def __init__(self, data_lock, roi_configs, learn_speed_getter, threshold_getter):
        super().__init__()
        self.data_lock = data_lock
        self.roi_configs = roi_configs
        self.learn_speed_getter = learn_speed_getter
        self.threshold_getter = threshold_getter
        self.frame_queue = queue.Queue(maxsize=1)
        self.running = True

    def submit_frame(self, frame):
        put_latest(self.frame_queue, frame)

    def stop(self):
        self.running = False

    def run(self):
        while self.running:
            try:
                frame_raw = self.frame_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            roi_feedback, motion_any = self.detect_motion(frame_raw)
            self.feedback_ready.emit(roi_feedback, motion_any)

    def detect_motion(self, frame_raw):
        h, w = frame_raw.shape[:2]
        motion_any = False
        lr = self.learn_speed_getter()
        threshold = self.threshold_getter()
        roi_feedback = []

        with self.data_lock:
            roi_snapshot = [
                (
                    i,
                    roi,
                    tuple(roi["rect_norm"]),
                    float(roi["sensitivity"]),
                    roi.get("bg_mean", roi.get("bg")),
                    roi.get("bg_var"),
                    bool(roi.get("resample_requested")),
                    bool(roi.get("enabled", True)),
                )
                for i, roi in enumerate(self.roi_configs)
            ]

        for i, roi, rect_norm, sensitivity, bg_mean, bg_var, resample_requested, enabled in roi_snapshot:
            nx, ny, nw, nh = rect_norm
            px, py, pw, ph = int(nx * w), int(ny * h), int(nw * w), int(nh * h)
            if pw <= 5 or ph <= 5:
                continue
            if not enabled:
                roi_feedback.append(
                    {"norm": (nx, ny, nw, nh), "change": 0.0, "triggered": False, "enabled": False, "id": i}
                )
                continue

            roi_gray = cv2.GaussianBlur(
                cv2.cvtColor(frame_raw[py : py + ph, px : px + pw], cv2.COLOR_BGR2GRAY),
                (21, 21),
                0,
            )
            roi_float = roi_gray.astype(np.float32)

            if (
                resample_requested
                or bg_mean is None
                or bg_var is None
                or bg_mean.shape != roi_gray.shape
                or bg_var.shape != roi_gray.shape
            ):
                bg_mean = roi_float.copy()
                bg_var = np.full(roi_gray.shape, BG_INITIAL_VARIANCE, dtype=np.float32)
                with self.data_lock:
                    if any(current is roi for current in self.roi_configs):
                        roi["bg_mean"] = bg_mean
                        roi["bg_var"] = bg_var
                        roi.pop("bg", None)
                        roi["resample_requested"] = False

            delta = cv2.absdiff(roi_float, bg_mean)
            adaptive_threshold = np.minimum(
                threshold + BG_STD_WEIGHT * np.sqrt(bg_var),
                255.0,
            )
            thresh = (delta > adaptive_threshold).astype(np.uint8) * 255
            thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, MOTION_OPEN_KERNEL)
            change = cv2.countNonZero(thresh) / (pw * ph)
            is_m = change > sensitivity

            if lr > 0:
                variance_lr = min(lr * BG_VARIANCE_LEARN_MULTIPLIER, 0.05)
                cv2.accumulateWeighted((roi_float - bg_mean) ** 2, bg_var, variance_lr)
                np.minimum(bg_var, BG_MAX_VARIANCE, out=bg_var)
                if not is_m:
                    cv2.accumulateWeighted(roi_float, bg_mean, lr)

            if is_m:
                motion_any = True
            roi_feedback.append(
                {"norm": (nx, ny, nw, nh), "change": change, "triggered": is_m, "enabled": True, "id": i}
            )

        return roi_feedback, motion_any


class PreviewThread(QThread):
    preview_ready = Signal(object, object)

    def __init__(self):
        super().__init__()
        self.frame_queue = queue.Queue(maxsize=1)
        self.feedback_lock = threading.Lock()
        self.latest_feedback = []
        self.running = True

    def submit_frame(self, frame):
        put_latest(self.frame_queue, frame)

    def update_feedback(self, feedback):
        with self.feedback_lock:
            self.latest_feedback = list(feedback)

    def clear_feedback(self):
        with self.feedback_lock:
            self.latest_feedback = []

    def stop(self):
        self.running = False

    def run(self):
        next_preview_time = 0
        while self.running:
            try:
                frame = self.frame_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            now = time.time()
            if now < next_preview_time:
                continue
            next_preview_time = now + (1.0 / PREVIEW_TARGET_FPS)

            with self.feedback_lock:
                feedback = list(self.latest_feedback)

            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w = img_rgb.shape[:2]
            bytes_per_line = img_rgb.strides[0]
            image = QImage(img_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888).copy()
            self.preview_ready.emit(image, feedback)


class VideoWidget(QWidget):
    roi_created = Signal(object)
    point_selected = Signal(float, float)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(520, 420)
        self.setMouseTracking(True)
        self.image = None
        self.feedback = []
        self.trap_enabled = True
        self.adding_roi = False
        self.temp_start = None
        self.temp_end = None
        self.disp_w = 1
        self.disp_h = 1
        self.off_x = 0
        self.off_y = 0

    def set_adding_roi(self, enabled):
        self.adding_roi = enabled
        self.temp_start = None
        self.temp_end = None
        self.update()

    def set_preview(self, image, feedback):
        self.image = image
        self.feedback = feedback
        self.update()

    def clear_feedback(self):
        self.feedback = []
        self.update()

    def set_trap_enabled(self, enabled):
        self.trap_enabled = enabled
        self.update()

    def set_roi_enabled(self, idx, enabled):
        self.feedback = [
            {**item, "enabled": enabled} if item.get("id") == idx else item
            for item in self.feedback
        ]
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#1a1a1a"))

        if self.image is not None and self.image.width() > 0 and self.image.height() > 0:
            ratio = min(self.width() / self.image.width(), self.height() / self.image.height())
            self.disp_w = max(1, int(self.image.width() * ratio))
            self.disp_h = max(1, int(self.image.height() * ratio))
            self.off_x = (self.width() - self.disp_w) // 2
            self.off_y = (self.height() - self.disp_h) // 2
            target = QRectF(self.off_x, self.off_y, self.disp_w, self.disp_h)
            painter.drawImage(target, self.image)

            for item in self.feedback:
                rid = item["id"]
                nx, ny, nw, nh = item["norm"]
                if not self.trap_enabled or not item.get("enabled", True):
                    color = QColor("#555555")
                else:
                    color = QColor("red") if item["triggered"] else QColor("#00ff00")
                painter.setPen(QPen(color, 2))
                x1 = self.off_x + nx * self.disp_w
                y1 = self.off_y + ny * self.disp_h
                x2 = x1 + nw * self.disp_w
                y2 = y1 + nh * self.disp_h
                painter.drawRect(QRectF(x1, y1, x2 - x1, y2 - y1))
                painter.drawText(int(x1), int(max(14, y1 - 5)), f"#{rid} {item['change']:.1%}")

        if self.adding_roi and self.temp_start and self.temp_end:
            painter.setPen(QPen(QColor("white"), 1, Qt.DashLine))
            x1, y1 = self.temp_start
            x2, y2 = self.temp_end
            painter.drawRect(QRectF(min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1)))

    def mousePressEvent(self, event):
        if self.adding_roi and event.button() == Qt.LeftButton:
            self.temp_start = (event.position().x(), event.position().y())
            self.temp_end = self.temp_start
            self.update()
            return

        if not self.adding_roi and event.button() == Qt.LeftButton:
            point = self.normalized_point(event.position().x(), event.position().y())
            if point is not None:
                self.point_selected.emit(point[0], point[1])

    def mouseMoveEvent(self, event):
        if self.adding_roi and self.temp_start:
            self.temp_end = (event.position().x(), event.position().y())
            self.update()

    def mouseReleaseEvent(self, event):
        if not self.adding_roi or not self.temp_start or event.button() != Qt.LeftButton:
            return

        x1 = (self.temp_start[0] - self.off_x) / self.disp_w
        y1 = (self.temp_start[1] - self.off_y) / self.disp_h
        x2 = (event.position().x() - self.off_x) / self.disp_w
        y2 = (event.position().y() - self.off_y) / self.disp_h

        nx = max(0.0, min(1.0, min(x1, x2)))
        ny = max(0.0, min(1.0, min(y1, y2)))
        nw = max(0.0, min(1.0, abs(x1 - x2)))
        nh = max(0.0, min(1.0, abs(y1 - y2)))

        self.temp_start = None
        self.temp_end = None
        self.update()

        if nw > 0.01 and nh > 0.01:
            self.roi_created.emit([nx, ny, nw, nh])

    def normalized_point(self, view_x, view_y):
        if self.disp_w <= 0 or self.disp_h <= 0:
            return None
        nx = (view_x - self.off_x) / self.disp_w
        ny = (view_y - self.off_y) / self.disp_h
        if 0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0:
            return nx, ny
            return None


class NoWheelSlider(QSlider):
    def wheelEvent(self, event):
        event.ignore()


class ClickableValueLabel(QLabel):
    clicked = Signal()

    def __init__(self, text):
        super().__init__(text)
        self.setCursor(Qt.PointingHandCursor)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)


ROI_CARD_STYLE = "QGroupBox { border: 2px solid #7a7a7a; border-radius: 6px; margin-top: 8px; padding-top: 8px; }"
ROI_CARD_SELECTED_STYLE = "QGroupBox { border: 2px solid #2f80ff; border-radius: 6px; margin-top: 8px; padding-top: 8px; }"


class RoiGridWidget(QWidget):
    CARD_WIDTH = 205

    def __init__(self):
        super().__init__()
        self.setMinimumWidth(self.CARD_WIDTH)
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(14, 8, 14, 8)
        self.grid.setSpacing(8)
        self.cards = []
        self.columns = 1

    def set_cards(self, cards):
        old_cards = self.cards
        while self.grid.count():
            self.grid.takeAt(0)
        for card in old_cards:
            card.setParent(None)
            card.deleteLater()
        self.cards = list(cards)
        self.relayout()
        self.updateGeometry()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        columns = self.column_count()
        if columns != self.columns:
            self.columns = columns
            self.relayout()

    def column_count(self):
        return max(1, self.width() // self.CARD_WIDTH)

    def relayout(self):
        columns = self.column_count()
        self.columns = columns
        while self.grid.count():
            item = self.grid.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)

        for idx, card in enumerate(self.cards):
            row, col = divmod(idx, columns)
            self.grid.addWidget(card, row, col, Qt.AlignTop | Qt.AlignHCenter)

        side_space = max(14, (self.width() - columns * self.CARD_WIDTH) // 2)
        self.grid.setContentsMargins(side_space, 8, side_space, 8)
        stretch_row = (len(self.cards) + columns - 1) // columns
        self.grid.setRowStretch(stretch_row, 1)
        for col in range(columns):
            self.grid.setColumnStretch(col, 1)
        self.updateGeometry()

    def sizeHint(self):
        return self.grid.sizeHint()

    def minimumSizeHint(self):
        return self.grid.minimumSize()


class MotionWindow(QMainWindow):
    def __init__(self, camera):
        super().__init__()
        self.camera = camera
        self.setWindowTitle("Sony Professional Motion Control - Qt")
        self.resize(1100, 750)

        self.data_lock = threading.Lock()
        self.learn_speed = 0.01
        self.threshold = 25
        self.trap_enabled = True
        self.traps = []
        self.active_trap_id = None
        self.roi_configs = []
        self.roi_cards = {}
        self.selected_roi_idx = None
        self.rotation_state = 0
        self.serial_number = self.get_camera_serial()
        self.load_settings()

        self.setup_ui()
        self.setup_threads()

    def setup_ui(self):
        splitter = QSplitter(Qt.Horizontal)
        self.setCentralWidget(splitter)

        self.video_widget = VideoWidget()
        self.video_widget.roi_created.connect(self.add_roi)
        self.video_widget.point_selected.connect(self.select_roi_at_point)
        splitter.addWidget(self.video_widget)

        self.ctrl_panel = QWidget()
        self.ctrl_panel.setMinimumWidth(460)
        panel_layout = QVBoxLayout(self.ctrl_panel)
        panel_layout.setContentsMargins(10, 10, 10, 10)

        global_group = QGroupBox("全局操作")
        global_layout = QVBoxLayout(global_group)
        top_action_row = QHBoxLayout()
        self.trap_btn = QPushButton("陷阱监控: 启用")
        self.trap_btn.setCheckable(True)
        self.trap_btn.setChecked(True)
        self.trap_btn.clicked.connect(self.toggle_trap_enabled)
        self.manual_capture_btn = QPushButton("手动拍照")
        self.manual_capture_btn.clicked.connect(self.manual_capture)
        top_action_row.addWidget(self.trap_btn)
        top_action_row.addWidget(self.manual_capture_btn)

        tool_row = QHBoxLayout()
        rotate_btn = QPushButton("旋转 ↺")
        rotate_btn.clicked.connect(lambda: self.rotate(1))
        self.add_btn = QPushButton("添加监控区域")
        self.add_btn.clicked.connect(self.toggle_add_mode)
        tool_row.addWidget(rotate_btn)
        tool_row.addWidget(self.add_btn)
        global_layout.addLayout(top_action_row)
        global_layout.addLayout(tool_row)
        panel_layout.addWidget(global_group)

        trap_group = QGroupBox("陷阱配置")
        trap_layout = QVBoxLayout(trap_group)
        self.trap_selector = QComboBox()
        self.trap_selector.currentIndexChanged.connect(self.on_trap_selection_changed)
        trap_button_row = QHBoxLayout()
        new_trap_btn = QPushButton("新增陷阱")
        new_trap_btn.clicked.connect(self.add_trap)
        rename_trap_btn = QPushButton("重命名")
        rename_trap_btn.clicked.connect(self.rename_trap)
        clear_trap_btn = QPushButton("重新选区")
        clear_trap_btn.clicked.connect(self.clear_active_trap_rois)
        trap_button_row.addWidget(new_trap_btn)
        trap_button_row.addWidget(rename_trap_btn)
        trap_button_row.addWidget(clear_trap_btn)
        trap_layout.addWidget(self.trap_selector)
        trap_layout.addLayout(trap_button_row)
        panel_layout.addWidget(trap_group)

        detection_group = QGroupBox("检测参数")
        detection_layout = QVBoxLayout(detection_group)
        self.threshold_label = ClickableValueLabel(f"阈值: {self.threshold}")
        self.threshold_label.clicked.connect(self.edit_global_threshold)
        self.threshold_slider = NoWheelSlider(Qt.Horizontal)
        self.threshold_slider.setRange(0, 255)
        self.threshold_slider.setValue(self.threshold)
        self.threshold_slider.valueChanged.connect(self.set_threshold)
        self.threshold_slider.sliderReleased.connect(self.save_settings)
        detection_layout.addWidget(self.threshold_label)
        detection_layout.addWidget(self.threshold_slider)

        self.learn_label = ClickableValueLabel(f"背景更新速度: {int(self.learn_speed * 1000)}")
        self.learn_label.clicked.connect(self.edit_learn_speed)
        detection_layout.addWidget(self.learn_label)
        self.learn_slider = NoWheelSlider(Qt.Horizontal)
        self.learn_slider.setRange(0, 100)
        self.learn_slider.setValue(int(self.learn_speed * 1000))
        self.learn_slider.valueChanged.connect(self.set_learn_speed)
        self.learn_slider.sliderReleased.connect(self.save_settings)
        detection_layout.addWidget(self.learn_slider)
        panel_layout.addWidget(detection_group)

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll_area.viewport().installEventFilter(self)
        self.roi_grid_widget = RoiGridWidget()
        self.scroll_area.setWidget(self.roi_grid_widget)
        panel_layout.addWidget(self.scroll_area, 1)

        splitter.addWidget(self.ctrl_panel)
        splitter.setSizes([680, 520])

        quit_action = QAction("Quit", self)
        quit_action.setShortcut("Ctrl+Q")
        quit_action.triggered.connect(self.close)
        self.addAction(quit_action)

        self.refresh_roi_ui()
        self.refresh_trap_selector()

    def eventFilter(self, watched, event):
        if (
            hasattr(self, "scroll_area")
            and watched is self.scroll_area.viewport()
            and event.type() == QEvent.Resize
        ):
            self.roi_grid_widget.setFixedWidth(self.scroll_area.viewport().width())
            self.roi_grid_widget.relayout()
        return super().eventFilter(watched, event)

    def setup_threads(self):
        self.motion_thread = MotionThread(
            self.data_lock,
            self.roi_configs,
            self.get_learn_speed,
            self.get_threshold,
        )
        self.preview_thread = PreviewThread()
        self.camera_thread = CameraThread(
            self.camera,
            self.get_rotation_state,
            self.motion_thread,
            self.preview_thread,
        )

        self.motion_thread.feedback_ready.connect(self.on_feedback_ready)
        self.preview_thread.preview_ready.connect(self.video_widget.set_preview)

        self.motion_thread.start()
        self.preview_thread.start()
        self.camera_thread.start()

    def get_camera_serial(self):
        try:
            config = self.camera.get_config()
            for name in ["serialnumber", "deviceinfo"]:
                try:
                    return config.get_child_by_name(name).get_value()
                except Exception:
                    pass
            return "unknown_camera"
        except Exception:
            return "generic_camera"

    def get_rotation_state(self):
        with self.data_lock:
            return self.rotation_state

    def get_learn_speed(self):
        return self.learn_speed

    def get_threshold(self):
        return self.threshold

    def load_settings(self):
        if os.path.exists(CONFIG_FILE):
            try:
                with open(CONFIG_FILE, "r") as f:
                    data = json.load(f)
                cam_data = data.get(self.serial_number, {})
                self.rotation_state = cam_data.get("rotation", 0)
                self.traps = self.normalize_traps(cam_data)
                self.active_trap_id = cam_data.get("active_trap_id")
                self.threshold = int(cam_data.get("threshold", self.first_roi_threshold(self.traps)))
                self.learn_speed = float(cam_data.get("learn_speed", self.learn_speed))
            except Exception:
                pass
        if not self.traps:
            self.traps = [{"id": "trap_1", "name": "陷阱A", "rois": []}]
        if not any(trap["id"] == self.active_trap_id for trap in self.traps):
            self.active_trap_id = self.traps[0]["id"]
        self.set_active_roi_reference()

    def first_roi_threshold(self, traps):
        for trap in traps:
            for roi in trap.get("rois", []):
                if "threshold" in roi:
                    return roi["threshold"]
        return self.threshold

    def normalize_traps(self, cam_data):
        runtime_rois = []
        traps = cam_data.get("traps")
        if isinstance(traps, list) and traps:
            normalized = []
            for idx, trap in enumerate(traps):
                rois = [self.prepare_roi(roi) for roi in trap.get("rois", [])]
                normalized.append(
                    {
                        "id": trap.get("id") or f"trap_{idx + 1}",
                        "name": trap.get("name") or f"陷阱{idx + 1}",
                        "rois": rois,
                    }
                )
            return normalized

        for roi in cam_data.get("rois", []):
            runtime_rois.append(self.prepare_roi(roi))
        return [{"id": "trap_1", "name": "陷阱A", "rois": runtime_rois}]

    def prepare_roi(self, roi):
        roi = dict(roi)
        roi["enabled"] = bool(roi.get("enabled", True))
        roi["bg"] = None
        roi["resample_requested"] = True
        return roi

    def active_trap(self):
        for trap in self.traps:
            if trap["id"] == self.active_trap_id:
                return trap
        return self.traps[0]

    def set_active_roi_reference(self):
        self.roi_configs = self.active_trap()["rois"]
        if hasattr(self, "motion_thread"):
            self.motion_thread.roi_configs = self.roi_configs

    def save_settings(self):
        with self.data_lock:
            data = {}
            if os.path.exists(CONFIG_FILE):
                try:
                    with open(CONFIG_FILE, "r") as f:
                        data = json.load(f)
                except Exception:
                    pass

            runtime_keys = ["bg", "bg_mean", "bg_var", "resample_requested", "threshold"]
            save_traps = []
            for trap in self.traps:
                save_traps.append(
                    {
                        "id": trap["id"],
                        "name": trap["name"],
                        "rois": [
                            {k: v for k, v in roi.items() if k not in runtime_keys}
                            for roi in trap["rois"]
                        ],
                    }
                )
            data[self.serial_number] = {
                "rotation": self.rotation_state,
                "threshold": self.threshold,
                "learn_speed": self.learn_speed,
                "active_trap_id": self.active_trap_id,
                "traps": save_traps,
            }
            with open(CONFIG_FILE, "w") as f:
                json.dump(data, f, indent=4)

    def refresh_trap_selector(self):
        self.trap_selector.blockSignals(True)
        self.trap_selector.clear()
        active_index = 0
        for idx, trap in enumerate(self.traps):
            self.trap_selector.addItem(trap["name"], trap["id"])
            if trap["id"] == self.active_trap_id:
                active_index = idx
        self.trap_selector.setCurrentIndex(active_index)
        self.trap_selector.blockSignals(False)

    def refresh_roi_ui(self):
        self.preview_thread.clear_feedback() if hasattr(self, "preview_thread") else None
        self.video_widget.clear_feedback()
        self.roi_grid_widget.setFixedWidth(self.scroll_area.viewport().width())

        with self.data_lock:
            roi_snapshot = list(enumerate(self.roi_configs))

        cards = []
        self.roi_cards = {}
        for i, config in roi_snapshot:
            group = QGroupBox(f"ROI #{i}")
            group.setFixedWidth(RoiGridWidget.CARD_WIDTH)
            group.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Minimum)
            group.setStyleSheet(ROI_CARD_STYLE)
            layout = QVBoxLayout(group)

            sensitivity_label = ClickableValueLabel(f"灵敏度: {int(config['sensitivity'] * 100)}%")
            sensitivity_slider = NoWheelSlider(Qt.Horizontal)
            sensitivity_slider.setRange(0, 100)
            sensitivity_slider.setValue(int(config["sensitivity"] * 100))
            sensitivity_slider.valueChanged.connect(
                lambda value, idx=i, label=sensitivity_label: self.set_sensitivity(idx, value, label)
            )
            sensitivity_slider.sliderReleased.connect(self.save_settings)
            sensitivity_label.clicked.connect(
                lambda idx=i, label=sensitivity_label, slider=sensitivity_slider: self.edit_sensitivity(
                    idx, label, slider
                )
            )

            button_row = QHBoxLayout()
            button_row.setContentsMargins(0, 0, 0, 0)
            button_row.setSpacing(4)
            roi_enabled = config.get("enabled", True)
            enabled_btn = QPushButton("启用" if roi_enabled else "禁用")
            enabled_btn.setCheckable(True)
            enabled_btn.setChecked(roi_enabled)
            enabled_btn.setMinimumWidth(44)
            enabled_btn.clicked.connect(lambda checked=False, idx=i: self.toggle_roi_enabled(idx))
            resample_btn = QPushButton("重采样")
            resample_btn.setMinimumWidth(64)
            resample_btn.clicked.connect(lambda checked=False, idx=i: self.request_resample(idx))
            delete_btn = QPushButton("删除")
            delete_btn.setMinimumWidth(44)
            delete_btn.clicked.connect(lambda checked=False, idx=i: self.remove_roi(idx))
            for btn in [enabled_btn, resample_btn, delete_btn]:
                btn.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
            button_row.addWidget(enabled_btn)
            button_row.addWidget(resample_btn)
            button_row.addWidget(delete_btn)

            layout.addWidget(sensitivity_label)
            layout.addWidget(sensitivity_slider)
            layout.addLayout(button_row)
            cards.append(group)
            self.roi_cards[i] = group

        self.roi_grid_widget.set_cards(cards)
        self.apply_roi_selection_highlight()

    def on_trap_selection_changed(self, index):
        if index < 0:
            return
        trap_id = self.trap_selector.itemData(index)
        if trap_id == self.active_trap_id:
            return
        with self.data_lock:
            self.active_trap_id = trap_id
            self.set_active_roi_reference()
        self.selected_roi_idx = None
        self.refresh_roi_ui()
        self.save_settings()

    def set_learn_speed(self, value):
        self.learn_speed = value / 1000.0
        self.learn_label.setText(f"背景更新速度: {int(value)}")

    def edit_learn_speed(self):
        current = int(self.learn_speed * 1000)
        value, ok = QInputDialog.getInt(self, "设置背景更新速度", "背景更新速度", current, 0, 100)
        if not ok:
            return
        self.learn_slider.setValue(value)
        self.set_learn_speed(value)
        self.save_settings()

    def set_threshold(self, value):
        self.threshold = int(value)
        self.threshold_label.setText(f"阈值: {self.threshold}")

    def edit_global_threshold(self):
        value, ok = QInputDialog.getInt(self, "设置阈值", "阈值", self.threshold, 0, 255)
        if not ok:
            return
        self.threshold_slider.setValue(value)
        self.set_threshold(value)
        self.save_settings()

    def select_roi_at_point(self, nx, ny):
        selected_idx = None
        with self.data_lock:
            for i in range(len(self.roi_configs) - 1, -1, -1):
                x, y, w, h = self.roi_configs[i]["rect_norm"]
                if x <= nx <= x + w and y <= ny <= y + h:
                    selected_idx = i
                    break

        self.selected_roi_idx = selected_idx
        self.apply_roi_selection_highlight()
        if selected_idx is not None:
            card = self.roi_cards.get(selected_idx)
            if card is not None:
                self.scroll_area.ensureWidgetVisible(card, 24, 24)

    def apply_roi_selection_highlight(self):
        for idx, card in self.roi_cards.items():
            if idx == self.selected_roi_idx:
                card.setStyleSheet(ROI_CARD_SELECTED_STYLE)
            else:
                card.setStyleSheet(ROI_CARD_STYLE)

    def set_sensitivity(self, idx, value, label=None):
        with self.data_lock:
            if idx >= len(self.roi_configs):
                return
            self.roi_configs[idx]["sensitivity"] = value / 100.0
            if label is not None:
                label.setText(f"灵敏度: {int(value)}%")

    def edit_sensitivity(self, idx, label, slider):
        with self.data_lock:
            if idx >= len(self.roi_configs):
                return
            current = int(self.roi_configs[idx]["sensitivity"] * 100)

        value, ok = QInputDialog.getInt(self, "设置灵敏度", "灵敏度 (%)", current, 0, 100)
        if not ok:
            return
        slider.setValue(value)
        self.set_sensitivity(idx, value, label)
        self.save_settings()

    def request_resample(self, idx):
        with self.data_lock:
            if idx < len(self.roi_configs):
                self.roi_configs[idx]["resample_requested"] = True

    def toggle_roi_enabled(self, idx):
        enabled = None
        with self.data_lock:
            if idx >= len(self.roi_configs):
                return
            self.roi_configs[idx]["enabled"] = not self.roi_configs[idx].get("enabled", True)
            enabled = self.roi_configs[idx]["enabled"]
            self.reset_roi_background(self.roi_configs[idx])
        self.video_widget.set_roi_enabled(idx, enabled)
        self.refresh_roi_ui()
        self.save_settings()

    def remove_roi(self, idx):
        with self.data_lock:
            if idx < len(self.roi_configs):
                self.roi_configs.pop(idx)
        self.selected_roi_idx = None
        self.refresh_roi_ui()
        self.save_settings()

    def next_trap_id(self):
        used = {trap["id"] for trap in self.traps}
        idx = len(self.traps) + 1
        while f"trap_{idx}" in used:
            idx += 1
        return f"trap_{idx}"

    def add_trap(self):
        default_name = f"陷阱{len(self.traps) + 1}"
        name, ok = QInputDialog.getText(self, "新增陷阱", "陷阱名称:", text=default_name)
        if not ok:
            return
        name = name.strip() or default_name
        with self.data_lock:
            trap = {"id": self.next_trap_id(), "name": name, "rois": []}
            self.traps.append(trap)
            self.active_trap_id = trap["id"]
            self.set_active_roi_reference()
        self.refresh_trap_selector()
        self.selected_roi_idx = None
        self.refresh_roi_ui()
        self.save_settings()

    def rename_trap(self):
        trap = self.active_trap()
        name, ok = QInputDialog.getText(self, "重命名陷阱", "陷阱名称:", text=trap["name"])
        if not ok:
            return
        name = name.strip()
        if not name:
            return
        with self.data_lock:
            trap["name"] = name
        self.refresh_trap_selector()
        self.save_settings()

    def clear_active_trap_rois(self):
        result = QMessageBox.question(self, "确认", "重新选区将清空当前陷阱的所有区域")
        if result != QMessageBox.Yes:
            return
        with self.data_lock:
            self.active_trap()["rois"].clear()
            self.set_active_roi_reference()
        self.selected_roi_idx = None
        self.refresh_roi_ui()
        self.save_settings()

    def add_roi(self, rect_norm):
        with self.data_lock:
            self.roi_configs.append(
                {
                    "rect_norm": rect_norm,
                    "sensitivity": 0.05,
                    "enabled": True,
                    "bg_mean": None,
                    "bg_var": None,
                }
            )
            self.selected_roi_idx = len(self.roi_configs) - 1
        self.refresh_roi_ui()
        self.save_settings()

    def toggle_add_mode(self):
        enabled = not self.video_widget.adding_roi
        self.video_widget.set_adding_roi(enabled)
        self.add_btn.setText("停止添加" if enabled else "添加监控区域")
        self.selected_roi_idx = None
        self.apply_roi_selection_highlight()

    def toggle_trap_enabled(self):
        self.trap_enabled = self.trap_btn.isChecked()
        self.trap_btn.setText("陷阱监控: 启用" if self.trap_enabled else "陷阱监控: 禁用")
        self.video_widget.set_trap_enabled(self.trap_enabled)

    def manual_capture(self):
        self.camera_thread.request_capture()

    def rotate_rect_norm(self, rect_norm, direction):
        x, y, w, h = rect_norm
        steps = direction % 4
        for _ in range(steps):
            x, y, w, h = 1.0 - y - h, x, h, w
        return [
            max(0.0, min(1.0, x)),
            max(0.0, min(1.0, y)),
            max(0.0, min(1.0, w)),
            max(0.0, min(1.0, h)),
        ]

    def reset_roi_background(self, roi):
        roi["bg_mean"] = None
        roi["bg_var"] = None
        roi.pop("bg", None)
        roi["resample_requested"] = True

    def rotate(self, direction):
        with self.data_lock:
            self.rotation_state = (self.rotation_state + direction) % 4
            for trap in self.traps:
                for roi in trap["rois"]:
                    roi["rect_norm"] = self.rotate_rect_norm(roi["rect_norm"], direction)
                    self.reset_roi_background(roi)
            self.set_active_roi_reference()

        self.refresh_roi_ui()
        self.save_settings()

    def on_feedback_ready(self, feedback, motion_any):
        self.preview_thread.update_feedback(feedback)
        if self.trap_enabled and motion_any:
            self.camera_thread.request_capture()

    def closeEvent(self, event):
        for thread in [self.camera_thread, self.motion_thread, self.preview_thread]:
            thread.stop()
        for thread in [self.camera_thread, self.motion_thread, self.preview_thread]:
            thread.wait(1500)
        event.accept()


def init_camera_with_retry(retries=5):
    for i in range(retries):
        clear_mac_usb_processes()
        try:
            camera = gp.Camera()
            camera.init()
            return camera
        except Exception:
            if i == retries - 1:
                raise
            time.sleep(0.2)


if __name__ == "__main__":
    cam = None
    try:
        app = QApplication(sys.argv)
        cam = init_camera_with_retry()
        window = MotionWindow(cam)
        window.show()
        exit_code = app.exec()
        if cam is not None:
            cam.exit()
        sys.exit(exit_code)
    except Exception as e:
        if cam is not None:
            try:
                cam.exit()
            except Exception:
                pass
        print(f"Error: {e}")
