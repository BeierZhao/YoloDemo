import sys
import cv2
from PyQt5.QtCore import QThread, pyqtSignal, Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QLCDNumber,
    QSlider, QPushButton, QVBoxLayout, QHBoxLayout, QGridLayout,
    QSizePolicy, QFrame
)
import camera_module
import vision_algorithm


class ImageProcessThread(QThread):
    update_ui_signal = pyqtSignal(QImage, int, list)
    show_original_signal = pyqtSignal(QImage)
    show_preprocess_signal = pyqtSignal(QImage)
    show_contours_signal = pyqtSignal(QImage)

    def __init__(self, camera, threshold, min_area, crop_ratio=0.6, conf=0.15, parent=None):
        super().__init__(parent)
        self.camera = camera
        self.is_running = True
        self.current_threshold = threshold
        self.current_min_area = min_area
        self.current_crop_ratio = crop_ratio
        self.current_conf = conf

    def run(self):
        while self.is_running:
            # 同步置信度到算法模块（不改变 process_frame 接口）
            vision_algorithm.set_confidence_threshold(self.current_conf)

            success, frame = self.camera.read_frame()
            if not success:
                continue

            # 视野裁剪
            h, w = frame.shape[:2]
            crop_ratio = max(0.1, min(1.0, self.current_crop_ratio))
            new_w = int(w * crop_ratio)
            new_h = int(h * crop_ratio)
            x1 = (w - new_w) // 2
            y1 = (h - new_h) // 2
            frame_cropped = frame[y1:y1 + new_h, x1:x1 + new_w]

            q_original = self.cvimage_to_qimage(frame_cropped)
            self.show_original_signal.emit(q_original)

            # 阶段图（注意：YOLO版本这些函数只返回占位，但为了 UI 完整性仍保留）
            binary_mask = vision_algorithm._preprocess_and_segment(frame_cropped, self.current_threshold)
            preprocess_img = cv2.cvtColor(binary_mask, cv2.COLOR_GRAY2BGR)
            q_pre = self.cvimage_to_qimage(preprocess_img)
            self.show_preprocess_signal.emit(q_pre)

            contours, centers = vision_algorithm._analyze_contours(binary_mask, self.current_min_area)
            stage2_img = frame_cropped.copy()
            cv2.drawContours(stage2_img, contours, -1, (0, 255, 0), 2)
            for cx, cy in centers:
                cv2.drawMarker(stage2_img, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
            q_contours = self.cvimage_to_qimage(stage2_img)
            self.show_contours_signal.emit(q_contours)

            # 主处理（使用 process_frame，内部会调用 YOLO + 跟踪）
            res_img, count, _ = vision_algorithm.process_frame(
                frame_cropped,
                self.current_threshold,
                self.current_min_area,
            )
            q_final = self.cvimage_to_qimage(res_img)
            self.update_ui_signal.emit(q_final, count, centers)

    @staticmethod
    def cvimage_to_qimage(cv_img):
        h, w, ch = cv_img.shape
        bytes_per_line = ch * w
        rgb = cv_img[..., ::-1].copy()
        q_img = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        return q_img.copy()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("工业 AI 视觉质检系统")
        self.camera = camera_module.CameraWorker()
        self.thread = None
        self.image_labels = {}
        self.init_ui()

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setSpacing(10)

        # ---------- 2x2 宫格布局 ----------
        self.grid_layout = QGridLayout()
        self.grid_layout.setSpacing(8)

        positions = [
            ('original', "原始图像（裁剪后）", 0, 0),
            ('preprocess', "预处理二值图", 0, 1),
            ('contours', "轮廓分析", 1, 0),
            ('final', "最终结果（带编号）", 1, 1),
        ]
        for key, title, row, col in positions:
            container, img_label = self._create_image_label(title)
            self.grid_layout.addWidget(container, row, col)
            self.image_labels[key] = img_label

        self.grid_layout.setRowStretch(0, 1)
        self.grid_layout.setRowStretch(1, 1)
        self.grid_layout.setColumnStretch(0, 1)
        self.grid_layout.setColumnStretch(1, 1)

        root_layout.addLayout(self.grid_layout, 1)

        # ---------- 控制面板 ----------
        control_panel = QFrame()
        control_panel.setFrameShape(QFrame.StyledPanel)
        control_layout = QVBoxLayout(control_panel)
        control_layout.setSpacing(8)

        row1 = QHBoxLayout()

        # 二值化阈值滑块（保留，YOLO模式下不用但保留调节）
        thr_group = QVBoxLayout()
        thr_label = QLabel("二值化阈值")
        thr_label.setAlignment(Qt.AlignCenter)
        self.QSlider_Threshold = QSlider(Qt.Horizontal)
        self.QSlider_Threshold.setRange(0, 255)
        self.QSlider_Threshold.setValue(127)
        self.QSlider_Threshold.valueChanged.connect(self.on_slider_value_changed)
        thr_group.addWidget(thr_label)
        thr_group.addWidget(self.QSlider_Threshold)
        row1.addLayout(thr_group)

        # 视野裁剪比例滑块
        crop_group = QVBoxLayout()
        crop_label = QLabel("视野裁剪比例")
        crop_label.setAlignment(Qt.AlignCenter)
        self.QSlider_Crop = QSlider(Qt.Horizontal)
        self.QSlider_Crop.setRange(10, 100)
        self.QSlider_Crop.setValue(60)
        self.QSlider_Crop.setTickPosition(QSlider.TicksBelow)
        self.QSlider_Crop.setTickInterval(10)
        self.QSlider_Crop.valueChanged.connect(self.on_crop_value_changed)
        crop_group.addWidget(crop_label)
        crop_group.addWidget(self.QSlider_Crop)
        row1.addLayout(crop_group)

        # 置信度阈值滑块（新增）
        conf_group = QVBoxLayout()
        conf_label = QLabel("置信度阈值")
        conf_label.setAlignment(Qt.AlignCenter)
        self.QSlider_Conf = QSlider(Qt.Horizontal)
        self.QSlider_Conf.setRange(5, 100)   # 5% 到 100%
        self.QSlider_Conf.setValue(15)       # 默认 15%
        self.QSlider_Conf.setTickPosition(QSlider.TicksBelow)
        self.QSlider_Conf.setTickInterval(5)
        self.QSlider_Conf.valueChanged.connect(self.on_conf_value_changed)
        conf_group.addWidget(conf_label)
        conf_group.addWidget(self.QSlider_Conf)
        row1.addLayout(conf_group)

        # 检测计数显示
        count_group = QVBoxLayout()
        count_label = QLabel("检测数量")
        count_label.setAlignment(Qt.AlignCenter)
        self.QLCDNumber_Count = QLCDNumber()
        self.QLCDNumber_Count.setDigitCount(5)
        self.QLCDNumber_Count.setSegmentStyle(QLCDNumber.Flat)
        self.QLCDNumber_Count.display(0)
        count_group.addWidget(count_label)
        count_group.addWidget(self.QLCDNumber_Count)
        row1.addLayout(count_group)

        control_layout.addLayout(row1)

        # 启停按钮
        btn_row = QHBoxLayout()
        self.QPushButton_Start = QPushButton("▶ 启动")
        self.QPushButton_Start.clicked.connect(self.on_start_clicked)
        self.QPushButton_Stop = QPushButton("⏹ 停止")
        self.QPushButton_Stop.clicked.connect(self.on_stop_clicked)
        self.QPushButton_Stop.setEnabled(False)
        btn_row.addStretch()
        btn_row.addWidget(self.QPushButton_Start)
        btn_row.addWidget(self.QPushButton_Stop)
        btn_row.addStretch()
        control_layout.addLayout(btn_row)

        root_layout.addWidget(control_panel, 0)

    def _create_image_label(self, title):
        container = QFrame()
        container.setFrameShape(QFrame.Box)
        container.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout = QVBoxLayout(container)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(2)

        lbl_title = QLabel(title)
        lbl_title.setAlignment(Qt.AlignCenter)
        lbl_title.setStyleSheet("font-weight: bold; color: #333;")

        lbl_image = QLabel("等待启动...")
        lbl_image.setAlignment(Qt.AlignCenter)
        lbl_image.setMinimumSize(160, 120)
        lbl_image.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        lbl_image.setStyleSheet("background-color: #1e1e1e; color: #aaa;")
        lbl_image.setScaledContents(False)

        layout.addWidget(lbl_title)
        layout.addWidget(lbl_image, 1)
        return container, lbl_image

    # ---------- 槽函数 ----------
    def on_start_clicked(self):
        if not self.camera.open_camera(0):
            print("无法打开相机")
            return

        self.thread = ImageProcessThread(
            self.camera,
            self.QSlider_Threshold.value(),
            1000,
            self.QSlider_Crop.value() / 100.0,
            self.QSlider_Conf.value() / 100.0,   # 传入初始置信度
        )
        self.thread.show_original_signal.connect(
            lambda img: self._set_pixmap(self.image_labels['original'], img))
        self.thread.show_preprocess_signal.connect(
            lambda img: self._set_pixmap(self.image_labels['preprocess'], img))
        self.thread.show_contours_signal.connect(
            lambda img: self._set_pixmap(self.image_labels['contours'], img))
        self.thread.update_ui_signal.connect(self.update_display)
        self.thread.start()

        self.QPushButton_Start.setEnabled(False)
        self.QPushButton_Stop.setEnabled(True)

    def on_stop_clicked(self):
        if self.thread is not None:
            self.thread.is_running = False
            self.thread.wait()
            self.thread = None
        self.camera.close_camera()
        self.QPushButton_Start.setEnabled(True)
        self.QPushButton_Stop.setEnabled(False)

    def on_slider_value_changed(self, value):
        if self.thread is not None:
            self.thread.current_threshold = value

    def on_crop_value_changed(self, value):
        if self.thread is not None:
            self.thread.current_crop_ratio = value / 100.0

    def on_conf_value_changed(self, value):
        if self.thread is not None:
            self.thread.current_conf = value / 100.0

    def update_display(self, q_img, count, centers):
        self._set_pixmap(self.image_labels['final'], q_img)
        self.QLCDNumber_Count.display(count)

    def _set_pixmap(self, label, q_img):
        if label is None:
            return
        pixmap = QPixmap.fromImage(q_img)
        scaled = pixmap.scaled(label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        label.setPixmap(scaled)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())