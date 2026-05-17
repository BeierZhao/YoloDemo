import sys
from PyQt5.QtCore import QThread, pyqtSignal, Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QLabel,
    QLCDNumber,
    QSlider,
    QPushButton,
    QVBoxLayout,
    QHBoxLayout,
    QSizePolicy,
)

import camera_module
import vision_algorithm


class ImageProcessThread(QThread):
    """后台处理线程：持续抓图 → 图像处理 → UI 更新"""

    # 自定义信号：发送 QImage、药片数量、中心坐标列表
    update_ui_signal = pyqtSignal(QImage, int, list)

    def __init__(self, camera, threshold, min_area, parent=None):
        super().__init__(parent)
        self.camera = camera
        self.is_running = True
        self.current_threshold = threshold
        self.current_min_area = min_area

    def run(self):
        while self.is_running:
            # 1. 相机抓图
            # 1. 相机抓图
            success, frame = self.camera.read_frame()
            if not success:
                continue

            # 1.5 软件缩小视野：中心裁剪（例如保留 60% 的画面）
            h, w = frame.shape[:2]
            crop_ratio = 0.6               # 可调：想保留的比例，越小视野越窄
            new_w = int(w * crop_ratio)
            new_h = int(h * crop_ratio)
            x1 = (w - new_w) // 2
            y1 = (h - new_h) // 2
            frame = frame[y1:y1 + new_h, x1:x1 + new_w]

            # 2. 图像处理
            res_img, count, centers = vision_algorithm.process_frame(
                frame,
                self.current_threshold,
                self.current_min_area,
            )

            # 3. OpenCV → PyQt 图像格式转换
            q_image = self.cvimage_to_qimage(res_img)

            # 4. 发射信号更新 UI
            self.update_ui_signal.emit(q_image, count, centers)

    @staticmethod
    def cvimage_to_qimage(cv_img):
        """将 OpenCV BGR 图像转换为 QImage"""
        h, w, ch = cv_img.shape
        bytes_per_line = ch * w
        # BGR -> RGB
        rgb = cv_img[..., ::-1].copy()
        q_img = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        return q_img.copy()  # 复制一份，确保数据不被原始数组影响


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("工业 AI 视觉质检系统")
        self.camera = camera_module.CameraWorker()
        self.thread = None
        self.init_ui()

    def init_ui(self):
        """初始化界面控件与布局"""
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)

        # 视频显示区域
        self.QLabel_Video = QLabel("等待相机启动...")
        self.QLabel_Video.setAlignment(Qt.AlignCenter)
        self.QLabel_Video.setMinimumSize(640, 480)
        self.QLabel_Video.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.QLabel_Video.setStyleSheet("background-color: black; color: white;")
        main_layout.addWidget(self.QLabel_Video)

        # 超大数字计数
        self.QLCDNumber_Count = QLCDNumber()
        self.QLCDNumber_Count.setDigitCount(5)
        self.QLCDNumber_Count.setSegmentStyle(QLCDNumber.Flat)
        self.QLCDNumber_Count.display(0)
        main_layout.addWidget(self.QLCDNumber_Count)

        # 阈值调节滑条
        threshold_layout = QHBoxLayout()
        threshold_label = QLabel("二值化阈值:")
        self.QSlider_Threshold = QSlider(Qt.Horizontal)
        self.QSlider_Threshold.setRange(0, 255)
        self.QSlider_Threshold.setValue(127)
        self.QSlider_Threshold.valueChanged.connect(self.on_slider_value_changed)
        threshold_layout.addWidget(threshold_label)
        threshold_layout.addWidget(self.QSlider_Threshold)
        main_layout.addLayout(threshold_layout)

        # 启停按钮
        btn_layout = QHBoxLayout()
        self.QPushButton_Start = QPushButton("启动")
        self.QPushButton_Start.clicked.connect(self.on_start_clicked)
        self.QPushButton_Stop = QPushButton("停止")
        self.QPushButton_Stop.clicked.connect(self.on_stop_clicked)
        self.QPushButton_Stop.setEnabled(False)
        btn_layout.addWidget(self.QPushButton_Start)
        btn_layout.addWidget(self.QPushButton_Stop)
        main_layout.addLayout(btn_layout)

    def on_start_clicked(self):
        """启动处理线程"""
        # 尝试打开相机
        if not self.camera.open_camera(0):
            print("无法打开相机")
            return

        # 创建线程并启动
        self.thread = ImageProcessThread(
            self.camera,
            self.QSlider_Threshold.value(),
            1000,  # 默认最小面积，不通过界面调节
        )
        self.thread.update_ui_signal.connect(self.update_display)
        self.thread.start()

        self.QPushButton_Start.setEnabled(False)
        self.QPushButton_Stop.setEnabled(True)

    def on_stop_clicked(self):
        """安全关闭线程"""
        if self.thread is not None:
            self.thread.is_running = False
            self.thread.wait()  # 等待线程结束
            self.thread = None

        self.camera.close_camera()
        self.QPushButton_Start.setEnabled(True)
        self.QPushButton_Stop.setEnabled(False)

    def on_slider_value_changed(self, value):
        """动态更新二值化阈值"""
        if self.thread is not None:
            self.thread.current_threshold = value

    def update_display(self, q_image, count, centers):
        """接收线程信号，更新图像、数量等信息"""
        # 1. 更新视频画面
        pixmap = QPixmap.fromImage(q_image)
        scaled_pixmap = pixmap.scaled(
            self.QLabel_Video.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self.QLabel_Video.setPixmap(scaled_pixmap)

        # 2. 更新数量显示
        self.QLCDNumber_Count.display(count)

        # 3. 可选日志输出（此处仅打印，未增加日志文本框）
        # print("中心坐标:", centers)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())