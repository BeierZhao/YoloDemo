import cv2

class CameraWorker:
    """硬件驱动层：封装相机操作，提供统一的图像获取接口。"""

    def __init__(self):
        self.cap = None

    def open_camera(self, camera_index):
        """
        打开指定相机。
        参数:
            camera_index: int，相机设备号（0为默认摄像头，1为外接工业相机等）。
        返回:
            success: bool，是否成功打开。
        """
        self.cap = cv2.VideoCapture(camera_index)
        if not self.cap.isOpened():
            return False
        # 设置基础参数：分辨率、帧率
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        return True

    def read_frame(self):
        """
        抓取最新帧。
        返回:
            success: bool，是否成功读取。
            frame: numpy.ndarray，原始BGR彩色图像；失败时为None。
        """
        if self.cap is None or not self.cap.isOpened():
            return False, None
        success, frame = self.cap.read()
        return success, frame

    def close_camera(self):
        """释放相机资源。"""
        if self.cap is not None:
            self.cap.release()
            self.cap = None