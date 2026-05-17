import cv2
import numpy as np

def _preprocess_and_segment(image, threshold_val):
    """
    预处理并二值化图像。
    参数:
        image: numpy.ndarray，BGR 彩色图像。
        threshold_val: int，二值化阈值。
    返回:
        binary_mask: numpy.ndarray，单通道二值掩膜。
    """
    # 1. 转灰度图
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # 2. 高斯模糊去噪
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    # 3. 二值化
    _, binary = cv2.threshold(blurred, threshold_val, 255, cv2.THRESH_BINARY)
    # 4. 开运算：消除小噪点，分离轻微粘连
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary_mask = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    return binary_mask

def _analyze_contours(binary_mask, min_area):
    """
    查找轮廓、面积过滤并计算重心。
    参数:
        binary_mask: numpy.ndarray，二值掩膜。
        min_area: int，最小面积过滤阈值。
    返回:
        valid_contours: list，有效轮廓列表。
        centers: list of tuple，每个有效轮廓的重心坐标 (x, y)。
    """
    # 1. 查找轮廓
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    valid_contours = []
    centers = []
    
    for cnt in contours:
        # 2. 面积过滤
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        valid_contours.append(cnt)
        
        # 3. 计算空间矩
        M = cv2.moments(cnt)
        if M["m00"] == 0:
            continue
        # 4. 重心坐标
        cx = M["m10"] / M["m00"]
        cy = M["m01"] / M["m00"]
        centers.append((int(cx), int(cy)))
    
    return valid_contours, centers

def _draw_annotations(image, contours, centers):
    """
    在图像上绘制轮廓、中心点及编号。
    参数:
        image: numpy.ndarray，原始 BGR 图像（直接修改，建议传入副本）。
        contours: list，有效轮廓列表。
        centers: list of tuple，中心坐标列表。
    返回:
        annotated_image: numpy.ndarray，标注后的图像。
    """
    annotated = image.copy()
    # 1. 绘制轮廓（绿色）
    cv2.drawContours(annotated, contours, -1, (0, 255, 0), 2)
    
    # 2. 绘制中心点（红色十字）和编号
    for idx, (cx, cy) in enumerate(centers):
        # 十字标记
        cv2.drawMarker(annotated, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
        # 编号文字
        cv2.putText(annotated, str(idx + 1), (cx + 10, cy - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return annotated

def process_frame(image, threshold_val, min_area):
    """
    主处理函数：依次执行预处理、轮廓分析、标注。
    参数:
        image: numpy.ndarray，原始 BGR 图像。
        threshold_val: int，二值化阈值。
        min_area: int，最小面积过滤阈值。
    返回:
        result_image: numpy.ndarray，标注后的图像。
        pill_count: int，检测到的药片数量。
        centers: list of tuple，所有药片的中心坐标 [(x1,y1), (x2,y2), ...]。
    """
    # 预处理与分割
    binary_mask = _preprocess_and_segment(image, threshold_val)
    # 轮廓分析与重心计算
    contours, centers = _analyze_contours(binary_mask, min_area)
    # 绘制标注
    result_image = _draw_annotations(image, contours, centers)
    pill_count = len(centers)
    return result_image, pill_count, centers