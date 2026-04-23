import cv2
import numpy as np

# Harris Corner Detector
def harris_corners(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = np.float32(gray)

    dst = cv2.cornerHarris(gray, 2, 3, 0.04)
    dst = cv2.dilate(dst, None)

    result = image.copy()
    result[dst > 0.01 * dst.max()] = [0, 0, 255]

    return result, dst