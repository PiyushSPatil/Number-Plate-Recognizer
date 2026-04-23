import cv2
import numpy as np

# 1. Thresholding Segmentation
def threshold_segmentation(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)
    return thresh

# 2. Region Growing (Manual)
def region_growing(image, seed=(100, 100)):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    segmented = np.zeros_like(gray)

    seed_val = gray[seed]
    threshold = 20

    for i in range(h):
        for j in range(w):
            if abs(int(gray[i][j]) - int(seed_val)) < threshold:
                segmented[i][j] = 255

    return segmented

# 3. Edge-based Segmentation (Contours)
def contour_segmentation(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 100, 200)

    contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    mask = np.zeros_like(gray)
    cv2.drawContours(mask, contours, -1, 255, 1)

    return edges, mask