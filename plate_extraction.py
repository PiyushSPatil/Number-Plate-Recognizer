import cv2

def extract_plate(image, edges):
    contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    h_img, w_img = image.shape[:2]

    best_plate = None
    best_score = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)

        # Ignore too small or too large
        if area < 1500 or area > (h_img * w_img * 0.6):
            continue

        x, y, w, h = cv2.boundingRect(cnt)

        aspect_ratio = w / float(h)

        # Relaxed ratio
        if not (1.5 < aspect_ratio < 6):
            continue

        # ROI
        roi = edges[y:y+h, x:x+w]

        # Edge density (VERY IMPORTANT)
        edge_pixels = cv2.countNonZero(roi)
        density = edge_pixels / (w * h)

        # Plate has moderate density (characters)
        if 0.1 < density < 0.5:
            if density > best_score:
                best_score = density
                best_plate = image[y:y+h, x:x+w]

    return best_plate


