import cv2

from segmentation import threshold_segmentation, region_growing, contour_segmentation
from edge_detection import sobel_edges, canny_edges
from corner_detection import harris_corners
from plate_extraction import extract_plate
from ocr import extract_text
from utils import show, save_image, resize

# ================== LOAD IMAGE ==================
image = cv2.imread("sample_images/car.jpg")

if image is None:
    print("Error: Image not found. Check path.")
    exit()

# Resize for consistency
image = resize(image)

# Save original
save_image("outputs/original.jpg", image)

# ================== UNIT II (EDGE DETECTION) ==================
sobel = sobel_edges(image)
canny = canny_edges(image)

save_image("outputs/sobel.jpg", sobel)
save_image("outputs/canny.jpg", canny)

# ================== UNIT IV (SEGMENTATION) ==================
thresh = threshold_segmentation(image)
region = region_growing(image)
edges, contour_mask = contour_segmentation(image)

save_image("outputs/threshold.jpg", thresh)
save_image("outputs/region.jpg", region)
save_image("outputs/contours.jpg", contour_mask)

# ================== UNIT III (CORNER DETECTION) ==================
corners_img, corner_map = harris_corners(image)

save_image("outputs/corners.jpg", corners_img)

# ================== PLATE EXTRACTION ==================
plate = extract_plate(image, canny)

# ================== OCR ==================
if plate is not None:
    save_image("outputs/plate.jpg", plate)

    text = extract_text(plate)
    print("\nDetected Plate Number:", text)

    show("Extracted Plate", plate)
else:
    print("\nPlate not detected. Try another image.")

# ================== DISPLAY ALL OUTPUTS ==================
show("Original Image", image)
show("Sobel Edge Detection", sobel)
show("Canny Edge Detection", canny)
show("Threshold Segmentation", thresh)
show("Region Growing", region)
show("Contour Segmentation", contour_mask)
show("Harris Corners", corners_img)

cv2.destroyAllWindows()