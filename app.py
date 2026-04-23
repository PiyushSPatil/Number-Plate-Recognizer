from flask import Flask, render_template, request
import cv2
import os

from segmentation import threshold_segmentation, region_growing, contour_segmentation
from edge_detection import sobel_edges, canny_edges
from corner_detection import harris_corners
from plate_extraction import extract_plate
from ocr import extract_text

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload():
    file = request.files['image']
    
    if file:
        path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(path)

        image = cv2.imread(path)

        # ===== PROCESSING =====
        sobel = sobel_edges(image)
        canny = canny_edges(image)
        thresh = threshold_segmentation(image)
        region = region_growing(image)
        edges, contours = contour_segmentation(image)
        corners_img, _ = harris_corners(image)

        # Save images
        cv2.imwrite(os.path.join(UPLOAD_FOLDER, "sobel.jpg"), sobel)
        cv2.imwrite(os.path.join(UPLOAD_FOLDER, "canny.jpg"), canny)
        cv2.imwrite(os.path.join(UPLOAD_FOLDER, "threshold.jpg"), thresh)
        cv2.imwrite(os.path.join(UPLOAD_FOLDER, "region.jpg"), region)
        cv2.imwrite(os.path.join(UPLOAD_FOLDER, "contours.jpg"), contours)
        cv2.imwrite(os.path.join(UPLOAD_FOLDER, "corners.jpg"), corners_img)

        # Plate detection
        plate = extract_plate(image, canny)

        plate_path = None
        text = "Not detected"

        if plate is not None:
            plate_path = os.path.join(UPLOAD_FOLDER, "plate.jpg")
            cv2.imwrite(plate_path, plate)
            text = extract_text(plate)

        return render_template('index.html',
                               original=path,
                               plate=plate_path,
                               text=text,
                               sobel="static/uploads/sobel.jpg",
                               canny="static/uploads/canny.jpg",
                               threshold="static/uploads/threshold.jpg",
                               region="static/uploads/region.jpg",
                               contours="static/uploads/contours.jpg",
                               corners="static/uploads/corners.jpg")

    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True)