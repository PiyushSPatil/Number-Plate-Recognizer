# main.py
import cv2
from plate_extraction import extract_plate, extract_plate_canny
from ocr import extract_text

def main():
    # Load image
    image = cv2.imread('car_with_plate.jpg')
    
    if image is None:
        print("Error: Could not load image")
        return
    
    # Try both methods
    plate = extract_plate(image.copy(), debug=True)  # Shows detection
    
    if plate is None:
        print("Method 1 failed, trying Canny method...")
        plate = extract_plate_canny(image.copy(), debug=True)
    
    if plate is not None:
        # Save detected plate for debugging
        cv2.imwrite("detected_plate.jpg", plate)
        
        # Extract text
        plate_number = extract_text(plate, debug=True)
        print(f"Detected Plate Number: {plate_number}")
    else:
        print("Could not detect license plate")
        
        # Show original image for manual inspection
        cv2.imshow("Original Image", image)
        cv2.waitKey(0)

if __name__ == "__main__":
    main()