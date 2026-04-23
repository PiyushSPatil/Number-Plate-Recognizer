import cv2
import os

# Show image
import matplotlib.pyplot as plt

def show(title, image):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    plt.imshow(image)
    plt.title(title)
    plt.axis('off')
    plt.show()

# Save image
def save_image(path, image):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, image)

# Draw bounding box
def draw_bbox(image, x, y, w, h):
    img_copy = image.copy()
    cv2.rectangle(img_copy, (x, y), (x+w, y+h), (0, 255, 0), 2)
    return img_copy

# Resize image (useful for consistent processing)
def resize(image, width=600):
    h, w = image.shape[:2]
    ratio = width / w
    new_dim = (width, int(h * ratio))
    return cv2.resize(image, new_dim)