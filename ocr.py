import easyocr
import re

reader = easyocr.Reader(['en'])

def extract_text(image):
    results = reader.readtext(image)

    if len(results) == 0:
        return ""

    text = max(results, key=lambda x: x[2])[1]

    # 🔥 CLEANING STEP
    text = text.upper()

    # Remove unwanted characters
    text = re.sub(r'[^A-Z0-9]', '', text)

    # Fix common OCR mistakes
    text = text.replace('O', '0')  # O → 0
    text = text.replace('I', '1')  # I → 1

    return text