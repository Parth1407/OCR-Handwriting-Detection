import cv2
import numpy as np
import os

def segment_form_to_words(image_path, output_dir):
    """
    Reads an IAM form image, preprocesses it, and uses standard OpenCV techniques
    to segment lines and words.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    img = cv2.imread(image_path)
    if img is None:
        print("Could not read the image.")
        return
        
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 1. Binarize the image and invert mapping
    # Usually handwritten text is dark over white background. We invert it for contour finding.
    _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # IAM forms usually have printed prompt text in the top half, 
    # and handwritten text in the bottom half. 
    # For a simple segmentation, we'll try to get all text components.
    
    # 2. Dilation to connect characters into words
    # A horizontal kernel will bridge gaps between characters
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
    dilated = cv2.dilate(thresh, kernel, iterations=1)
    
    # 3. Find Contours
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    word_count = 0
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        
        # Filter noise based on size heuristics
        if w > 20 and h > 15 and h < 100:
            word_crop = gray[y:y+h, x:x+w]
            
            # Save the segmented word
            cv2.imwrite(os.path.join(output_dir, f"word_{word_count}.png"), word_crop)
            word_count += 1
            
            # Visualize the bounding box
            cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
    # Save the highlighted original form for review
    preview_path = os.path.join(output_dir, "form_segmented_preview.png")
    cv2.imwrite(preview_path, img)
    print(f"Segmented {word_count} words from {image_path} into {output_dir}")

if __name__ == "__main__":
    # Test on a dummy path or replace with an extracted form path
    # segment_form_to_words('path/to/extracted/a01-000u.png', './data/segmented_words')
    pass
