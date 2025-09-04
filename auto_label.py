import os
import cv2
import numpy as np
import pandas as pd
from pathlib import Path

# Directory structure assumption:
# dataset/
#   Common_Rust/
#   Gray_Leaf_Spot/
#   Blight/
#   Healthy/

base_dir = Path('dataset')  # Local relative path
classes = {
    'Common Rust': 'rust',
    'Gray Leaf Spot': 'spot',
    'Blight': 'blight',
    'Healthy': 'healthy'
}


def rule_based_label(img):
    """
    Quick heuristic to label image based on lesion color and shape.
    - Rust: reddish-brown small circular spots
    - Spot: grayish rectangular marks
    - Blight: large ellipsoidal patches
    - Healthy: no lesions detected
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # Rust (reddish): Hue ~0–20, high saturation
    mask_rust = cv2.inRange(hsv, (0, 100, 100), (20, 255, 255))
    # Spot (gray): low saturation, mid-value
    mask_spot = cv2.inRange(hsv, (0, 0, 80), (180, 50, 200))

    def lesion_area(mask):
        return np.sum(mask > 0) / mask.size

    rust_area = lesion_area(mask_rust)
    spot_area = lesion_area(mask_spot)

    # Simple thresholds — adjust during tuning
    if rust_area > 0.01:
        return 'Common Rust'
    elif spot_area > 0.005:
        return 'Gray Leaf Spot'
    else:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY_INV)
        cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if any(1000 < cv2.contourArea(c) < 10000 for c in cnts):
            return 'Blight'
        return 'Healthy'


# Gather labels
annotations = []
for label_dir in base_dir.iterdir():
    if label_dir.is_dir():
        for img_path in label_dir.iterdir():
            img = cv2.imread(str(img_path))
            auto_label = rule_based_label(img)
            annotations.append({'filename': img_path.name, 'auto_label': auto_label})

df = pd.DataFrame(annotations)
df.to_csv('auto_labels.csv', index=False)

print(df['auto_label'].value_counts())
print("Auto-labeling complete. Saved to auto_labels.csv")
