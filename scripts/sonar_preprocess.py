import cv2
import os
import numpy as np
from scipy.ndimage import uniform_filter
from scipy.ndimage import variance

# Lee Filter (Speckle Denoising)
def lee_filter(img, size=7):
    img = img.astype(np.float32)

    img_mean = uniform_filter(img, size)
    img_sqr_mean = uniform_filter(img**2, size)
    img_variance = img_sqr_mean - img_mean**2

    overall_variance = variance(img)

    weights = img_variance / (img_variance + overall_variance + 1e-8)
    img_output = img_mean + weights * (img - img_mean)

    return img_output


input_dir = "sonar_frames"
output_dir = "sonar_frames_lee_clahe"
os.makedirs(output_dir, exist_ok=True)


# CLAHE Config

clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)

# Processing Pipeline
for img_name in sorted(os.listdir(input_dir)):
    img_path = os.path.join(input_dir, img_name)

    # grayscale
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        continue

    # Normalize to [0, 1]
    img_norm = img / 255.0

    # Apply filter
    img_lee = lee_filter(img_norm, size=7)

    # Convert back to uint8
    img_lee_uint8 = np.clip(img_lee * 255, 0, 255).astype(np.uint8)


    img_enhanced = clahe.apply(img_lee_uint8)

    cv2.imwrite(os.path.join(output_dir, img_name), img_enhanced)

print("Sonar preprocessing (Lee filter + CLAHE) completed.")
