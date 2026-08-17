# Boat Detection and Localization in Sonar Imagery

Deep learning-based boat detection and localization in forward-looking sonar imagery using **YOLOv8**, with a comparative study between **sonar-only** training and **sonar + top-view image** training.

## Overview

Detecting objects in sonar imagery is challenging due to factors such as **speckle noise, low contrast, and distortions caused by underwater signal propagation**.

This project investigates the use of **YOLOv8 with transfer learning** to detect boats in forward-looking sonar images.

The project also compares two training approaches:

* **Model A:** Trained exclusively on sonar images
* **Model B:** Trained using both sonar and top-view optical images

The results show that the **sonar-only model achieved more reliable detections**, with higher precision, recall, mAP, and fewer false positives than the model trained with additional top-view images.

---

## Key Features

* Forward-looking sonar image processing
* Sonar video frame extraction
* Speckle noise reduction using **Lee Filter**
* Local contrast enhancement using **CLAHE**
* Manual bounding-box annotation using **Label Studio**
* YOLO-format dataset generation
* YOLOv8 object detection
* Transfer learning using pretrained YOLOv8 weights
* Comparison of sonar-only vs. multimodal training
* Evaluation using precision, recall, mAP, PR curves, and confusion matrices
* Video-based inference
* False-positive analysis

---

## Project Pipeline

```text
Sonar Video
    │
    ▼
Frame Extraction
    │
    ▼
Grayscale Conversion
    │
    ▼
Normalization
    │
    ▼
Lee Filter
(Speckle Noise Reduction)
    │
    ▼
CLAHE
(Contrast Enhancement)
    │
    ▼
Manual Annotation
(Label Studio)
    │
    ▼
YOLO Dataset
    │
    ├──────────────────────┐
    ▼                      ▼
Model A                 Model B
Sonar Only           Sonar + Top View
    │                      │
    └──────────┬───────────┘
               ▼
          YOLOv8 Training
               │
               ▼
           Evaluation
               │
               ▼
       Comparative Analysis
               │
               ▼
        Video Inference
```

---

## Dataset

The dataset consists of:

* A sonar video sequence from which frames were extracted
* A small set of provided top-view images of boats

Sonar frames were extracted from the video using **OpenCV** and stored as grayscale images.

These frames formed the primary dataset for training and evaluation.

### Dataset Annotation

The processed sonar frames were manually annotated using **Label Studio**.

Bounding boxes were drawn around visible boats, with multiple boats allowed per image.

Annotations were exported in **YOLO format** for compatibility with YOLOv8.

### Dataset Split

The annotated dataset was divided into training and validation sets using a **random split strategy**.

---

# Preprocessing

Because sonar imagery contains significant noise and often has low contrast, a dedicated preprocessing pipeline was applied consistently during both training and inference.

## 1. Grayscale Conversion

Sonar frames were processed as single-channel grayscale images to preserve intensity information associated with sonar reflections.

## 2. Normalization

Pixel values were normalized to the range:

```text
[0, 1]
```

This was done to stabilize numerical computations and support the subsequent filtering process.

## 3. Lee Filter

A **Lee filter** was applied to reduce multiplicative speckle noise commonly found in sonar imagery.

The filter uses local image statistics to selectively smooth homogeneous regions while attempting to preserve important edges and structures.

## 4. CLAHE

**Contrast Limited Adaptive Histogram Equalization (CLAHE)** was applied after denoising.

This enhanced local contrast and improved the visibility of boat structures under uneven illumination conditions.

### Preprocessing Pipeline

```text
Original Sonar Frame
        │
        ▼
Grayscale Conversion
        │
        ▼
Normalization
        │
        ▼
Lee Filter
        │
        ▼
CLAHE
        │
        ▼
Processed Sonar Image
```

The combination of **Lee filtering + CLAHE** significantly improved the visual clarity of boat structures in the sonar frames.

---

# Model Development

## Framework

| Component               | Technology         |
| ----------------------- | ------------------ |
| Programming Language    | Python             |
| Deep Learning Framework | PyTorch            |
| Object Detection        | Ultralytics YOLOv8 |
| Image Processing        | OpenCV             |
| Annotation              | Label Studio       |
| Hardware                | Apple M1 CPU       |

## Why YOLOv8?

YOLOv8 was selected because of its:

* Single-stage detection architecture
* Suitability for real-time inference
* Strong performance on relatively small datasets
* Anchor-free architecture
* Built-in training and evaluation capabilities
* Visualization and inference support

Pretrained YOLOv8 weights were fine-tuned using **transfer learning**.

---

# Experiments

Two different training configurations were evaluated.

## Model A — Sonar Only

Model A was trained exclusively using preprocessed sonar images.

### Training Configuration

| Parameter         | Value                           |
| ----------------- | ------------------------------- |
| Model             | YOLOv8                          |
| Input Size        | 640 × 640                       |
| Epochs            | 20                              |
| Optimizer         | AdamW (auto-selected by YOLOv8) |
| Training Hardware | Apple M1 CPU                    |
| Training Data     | Sonar images                    |

---

## Model B — Sonar + Top-View

Model B was trained using a combined dataset consisting of:

* Preprocessed sonar images
* Top-view optical images

The top-view images were resized to match the model's input resolution.

The purpose of this experiment was to investigate whether incorporating additional optical imagery would improve detection performance.

---

# Evaluation

Both models were evaluated using the YOLOv8 validation pipeline.

The following metrics were considered:

### Precision

Measures how many of the predicted detections were actually boats.

### Recall

Measures how many of the actual boats were successfully detected.

### mAP@0.5

Mean Average Precision using an IoU threshold of 0.5.

### mAP@0.5–0.95

Mean Average Precision evaluated across multiple IoU thresholds.

### Additional Evaluation

The following visual evaluation outputs were also generated:

* Raw confusion matrix
* Normalized confusion matrix
* Precision–Recall curves

---

# Results

The sonar-only model performed better across the evaluated metrics.

| Metric          | Model A: Sonar Only | Model B: Sonar + Top View |
| --------------- | ------------------- | ------------------------- |
| Precision       | Higher              | Lower                     |
| Recall          | Very High           | Moderate                  |
| mAP@0.5         | Higher              | Lower                     |
| mAP@0.5–0.95    | Higher              | Lower                     |
| False Positives | Fewer               | More                      |

## Key Observations

### Sonar-only training performed better

Model A produced more stable and accurate detections on sonar data.

### Additional top-view images increased false positives

Model B detected more regions but also introduced additional false positives.

### Domain mismatch affected performance

The optical top-view images have a substantially different visual domain from sonar imagery. Without explicit domain alignment or feature-level fusion, adding the optical images negatively affected detection reliability.

---

# False Positive Analysis

False positives were more frequent in the **sonar + top-view model**.

Possible contributing factors identified during the experiment include:

* Domain mismatch between sonar and optical imagery
* Background sonar textures being classified as boats
* Lack of feature-level fusion between the two modalities

This suggests that simply combining images from different modalities may not be sufficient to improve detection performance.

A more sophisticated multimodal approach would likely require explicit domain adaptation or feature-level fusion.

---

# Inference

Inference was performed on the original sonar video using both trained models.

The same preprocessing pipeline used during training was applied during inference:

```text
Sonar Frame
    │
    ▼
Grayscale
    │
    ▼
Normalization
    │
    ▼
Lee Filter
    │
    ▼
CLAHE
    │
    ▼
YOLOv8 Detection
```

Two output videos were generated:

* **Model A:** Sonar-only trained model
* **Model B:** Sonar + top-view trained model

Visual inspection showed that **Model A produced more reliable detections with fewer false positives**.

---

# Possible Improvements

Several approaches could be explored to improve the system further.

## 1. Confidence Threshold Tuning

Increasing the detection confidence threshold can reduce false positives by filtering out low-confidence predictions.

The trade-off is that a higher threshold can also reduce recall.

## 2. Temporal Smoothing

Because the input is a video sequence, predictions from consecutive frames could be combined.

Temporal consistency could help suppress transient false detections by retaining detections that persist across multiple frames.

## 3. Sonar-Specific Data Augmentation

Future experiments could investigate sonar-specific augmentations such as:

* Simulated speckle noise
* Intensity variations
* Other sonar-specific image transformations

These techniques may improve robustness across different sonar operating conditions.

## 4. Multimodal Fusion

Rather than directly combining sonar and optical images in the training dataset, future work could investigate:

* Feature-level fusion
* Domain adaptation
* Separate modality-specific encoders
* Cross-modal feature learning

---

# Limitations

The current implementation has several limitations:

* The dataset is relatively small, with few annotated boat instances.
* Limited data may affect model generalization.
* Combining sonar and top-view images introduces a domain gap.
* The multimodal experiment does not use explicit domain adaptation.
* Detection is performed independently on individual frames.
* Temporal information from consecutive frames is not currently used.
* Training was performed on an Apple M1 CPU with a relatively small number of epochs.

---

# Conclusion

This project demonstrates a YOLOv8-based approach for detecting boats in forward-looking sonar imagery.

The preprocessing pipeline combining **Lee filtering and CLAHE** was designed specifically to address the noise and low-contrast characteristics of sonar images.

The experimental comparison showed that the **sonar-only model outperformed the model trained with additional top-view images**, producing higher precision, recall, and mAP while generating fewer false positives.

The results highlight the importance of **task-specific preprocessing and careful dataset construction** when developing object detection systems for specialized imaging domains.

The experiment also demonstrates that adding data from another modality does not necessarily improve performance. Without appropriate **domain alignment or multimodal feature fusion**, the additional optical data introduced false positives and reduced detection reliability.

---

# Tech Stack

```text
Python
PyTorch
Ultralytics YOLOv8
OpenCV
Label Studio
NumPy
```

