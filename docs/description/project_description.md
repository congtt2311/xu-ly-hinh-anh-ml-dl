# PROJECT SPECIFICATION: IMAGE DEBLURRING AND BLUR-SEVERITY CLASSIFICATION

## 1. Project Name

Motion-blurred image restoration using NAFNet and blur-severity classification using Random Forest.

## 2. Problem

Motion blur removes image detail and reduces visibility. This project builds a pipeline consisting of:

- **NAFNet (Deep Learning):** restores blurred RGB images.
- **Random Forest (Machine Learning):** classifies images as mildly, moderately, or severely blurred based on image features.

Random Forest is a supporting classifier; it does not directly deblur images. The two algorithms have different outputs and are evaluated using separate metric groups.

- **Dataset:** GoPro Large. The current manifest contains 3,214 image pairs: 1,923 train, 180 validation, and 1,111 test.
- **Paths:** Images are in `data/raw/GOPRO_Large/`; the manifest is at `data/processed/gopro_manifest.csv`.

## 3. Target Users

- Instructors and students practicing image deblurring, deep learning, and traditional machine learning.
- Users who want to restore a single image or view its estimated blur severity.
- Researchers who want to evaluate models reproducibly on the same GoPro split.

## 4. Input / Output

- **Input:** An RGB image blurred by motion.
- **NAFNet output:** A restored RGB image with the same dimensions as the input.
- **Random Forest output:** Blur severity (`Mild`, `Moderate`, or `Severe`) and prediction confidence.
- **When a sharp reference is available:** The system calculates PSNR/SSIM for NAFNet. Random Forest is evaluated using accuracy and Macro-F1 on labeled data.

## 5. Core Features

- Create a GoPro manifest with train/validation/test splits separated by sequence.
- Train NAFNet on blurred/sharp image pairs.
- Extract image features and train Random Forest to classify blur severity.
- Deblur and classify a single image through `app_test/app.py`.
- Evaluate on the test set, save per-image and summary CSV files, and generate HTML reports.

Main components:

- `scripts/train_nafnet.py`: trains NAFNet.
- `scripts/train_blur_classifier.py`: creates proxy labels from paired-image MSE and trains Random Forest.
- `scripts/evaluate_deblurring.py`: evaluates NAFNet with PSNR/SSIM and Random Forest with accuracy/Macro-F1.
- `src/blur_classifier.py`: extracts features, creates blur-severity labels, and runs Random Forest predictions.
- `models/algorithms/NAFNet.py`: NAFNet inference wrapper.
- `models/algorithms/NAFNetarch.py`: NAFNet architecture, independent of BasicSR.
- `models/algorithms/Random_Forest.py`: Random Forest inference wrapper for a single image.
- `app_test/app.py`: Streamlit interface.
- `src/metrics.py`: image metrics.
- `src/report.py` and `generate_report.py`: generate HTML reports.

## 6. Technology Constraints

- **Language/libraries:** Python, PyTorch, scikit-learn, OpenCV, NumPy, scikit-image, Pillow, and Streamlit.
- **NAFNet checkpoint:** `weights/nafnet-gopro-w32-scratch.pth`, trained by the group from random initialization.
- **Random Forest checkpoint:** `checkpoints/random_forest_blur_classifier.joblib`.
- Random Forest blur labels are proxy labels derived from paired blurred/sharp-image MSE; both classification thresholds are calculated from the training split. Sharp images are not used at prediction time.
- Launch the interface with:

  ```powershell
  streamlit run app_test/app.py
  ```

## 7. Algorithms / Evaluation

### A. Algorithms

1. **NAFNet — image restoration**
   - An encoder-decoder network with NAFBlocks, SimpleGate, SCA, and skip connections.
   - Learns a direct mapping from blurred images to sharp images using PSNRLoss (negative PSNR).

2. **Random Forest — blur-severity classification**
   - Uses brightness, Laplacian variance, and gradient features from the blurred image.
   - Train/validation/test labels are generated from the MSE of paired blurred/sharp images; class thresholds are fitted on the training split only.
   - Outputs one of three levels (`Mild`, `Moderate`, `Severe`); it does not generate a deblurred image.

### B. Evaluation

- **NAFNet:** PSNR, SSIM, and latency on the same test images. Higher PSNR/SSIM is generally better; lower latency is better.
- **Random Forest:** accuracy, Macro-F1, and latency. PSNR/SSIM are not applicable because the classifier does not reconstruct images.
- **Fairness:** Keep the test set separate and report the number of images and device. Do not present legacy experiment CSV results as results for the two current algorithms.

---

## References

1. Chen, L. et al. (2022). *Simple Baselines for Image Restoration*. ECCV 2022. https://arxiv.org/abs/2204.04676
2. Breiman, L. (2001). *Random Forests*. Machine Learning, 45, 5–32.
3. Nah, S., Kim, T. H., & Lee, K. M. (2017). *Deep Multi-scale Convolutional Neural Network for Dynamic Scene Deblurring*. CVPR 2017.
