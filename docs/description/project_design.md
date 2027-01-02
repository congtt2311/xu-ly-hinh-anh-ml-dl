# PROJECT DESIGN — IMAGE DEBLURRING AND BLUR-SEVERITY CLASSIFICATION

## PRACTICAL PROJECT IN IMAGE PROCESSING, MACHINE LEARNING, AND DEEP LEARNING

---

### 1. WHAT — WHAT DOES THE PROJECT DO?

- **Task:** Restore sharp images from motion-blurred inputs and classify the blur severity of each input.
- **Input:** A blurred RGB image; its corresponding sharp image is used only for training and evaluation.
- **Output:**
  - NAFNet generates a deblurred image.
  - Random Forest predicts mild/moderate/severe blur and confidence; it does not produce a deblurred image.
- **Dataset:** GoPro Large. The manifest contains 1,923 training pairs, 180 validation pairs, and 1,111 test pairs. Sequences are separated across splits.
- **Scope:** Training, evaluation, a Streamlit demo, and HTML reports. Production service deployment and real-time video processing are out of scope.

### 2. WHY — WHY THIS APPROACH?

- GoPro provides aligned blurred/sharp image pairs for NAFNet training and for generating proxy labels for the classifier.
- NAFNet is a Deep Learning model that directly addresses image reconstruction.
- Random Forest adds a traditional Machine Learning component that estimates blur severity from interpretable image features.
- Blur-severity labels are derived from the MSE of each blurred/sharp pair, with thresholds calculated from the training set. They are proxy labels, not human assessments.
- PSNR/SSIM measure NAFNet image quality; accuracy/Macro-F1 measure Random Forest classification quality. These metrics are not combined to rank the two algorithms.

### 3. WHICH / WHEN / WHERE — WHAT IS USED, IN WHAT ORDER, AND WHERE?

#### WHICH — Tools, algorithms, and criteria

| Component | Choice | Role |
|---|---|---|
| Language | Python | Data pipeline, training, and evaluation |
| Deblurring network | NAFNet/PyTorch (architecture code included in the project) | Generates restored images |
| Classifier | Random Forest via scikit-learn | Classifies blur severity from image features |
| Image I/O | Pillow, OpenCV, NumPy | Loads image pairs, extracts features, and saves results |
| NAFNet metrics | PSNR, SSIM, latency | Measures restoration quality and speed |
| Random Forest metrics | Accuracy, Macro-F1, latency | Measures classification quality and speed |
| Demo/reports | Streamlit, HTML | Demonstrates and presents results |

#### WHEN — Project stages

1. Create the GoPro manifest and verify that splits are separated by sequence.
2. Train NAFNet on blurred/sharp pairs; select a checkpoint based on validation PSNR.
3. Calculate paired-image MSE on the training set, derive two quantile thresholds, extract image features, and train Random Forest.
4. Evaluate NAFNet and Random Forest separately using their respective metric groups on the test split.
5. Generate a demo gallery and HTML reports.

#### WHERE — Source-code structure

```text
.
├── config.py
├── data/
│   ├── raw/GOPRO_Large/
│   ├── processed/gopro_manifest.csv
│   └── scripts/                    # Data preparation and EDA
├── docs/
│   ├── description/algorithms/     # NAFNet.md and Random Forest.md
│   └── report/                     # HTML reports
├── models/algorithms/
│   ├── NAFNetarch.py               # NAFNet architecture
│   ├── NAFNet.py                   # NAFNet inference wrapper
│   └── Random_Forest.py            # Single-image inference wrapper
├── scripts/
│   ├── gopro_dataset.py
│   ├── train_nafnet.py
│   ├── train_blur_classifier.py
│   ├── evaluate_deblurring.py
│   └── visualize.py
├── src/
│   ├── blur_classifier.py
│   ├── metrics.py
│   └── report.py
├── checkpoints/                    # Random Forest checkpoint
├── weights/                        # NAFNet checkpoint
├── results/                        # Current results, generated at runtime
├── archive/                        # Legacy projects and experiment results
└── app_test/
    └── app.py                       # Streamlit demo interface
```

### 4. HOW — PROCESS FLOW

#### Step 1: Prepare the data

- Read GoPro Large from `data/raw/GOPRO_Large/`.
- Create `data/processed/gopro_manifest.csv`, pair blurred/sharp images, and maintain train/validation/test splits.

#### Step 2: Train NAFNet

- Read RGB images, normalize to `[0, 1]`, and apply the same random crop, flips, and 90° rotation to both images of a pair.
- Train from random initialization for 208 epochs (100,048 steps, batch size 4) with PSNRLoss, AdamW, and one cosine learning-rate schedule from 3e-4 to 1e-7.
- Save the checkpoint with the best validation PSNR to `weights/nafnet-gopro-w32-scratch.pth`.

#### Step 3: Train Random Forest

- Extract brightness, Laplacian, and gradient features from blurred images.
- Use training-set blurred/sharp MSE to create three proxy labels; fit thresholds on the training split only.
- Train 300 decision trees and save the model to `checkpoints/random_forest_blur_classifier.joblib`.

#### Step 4: Evaluate

- NAFNet: PSNR, SSIM, and latency on test images.
- Random Forest: MSE-derived reference labels, accuracy, Macro-F1, and latency on test images.
- Per-image and aggregate results are written to `results/gopro_test_metrics.csv` and `results/gopro_test_metrics_summary.csv`.
- Charts and the confusion matrix are generated with `python scripts\visualize.py`.

#### Step 5: Demo and reports

- `app_test/app.py` accepts a blurred image and displays the NAFNet output and, if an RF checkpoint is available, the predicted blur severity.
- `generate_report.py` generates HTML pages and displays only metrics relevant to each algorithm.

### 5. HOW TO RUN

Run these commands from the repository root:

```powershell
# Create the GoPro manifest
python data\scripts\prepare_gopro.py

# Train NAFNet
python scripts\train_nafnet.py --device auto --num-workers 2

# Train Random Forest
python scripts\train_blur_classifier.py

# Evaluate both algorithms on the test set
python scripts\evaluate_deblurring.py --method both

# Generate a small demo
python scripts\evaluate_deblurring.py --method both --demo --limit 3

# Generate HTML reports or run the interface
python generate_report.py
streamlit run app_test/app.py
```

NAFNet requires a checkpoint for deblurring; Random Forest requires a separate checkpoint for classification. Either algorithm can be selected with `--method nafnet` or `--method random_forest`.

### References

1. Nah, S., Kim, T. H., & Lee, K. M. (2017). “Deep Multi-scale Convolutional Neural Network for Dynamic Scene Deblurring,” CVPR 2017.
2. Chen, L. et al. (2022). “Simple Baselines for Image Restoration,” ECCV 2022. https://arxiv.org/abs/2204.04676
3. Breiman, L. (2001). “Random Forests,” *Machine Learning*, 45, 5–32.
