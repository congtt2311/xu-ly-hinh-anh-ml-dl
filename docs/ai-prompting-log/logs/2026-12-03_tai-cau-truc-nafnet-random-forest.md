# Refactor the Project Around NAFNet and Random Forest

> **Reconstructed log entry.** Written after the work, based on Git history (commits containing `Co-authored-by: Copilot`). The prompt restates the intent and is **not verbatim**.

- **Date:** 2026-12-03
- **Participant:** Trương Thành Công
- **AI Tool:** GitHub Copilot
- **Category:** NAFNet / Random Forest / Code Structure
- **Log Type:** Reconstructed

## 1. Objective

The project requires one Deep Learning algorithm and one Machine Learning algorithm. Keep NAFNet (DL), add Random Forest (ML) to classify blur severity, and move Wiener Filter, DeblurGAN, and old code into `archive/`.

## 2. Prompt

```text
Refactor the project to keep only two algorithms: NAFNet for deblurring and Random Forest for blur-severity
classification (light, medium, heavy). Move Wiener Filter, DeblurGAN, and old CIFAR-10 code into archive/.
```

```text
Write src/blur_classifier.py to extract image features (variance of Laplacian, gradient, frequency spectrum, ...)
and scripts/train_blur_classifier.py to train Random Forest. Generate labels automatically from MSE between
blur and sharp images; calculate the three-class thresholds only on the training set to avoid data leakage.
```

```text
Add --method nafnet|random_forest|both to evaluate_deblurring.py, write scripts/visualize.py
to plot the confusion matrix, and update app.py, README, and the algorithm documentation.
```

## 3. AI Response (Summary)

- Created `models/algorithms/Random_Forest.py`, `src/blur_classifier.py`, `scripts/train_blur_classifier.py`, and `scripts/visualize.py`.
- Removed `train.py`, `predict.py`, `src/wiener.py`, `DeblurGAN.py`, and others; stored old results in `archive/`.
- Rewrote `app.py`, README, and `2.Random Forest.md`.

## 4. Applied Results

- Commit: `c1cbb2d` (63 files changed)

## 5. Verification

- [x] Ran `python -m pytest -q`
- [x] Trained Random Forest and checked accuracy/Macro-F1 and the confusion matrix
- [x] Confirmed that the test set was not used to choose thresholds

## 6. Comments

For large changes, prompts should be split into separate parts. The documentation should clearly state that MSE labels are a proxy and not human evaluations.
