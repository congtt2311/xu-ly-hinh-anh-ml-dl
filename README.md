# GoPro Motion Deblurring and Blur Classification

This project uses **NAFNet** to restore motion-blurred images and **Random Forest** to classify blur severity (mild, moderate, or severe). Random Forest is a classifier only; it does not replace NAFNet's deblurring step.

## 1. Dataset

Extract GoPro Large to `data/raw/GOPRO_Large/`. The project manifest contains 3,214 blurred/sharp image pairs:

| Split | Number of pairs |
|---|---:|
| Train | 1,923 |
| Validation | 180 |
| Test | 1,111 |

Create or update the manifest:

```powershell
python data\scripts\prepare_gopro.py
```

The test set is kept separate and is not used for training.

## 2. Algorithms and evaluation

- **NAFNet (Deep Learning):** restores images; evaluated using PSNR, SSIM, and inference time.
- **Random Forest (Machine Learning):** classifies three blur-severity levels from image features; evaluated using accuracy, Macro-F1, and inference time.

Random Forest labels are generated automatically from the MSE of each blurred/sharp pair. Classification thresholds are calculated from the training split; these are proxy labels, not subjective human assessments.

## 3. Project structure

```text
.
├── app_test/app.py              # Streamlit app
├── config.py
├── generate_report.py
├── requirements.txt
├── data/
│   ├── raw/GOPRO_Large/           # Original dataset; not committed to Git
│   ├── processed/                 # Manifests
│   └── scripts/                   # Data preparation and EDA
├── docs/
│   ├── ai-prompting-log/          # AI usage logs (prompts, results, verification)
│   ├── description/               # Specifications, design, and algorithm docs
│   ├── images/                    # Charts and confusion matrices
│   └── report/                    # HTML reports
├── models/
│   └── algorithms/                # NAFNet, Random Forest, and NAFNet architecture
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
├── tests/
├── checkpoints/                   # Random Forest checkpoint
├── weights/                       # NAFNet checkpoints
├── results/                       # Current results, generated at runtime
└── archive/                       # Legacy projects and experiment results
```

## 4. Installation

```powershell
python -m pip install -r requirements.txt
```

NAFNet is bundled with the project source code and does not require BasicSR. Install a PyTorch version compatible with your Python version and CPU/GPU.

## 5. Training

```powershell
python scripts\train_nafnet.py --epochs 50 --device auto
python scripts\train_blur_classifier.py
```

NAFNet training uses up to 4 CPU threads by default; adjust this with `--num-threads`. Images are cropped before conversion to float tensors to reduce preprocessing memory use. The default is 50 epochs with the model size unchanged. CPU training may still take several days.

Default checkpoints:

- NAFNet: `weights/NAFNet-GoPro-width32.pth`
- Random Forest: `checkpoints/random_forest_blur_classifier.joblib`

## 6. Evaluation and demo

Evaluate both algorithms on the same test set:

```powershell
python scripts\evaluate_deblurring.py --method both
```

The baseline (PSNR/SSIM of the unprocessed blurred image against its sharp target) is stored in `results/gopro_test_input_baseline_summary.csv` and is used to check whether NAFNet actually improves image quality.

Select one algorithm with `--method nafnet` or `--method random_forest`. Generate a three-image demo gallery:

```powershell
python scripts\evaluate_deblurring.py --method both --demo --limit 3
```

Results are saved to `results/gopro_test_metrics.csv` and `results/gopro_test_metrics_summary.csv`. PSNR/SSIM apply only to NAFNet; accuracy/Macro-F1 apply only to Random Forest.

Generate a confusion matrix and per-class report:

```powershell
python scripts\visualize.py
```

Run the Streamlit app:

```powershell
streamlit run app_test\app.py
```

## 7. Reports

Regenerate the HTML reports:

```powershell
python generate_report.py
```

Open `docs/report/index.html`. The reports show results for NAFNet and Random Forest only. Legacy data is stored separately in `archive/`.

## 8. Tests

Run the complete test suite from the repository root:

```powershell
python -m pytest -q
```

Do not run individual `.py` files in `src/`, `models/`, or `tests/` as standalone programs. These are modules imported by the main programs; tests must be run through `pytest`.
