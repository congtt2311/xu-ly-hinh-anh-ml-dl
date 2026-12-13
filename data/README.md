# Super-resolution dataset

The prepared Unsplash image pairs are stored in `data/processed`:

```text
data/processed/
├── train/
│   ├── LR/
│   └── HR/
├── valid/
│   ├── LR/
│   └── HR/
├── test/
│   ├── LR/
│   └── HR/
└── manifest.csv
```

Each LR image is paired with an HR copy bearing the same filename. `manifest.csv`
maps the processed paths to the original filenames. Splits are assigned by
source HR image, so its LR variants stay in the same split.

The current preparation has 3,762 pairs: 3,009 train, 375 validation, and 378
test. No source pairs were missing. `data/raw/image_data.csv` contains the
pairing metadata. The large source-image archive and extracted image folders
are not kept in `data/raw`; restore the `high res` and `low res` folders under
`data/raw/dataset/Image Super Resolution - Unsplash` before recreating the
processed images:

```powershell
python data\scripts\prepare_super_resolution.py
```

The script uses a fixed random seed (`42`) and leaves `data/raw` unchanged.
Processed image files are excluded from Git because of their size.

## GoPro Large deblurring dataset

The GoPro Large archive can be extracted to `data/raw/GOPRO_Large` without
replacing the Unsplash super-resolution data above. Its source layout is:

```text
data/raw/GOPRO_Large/
├── train/<sequence>/
│   ├── blur/
│   ├── blur_gamma/
│   └── sharp/
└── test/<sequence>/
    ├── blur/
    ├── blur_gamma/
    └── sharp/
```

Use the images under `blur` as deblurring inputs and the matching filenames
under `sharp` as targets. `blur_gamma` contains alternate blurry inputs. The
archive contains 2,103 training and 1,111 test frames per image category. Keep
the test sequences out of training and validation; if a validation split is
needed, make it from training sequences.

The raw dataset is excluded from Git by `.gitignore` because it requires about
9.5 GB when extracted. The ZIP archive is not copied into the repository.

Create a small manifest without copying the images:

```powershell
python data\scripts\prepare_gopro.py
```

The script holds out two complete training sequences for validation by default
(seed `42`) and keeps all official test sequences separate. It writes
`data/processed/gopro_manifest.csv`; the Unsplash `manifest.csv` and image
folders remain independent.

Load GoPro batches from the repository root with:

```python
from scripts.gopro_dataset import build_gopro_dataloader

train_loader = build_gopro_dataloader("train", batch_size=1, crop_size=256)
batch = next(iter(train_loader))
blurred, sharp = batch["input"], batch["target"]
```

Validation and test loaders use full-resolution images (set `crop_size=None`
for train to do the same). The images are returned as RGB float tensors in
`[0, 1]`; only training crops are randomized.

Install the project's dependencies, then train NAFNet from scratch:

```powershell
python -m pip install -r requirements.txt
python scripts\train_nafnet.py --epochs 100 --device auto
```

The best checkpoint is saved to `weights/NAFNet-GoPro-width32.pth`. Checkpoint
and result files are excluded from Git. Training can take substantial time and
requires enough memory; use `--batch-size`, `--crop-size`, and `--num-workers`
to fit the available hardware.

The project uses NAFNet for image restoration and Random Forest to classify
blur severity. Train the Random Forest classifier after preparing the manifest:

```powershell
python scripts\train_blur_classifier.py
```

This trains from paired blur/sharp images and saves
`checkpoints/random_forest_blur_classifier.joblib`. Its severity labels are
derived from paired-image MSE using thresholds fitted on the train split.

After training NAFNet and Random Forest, evaluate both on the same GoPro test
images:

```powershell
python scripts\evaluate_deblurring.py --method both
```

The CSV outputs contain PSNR/SSIM for NAFNet and accuracy/Macro-F1 for the
Random Forest classifier. These metrics measure different tasks and should not
be compared as if both methods produced restored images.

## Exploratory data analysis

After creating `gopro_manifest.csv`, run:

```powershell
python data\scripts\eda_gopro.py            # all 3,214 pairs
python data\scripts\eda_gopro.py --limit 20 # quick check: 20 pairs per split
```

For every blur/sharp pair the script computes MSE, PSNR of the blurred input
against its sharp target, the variance of the Laplacian (sharpness) of both
images and the mean luminance. It applies the Random Forest labelling rule
(train-split MSE terciles) to show the blur-severity distribution per split.
Summary CSVs, `eda_report.txt` and plots are written to
`data/processed/eda_gopro` (excluded from Git with the processed data).

The earlier super-resolution EDA script (Unsplash LR/HR dataset) is kept for
reference in `archive/legacy_super_resolution/eda.py`; it does not run on GoPro.
