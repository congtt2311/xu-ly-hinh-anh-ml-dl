# Project images

This directory contains generated NAFNet restoration charts:

- `psnr_comparison.png` and `ssim_comparison.png`: evaluation metric charts
  created by `python scripts\visualize.py` after NAFNet test metrics are available.

Random Forest is a blur-severity classifier and is evaluated with accuracy and
Macro-F1 in the CSV/HTML report, not with PSNR/SSIM charts. When test
predictions are available, `random_forest_confusion_matrix.png` visualizes the
three classes. Per-class precision, recall, F1, and support are saved to
`results/random_forest_classification_report.csv`.

Generate or refresh the report and charts with:

```powershell
python scripts\visualize.py
```

The multi-page HTML report is written to `docs/report`.