# Current evaluation outputs

Run `python scripts\evaluate_deblurring.py --method random_forest` to create
the current per-image predictions and summary CSVs here. Random Forest results
include `gopro_test_metrics.csv` and `gopro_test_metrics_summary.csv`.

Run `python scripts\visualize.py` to generate the confusion matrix and
per-class report. NAFNet restoration images and PSNR/SSIM results are produced
only after a NAFNet checkpoint is available.
