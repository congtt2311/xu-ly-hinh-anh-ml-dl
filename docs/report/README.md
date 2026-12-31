# HTML Reports

Regenerate the report pages from the repository root:

```powershell
python generate_report.py
```

The reports read results from `results/gopro_test_metrics_summary.csv`. PSNR/SSIM are presented for NAFNet; accuracy/Macro-F1 are presented for Random Forest. The classifier predicts blur severity; it does not restore images.

The evaluation page embeds up to three blurred/sharp image pairs from the GoPro test split as references; these are not NAFNet predictions. If the manifest or source images are missing, the report displays a message instead of a gallery.

Legacy experiment data has been moved to `archive/` to distinguish it from current results in `results/`.
