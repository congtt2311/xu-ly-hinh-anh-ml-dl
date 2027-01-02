import base64
import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image

from src.report import (
    PREVIOUS_SUMMARY_NAME,
    _dataset_gallery,
    _read_results,
    generate_multipage_report,
)


class DatasetGalleryTests(unittest.TestCase):
    def test_gallery_embeds_paired_test_images(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manifest_path = root / "manifest.csv"
            rows = []
            for index in range(3):
                sequence = f"sequence_{index}"
                blur_path = Path("images") / f"{sequence}_blur.png"
                sharp_path = Path("images") / f"{sequence}_sharp.png"
                (root / blur_path).parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (16, 8), (index * 40, 0, 0)).save(root / blur_path)
                Image.new("RGB", (16, 8), (0, index * 40, 0)).save(root / sharp_path)
                rows.append(
                    {
                        "split": "test",
                        "sequence": sequence,
                        "blur": blur_path.as_posix(),
                        "sharp": sharp_path.as_posix(),
                    }
                )

            with manifest_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)

            with patch("src.report.ROOT", root):
                gallery = _dataset_gallery(manifest_path)

        self.assertEqual(gallery.count("data:image/jpeg;base64,"), 6)
        self.assertIn("sequence_0", gallery)
        self.assertIn("Blurred · input", gallery)
        self.assertIn("Sharp · ground truth", gallery)
        self.assertIn("not NAFNet predictions", gallery)

    def test_gallery_reports_missing_manifest(self) -> None:
        gallery = _dataset_gallery(Path("missing-manifest.csv"))

        self.assertIn("was not generated", gallery)
        self.assertIn("manifest", gallery)

    def test_report_uses_task_specific_metrics_for_both_algorithms(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            results_csv = root / "model_summary.csv"
            results_csv.write_text(
                "model,images,mean_psnr_db,mean_ssim,mean_inference_ms,accuracy,macro_f1\n"
                "nafnet,10,25.12345,0.81234,40.5,,\n"
                "random_forest,10,,,1.25,0.8,0.75\n",
                encoding="utf-8",
            )

            report_index = generate_multipage_report(
                results_csv=results_csv,
                report_directory=root / "report",
                manifest_path=root / "missing_manifest.csv",
                checkpoint_path=root / "missing_checkpoint.pth",
            )
            evaluation_html = (report_index.parent / "04_model_evaluation_report.html").read_text(
                encoding="utf-8"
            )

        self.assertIn("25.1234", evaluation_html)
        self.assertIn("0.8123", evaluation_html)
        self.assertIn("0.8000", evaluation_html)
        self.assertIn("0.7500", evaluation_html)
        self.assertIn("should not be ranked using a shared metric", evaluation_html)

    def test_earlier_nafnet_run_is_shown_beside_the_current_one(self) -> None:
        header = "model,images,mean_psnr_db,mean_ssim,mean_inference_ms\n"
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            results_csv = root / "summary.csv"
            results_csv.write_text(header + "nafnet,10,29.5,0.89,40\n", encoding="utf-8")
            (root / PREVIOUS_SUMMARY_NAME).write_text(
                header + "nafnet,10,27.25,0.82,30\n", encoding="utf-8"
            )
            (root / "gopro_test_input_baseline_summary.csv").write_text(
                "model,images,mean_psnr_db,mean_ssim\nblur_input,10,25.5,0.78\n",
                encoding="utf-8",
            )
            report_index = generate_multipage_report(
                results_csv=results_csv,
                report_directory=root / "report",
                manifest_path=root / "missing_manifest.csv",
                checkpoint_path=root / "missing_checkpoint.pth",
            )
            evaluation_html = (
                report_index.parent / "04_model_evaluation_report.html"
            ).read_text(encoding="utf-8")

        self.assertIn("27.2500", evaluation_html)
        self.assertIn("+2.25 dB", evaluation_html)
        self.assertEqual(evaluation_html.count("NAFNet, earlier run"), 2)

    def test_wiener_summary_is_not_presented_as_a_current_model_result(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            results_csv = root / "old_summary.csv"
            results_csv.write_text(
                "model,images,mean_psnr_db,mean_ssim,mean_inference_ms\n"
                "wiener,1111,21.6580,0.6410,2077.98\n",
                encoding="utf-8",
            )

            report_index = generate_multipage_report(
                results_csv=results_csv,
                report_directory=root / "report",
                manifest_path=root / "missing_manifest.csv",
                checkpoint_path=root / "missing_checkpoint.pth",
            )
            evaluation_html = (report_index.parent / "04_model_evaluation_report.html").read_text(
                encoding="utf-8"
            )

        self.assertIn("No NAFNet or Random Forest results are available", evaluation_html)
        self.assertNotIn("21.6580", evaluation_html)

    def test_missing_summary_is_not_treated_as_results(self) -> None:
        self.assertEqual(_read_results(Path("missing-summary.csv")), [])


if __name__ == "__main__":
    unittest.main()
