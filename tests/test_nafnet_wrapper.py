import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from PIL import Image

from models.algorithms.NAFNet import NAFNetDeblurrer


class NAFNetWrapperTests(unittest.TestCase):
    def test_inference_reads_and_writes_unicode_image_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory) / "ảnh thử"
            input_path = root / "ảnh mờ.png"
            output_path = root / "đầu ra" / "ảnh khử mờ.png"
            pixels = np.arange(7 * 9 * 3, dtype=np.uint8).reshape(7, 9, 3)
            root.mkdir(parents=True)
            Image.fromarray(pixels).save(input_path)

            deblurrer = object.__new__(NAFNetDeblurrer)
            deblurrer.device = torch.device("cpu")
            deblurrer.model = torch.nn.Identity()
            restored = deblurrer.deblur_image(
                str(input_path), str(output_path)
            )

            self.assertTrue(output_path.is_file())
            self.assertEqual(restored.shape, (7, 9, 3))
            self.assertEqual(restored.dtype, np.uint8)
            with Image.open(output_path) as result_image:
                np.testing.assert_array_equal(
                    np.asarray(result_image), pixels
                )


if __name__ == "__main__":
    unittest.main()
