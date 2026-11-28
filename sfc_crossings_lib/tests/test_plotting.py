from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sfc_crossings import Curve
from sfc_crossings import _reference as reference
from sfc_crossings.plotting import plot_crossings


class PlottingTests(unittest.TestCase):
    def test_images_show_matching_native_and_reference_counts(self):
        for curve, query in (
            (Curve.linear((3, 3)), ((2, 2), (4, 5))),
            (Curve.bmc((2, 2, 2), "XZYXYZ"), ((1, 1, 1), (3, 3, 3))),
            (Curve.hilbert(2, 3), ((1, 1, 1), (3, 3, 3))),
        ):
            count = curve.count(*query)
            fig = plot_crossings(curve, *query)
            self.assertIn(f"C={count}, independent events={count}", fig.axes[0].get_title())
            self.assertIn("outside-to-outside=0", fig.texts[0].get_text())
            self.assertEqual(count, reference.endpoint_count(curve, *query))
            markers = sum(len(collection.get_offsets()) for collection in fig.axes[0].collections
                          if hasattr(collection, "get_offsets") and collection.get_label().startswith(("Entry", "Exit")))
            self.assertEqual(markers, count)
            with tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "crossings.png"
                fig.savefig(output)
                self.assertGreater(output.stat().st_size, 10000)
                self.assertEqual(output.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            plt.close(fig)

    def test_refuses_large_paths_or_count_mismatches(self):
        with self.assertRaisesRegex(ValueError, "max_cells"):
            plot_crossings(Curve.z_order((64, 64)), (0, 0), (1, 1))
        with self.assertRaisesRegex(ValueError, "2D and 3D"):
            plot_crossings(Curve.hilbert(2, 4), (0,) * 4, (1,) * 4)
        with patch.object(Curve, "count", return_value=999), self.assertRaises(ArithmeticError):
            plot_crossings(Curve.linear((2, 2)), (1, 1), (3, 3))


if __name__ == "__main__":
    unittest.main()
