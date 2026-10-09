import unittest

from sfc_crossings import Curve


# Thin-slab values from the retained, arbitrary-precision Python Hilbert reference.
SLABS = {
    (32, 2): 4294967296,
    (64, 2): 18446744073709551616,
    (32, 3): 22884760902657480536,
    (64, 3): 425317288432201103243230000962322934616,
    (32, 4): 59324030575708011170200056848,
    (64, 4): 4707807575644914960626774810130698174042179072646287594512,
    (32, 5): 180692230123072742505688493341373385248,
    (64, 5): 61514528622770910287362976959190132765923897207666620371009412006769364355616,
    (32, 6): 555164212518820957545521186270764986672544896064,
    (64, 6): 811534501854398672039386145667659355678043816699635434005328724035916880713734464734473753547840,
}


class HighHilbertTests(unittest.TestCase):
    def test_exact_wide_counts(self):
        for (p, d), expected in SLABS.items():
            curve = Curve.hilbert(p, d)
            query = (0,) * (d - 1) + (1,), (1 << p,) * (d - 1) + (2,)
            with self.subTest(p=p, d=d):
                self.assertEqual(curve.count(*query), expected)
                self.assertEqual(curve.endpoint_transitions(*query), expected)
                self.assertEqual(curve.count_many([query]), [expected])


if __name__ == "__main__":
    unittest.main()
