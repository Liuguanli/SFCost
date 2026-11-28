import random
import unittest

from sfc_crossings import Curve
from sfc_crossings import _reference as reference


class StructuralTests(unittest.TestCase):
    def test_prefix_oracle_against_enumeration(self):
        rng = random.Random(403)
        for bits in ((2, 2), (0, 3), (1, 2, 1), (1,) * 6):
            sequence = [axis for axis, p in enumerate(bits) for _ in range(p)]
            for _ in range(5):
                rng.shuffle(sequence)
                curve = Curve.bmc(bits, sequence)
                points = reference.path(curve)
                for _ in range(20):
                    intervals = [sorted(rng.sample(range((1 << p) + 1), 2)) for p in bits]
                    lower, upper = tuple(x[0] for x in intervals), tuple(x[1] for x in intervals)
                    for metric, oracle in (("boundary_intersections", reference.geometric_count),
                                           ("crossings", reference.endpoint_count)):
                        self.assertEqual(reference.structural_count(curve, lower, upper, metric=metric),
                                         oracle(curve, lower, upper, points=points))

    def test_large_precision_against_prefix_oracle(self):
        rng = random.Random(406)
        for d in range(2, 7):
            for p in (31, 32, 63, 64):
                side = 1 << p
                bits = (p,) * d
                sequences = [
                    Curve.z_order(bits), Curve.linear(bits),
                    Curve.bmc(bits, tuple(axis for axis in range(d) for _ in range(p // 2))
                              + tuple(axis for _ in range(p - p // 2) for axis in reversed(range(d)))),
                ]
                queries = [
                    ((0,) * d, (side,) * d),
                    ((0,) * (d - 1) + (1,), (side,) * (d - 1) + (2,)),
                    ((1,) * d, (side - 1,) * d),
                    (tuple(axis + 1 for axis in range(d)), tuple(side - axis - 1 for axis in range(d))),
                ]
                for curve in sequences:
                    for lower, upper in queries:
                        with self.subTest(d=d, p=p, kind=curve.kind, lower=lower, upper=upper):
                            expected = reference.structural_count(curve, lower, upper)
                            self.assertEqual(curve.count(lower, upper), expected)
                            self.assertEqual(
                                curve.boundary_intersections(lower, upper),
                                reference.structural_count(curve, lower, upper, metric="boundary_intersections"),
                            )
                bits = tuple(p - axis for axis in range(d))
                sequence = [axis for axis, width in enumerate(bits) for _ in range(width)]
                rng.shuffle(sequence)
                curve = Curve.bmc(bits, sequence)
                lower = tuple((1 << width) // 3 for width in bits)
                upper = tuple(2 * (1 << width) // 3 for width in bits)
                self.assertEqual(curve.count(lower, upper), reference.structural_count(curve, lower, upper))


if __name__ == "__main__":
    unittest.main()
