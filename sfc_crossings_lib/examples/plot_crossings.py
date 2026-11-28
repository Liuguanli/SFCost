"""Save paired 2D/3D images and exact event data without modifying old results."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sfc_crossings import Curve, backend_info
from sfc_crossings import _reference as reference
from sfc_crossings.plotting import plot_crossings


def examples():
    query2 = (2, 2), (4, 5)
    query3 = (1, 1, 1), (3, 3, 3)
    return [
        ("zc_xy_2d", Curve.z_order((3, 3), (0, 1)), query2),
        ("zc_yx_2d", Curve.z_order((3, 3), (1, 0)), query2),
        ("zc_pass_through_2d", Curve.z_order((3, 3)), ((1, 2), (2, 3))),
        ("bmc_2d", Curve.bmc((3, 3), "XXYXYY"), query2),
        ("linear_2d", Curve.linear((3, 3)), query2),
        ("hilbert_2d", Curve.hilbert(3, 2), query2),
        ("zc_3d", Curve.z_order((2, 2, 2)), query3),
        ("bmc_3d", Curve.bmc((2, 2, 2), "XZYXYZ"), query3),
        ("linear_3d", Curve.linear((2, 2, 2)), query3),
        ("hilbert_3d", Curve.hilbert(2, 3), query3),
    ]


def generate(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for name, curve, (lower, upper) in examples():
        events = reference.crossing_events(curve, lower, upper)
        count = curve.count(lower, upper)
        if count != len(events):
            raise ArithmeticError(f"{name}: native and reference totals differ")
        figure = plot_crossings(curve, lower, upper)
        image = output / f"{name}.png"
        figure.savefig(image, dpi=170)
        plt.close(figure)
        with (output / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("segment", "kind", "parameter", "point", "incident_faces"))
            for event in events:
                writer.writerow((event.segment, event.kind, str(event.parameter),
                                 ";".join(map(str, event.point)), repr(event.faces)))
        records.append({
            "name": name, **curve.configuration(), "lower": lower, "upper": upper,
            "native_count": str(count), "independent_events": str(len(events)),
            "metric": "crossings",
            "crossing_semantics": "endpoint-membership-v1",
            "boundary_intersections": str(curve.boundary_intersections(lower, upper)),
            "excluded_pass_throughs": str(
                (curve.boundary_intersections(lower, upper) - count) // 2
            ),
            "image": image.name, "image_sha256": sha256(image.read_bytes()).hexdigest(),
        })
    report = {
        "backend": backend_info(), "examples": records,
        "source_sha256": {
            "examples/plot_crossings.py": sha256(Path(__file__).read_bytes()).hexdigest(),
            "sfc_crossings/_reference.py": sha256(Path(reference.__file__).read_bytes()).hexdigest(),
            "sfc_crossings/plotting.py": sha256(
                Path(reference.__file__).with_name("plotting.py").read_bytes()
            ).hexdigest(),
        },
    }
    (output / "images.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = generate(args.output)
    print(f"Saved {len(report['examples'])} independently checked images to {args.output}")
