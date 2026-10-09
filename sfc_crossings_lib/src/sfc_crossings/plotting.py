"""Optional Matplotlib views of independently located crossing events."""

from collections import Counter

from . import _reference


def plot_crossings(curve, lower, upper, *, max_cells=_reference.DEFAULT_MAX_CELLS, ax=None):
    if curve.dimensions not in (2, 3):
        raise ValueError("crossing images support only 2D and 3D")
    lower, upper = _reference.validate_query(curve, lower, upper)
    points = _reference.path(curve, max_cells)
    events = _reference.crossing_events(curve, lower, upper, points=points)
    count = curve.count(lower, upper)
    if len(events) != count:
        raise ArithmeticError(f"native count {count} differs from {len(events)} independent events")

    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    if ax is None:
        fig = plt.figure(figsize=(7.6, 6.6))
        ax = fig.add_subplot(111, projection="3d" if curve.dimensions == 3 else None)
    else:
        fig = ax.figure
        if (getattr(ax, "name", "") == "3d") != (curve.dimensions == 3):
            raise ValueError("axes dimensionality must match the curve")
    centers = [tuple(coordinate + 0.5 for coordinate in point) for point in points]
    ax.plot(*zip(*centers), color="#697586", alpha=0.65, linewidth=0.8,
            marker=".", markersize=2, label="Full cell-center path")
    if curve.dimensions == 2:
        ax.add_patch(Rectangle(lower, upper[0] - lower[0], upper[1] - lower[1],
                               fill=False, edgecolor="#1e293b", linewidth=1.8, label="Query boundary"))
        ax.set_aspect("equal", adjustable="box")
    else:
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        faces = []
        for normal in range(3):
            tangents = [axis for axis in range(3) if axis != normal]
            for boundary in (lower[normal], upper[normal]):
                face = []
                for a, b in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    point = [boundary] * 3
                    point[tangents[0]] = (lower, upper)[a][tangents[0]]
                    point[tangents[1]] = (lower, upper)[b][tangents[1]]
                    face.append(point)
                faces.append(face)
        ax.add_collection3d(Poly3DCollection(
            faces, facecolor="#b8c8d9", edgecolor="#334155", alpha=0.12, linewidth=0.8,
        ))
        ax.set_box_aspect(tuple(1 << bits for bits in curve.bits))
        ax.view_init(elev=24, azim=-58)
    for kind, marker, color in (("entry", "o", "#007f73"), ("exit", "x", "#c13678")):
        selected = [tuple(float(value) for value in event.point) for event in events if event.kind == kind]
        if selected:
            ax.scatter(*zip(*selected), marker=marker, color=color, s=46, linewidths=1.5,
                       label=f"{kind.capitalize()} ({len(selected)})", zorder=6,
                       **({"depthshade": False} if curve.dimensions == 3 else {}))
    for point, multiplicity in Counter(event.point for event in events).items():
        if multiplicity > 1:
            ax.text(*(float(value) for value in point), f" x{multiplicity}", fontsize=8, zorder=7)
    for axis, label in enumerate(("x", "y", "z")[:curve.dimensions]):
        getattr(ax, f"set_{label}lim")(0, 1 << curve.bits[axis])
        getattr(ax, f"set_{label}label")(label)
    sequence = "".join("XYZUVW"[axis] for axis in curve.sequence)
    description = f"MSB sequence {sequence}" if sequence else (
        f"permutation={curve.permutation}, flips={curve.flips}"
    )
    ax.set_title(
        f"{curve.kind.upper()} | {curve.dimensions}D | bits={curve.bits}\n"
        f"{description}\n"
        f"Boundary crossings: C={count}, independent events={len(events)}",
        fontsize=10,
    )
    ax.legend(loc="upper left", fontsize=8)
    fig.text(0.5, 0.02, f"lower={lower}, upper={upper} | pass-through=2, tangent=0",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig
