"""Draw the outline of a leaf of each species, for the demo.

    python scripts/draw_leaves.py    writes demo/leaves.js

Each outline is a width that changes along a midrib. The midrib is straight except in
the eucalyptus, whose adult leaves are shaped like a sickle.
"""

import json
from math import cos, pi, sin
from pathlib import Path

HEIGHT, BASE, TOP = 140, 118, 8  # the stalk hangs below BASE


def tooth(t: float, count: float) -> float:
    """Saw teeth that point to the tip: slow out, sharp back."""
    x = (t * count) % 1
    return x / 0.8 if x < 0.8 else (1 - x) / 0.2


WIDTHS = {
    # t goes from the stalk (0) to the tip (1); the result is half the width
    "oak": lambda t, s: (
        33 * sin(pi * t**1.35) ** 0.62 * (0.74 + 0.26 * cos(2 * pi * (t * 4.4 - 0.62)))
    ),
    "beech": lambda t, s: 31 * sin(pi * t**0.88) ** 0.8 * (1 + 0.025 * cos(2 * pi * t * 8)),
    "birch": lambda t, s: (
        36 * min(1, t / 0.2) ** 0.7 * max(0, 1 - max(0, t - 0.2) / 0.8) ** 0.85
        + 3.4 * tooth(t, 11) * min(1, 6 * (1 - t)) * min(1, t * 8)
    ),
    "chestnut": lambda t, s: (
        18 * sin(pi * t**0.9) ** 0.7 + 4.5 * tooth(t, 13) * min(1, 5 * (1 - t)) * min(1, t * 6)
    ),
    "elm": lambda t, s: (
        29
        * sin(pi * max(0, (t - (0.07 if s > 0 else 0)) / (1 - (0.07 if s > 0 else 0))) ** 0.8)
        ** 0.75
        + 3.2 * tooth(t, 15) * min(1, 5 * (1 - t)) * min(1, t * 8)
    ),
    "almond": lambda t, s: 13 * sin(pi * t**0.8) ** 0.85,
    "eucalyptus": lambda t, s: 11 * sin(pi * t**0.7) ** 0.9,
}


def leaf(name: str) -> dict[str, str]:
    width = WIDTHS[name]
    bend = 30 if name == "eucalyptus" else 0

    def midrib(t: float) -> tuple[float, float]:
        return 50 + bend * (sin(pi * t) - 0.55), BASE - (BASE - TOP) * t

    def edge(t: float, side: int) -> tuple[float, float]:
        x, y = midrib(t)
        return x + side * max(0, width(t, side)), y

    steps = [i / 160 for i in range(161)]
    points = [edge(t, -1) for t in steps] + [edge(t, 1) for t in reversed(steps)]
    outline = "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in points) + "Z"

    rib = [midrib(i / 20 * 0.97) for i in range(21)]
    veins = [f"M{rib[0][0]:.1f} {HEIGHT - 4}L" + "L".join(f"{x:.1f} {y:.1f}" for x, y in rib)]
    count = {"oak": 4, "beech": 7, "birch": 5, "chestnut": 9, "elm": 8}.get(name, 6)
    for i in range(count):
        t = 0.1 + 0.68 * i / count
        x, y = midrib(t)
        for side in (-1, 1):
            u = min(0.97, t + 0.14)
            ex, ey = edge(u, side)
            veins.append(f"M{x:.1f} {y:.1f}L{x + (ex - x) * 0.82:.1f} {ey:.1f}")
    return {"outline": outline, "veins": "".join(veins)}


def pine() -> dict[str, str]:
    """A twig with its needles, as thin closed shapes."""
    shapes = ["M48.6 136L48.6 30L51.4 30L51.4 136Z"]
    for i in range(15):
        y = 116 - i * 6.2
        for side in (-1, 1):
            angle = 0.62 + 0.035 * i
            length = 43 - 0.9 * i
            dx, dy = side * length * cos(angle), -length * sin(angle)
            nx, ny = 1.25 * sin(angle), side * 1.25 * cos(angle)
            shapes.append(
                f"M{50 - nx:.1f} {y - ny:.1f}L{50 + dx:.1f} {y + dy:.1f}"
                f"L{50 + nx:.1f} {y + ny:.1f}Z"
            )
    for dx, top in ((-9, 10), (0, 4), (9, 10)):
        shapes.append(f"M48.8 34L{50 + dx} {top}L51.2 34Z")
    return {"outline": "".join(shapes), "veins": ""}


leaves = {name: leaf(name) for name in WIDTHS} | {"pine": pine()}
Path("demo/leaves.js").write_text(
    "// Made by scripts/draw_leaves.py\nexport const LEAVES = "
    + json.dumps(dict(sorted(leaves.items())), indent=1)
    + ";\n"
)
