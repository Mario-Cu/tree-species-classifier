"""Prepare what the demo reads: the example photos and demo/demo.json.

    python scripts/build_demo.py

The examples come from the test photos, so the network has never seen them.
"""

import io
import json
import urllib.request
from pathlib import Path

from PIL import Image, ImageOps

from trees.data import BUCKET, read
from trees.evaluate import predictor
from trees.species import SPECIES

DEMO = Path("demo")
# Photo id, and where the square starts: left and top (0 to 1 of the photo) and side
# (0 to 1 of its height).
SAMPLES = [
    ("338376264", 0.05, 0.05, 0.75),
    ("235270661", 0.20, 0.14, 0.72),
    ("180050130", 0.30, 0.10, 0.80),
    ("334799293", 0.20, 0.05, 0.85),
    ("136221166", 0.15, 0.05, 0.85),
    ("646676326", 0.15, 0.05, 0.85),
    ("109632460", 0.15, 0.05, 0.85),
    ("188760218", 0.20, 0.05, 0.85),
    ("165312965", 0.15, 0.04, 0.92),
]
NOTES = {"165312965": "The network gets this one wrong."}
LICENSES = {
    "CC-BY": ["CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/"],
    "CC0": ["CC0", "https://creativecommons.org/publicdomain/zero/1.0/"],
}


def photo(row: dict[str, str]) -> Image.Image:
    url = f"{BUCKET}/photos/{row['photo_id']}/large.{row['extension']}"
    with urllib.request.urlopen(url) as response:
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(response.read())))
    clean = Image.new("RGB", image.size)  # pixels only: no location, no camera
    clean.paste(image)
    return ImageOps.fit(clean, (1200, 900) if image.width >= 1024 else (1000, 750))


def main() -> None:
    rows = {row["photo_id"]: row for row in read()}
    folder = DEMO / "photos"
    folder.mkdir(exist_ok=True)
    for old in folder.glob("*.webp"):
        old.unlink()
    samples = []
    for name, *window in SAMPLES:
        row = rows[name]
        if row["split"] != "test":
            raise SystemExit(f"{name} is not a test photo")
        image = photo(row)
        image.save(folder / f"{name}.webp", quality=80, method=6)
        ImageOps.fit(image, (160, 160)).save(folder / f"{name}-small.webp", quality=75, method=6)
        samples.append(
            {
                "id": name,
                "species": row["species"],
                "taxon": row["taxon"],
                "observer": row["observer"],
                "license": LICENSES[row["license"]],
                "window": window,
                "note": NOTES.get(name, ""),
            }
        )
    model = DEMO / "model.onnx"
    score = json.loads(Path("data/scores.json").read_text())
    text = (
        f"It gets {score['accuracy']:.0%} of {score['photos']} photos right, all by people whose "
        f"photos it had never seen. In {score['in_first_two']:.0%} the right tree is among its "
        "first two."
    )
    info = {
        "size": predictor(model)[1],
        "bytes": model.stat().st_size,
        "species": [{"key": s.key, "name": s.name, "latin": s.latin} for s in SPECIES],
        "samples": samples,
        "accuracy": text,
    }
    (DEMO / "demo.json").write_text(json.dumps(info, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
