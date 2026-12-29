"""Accuracy with its uncertainty, on photos of people the network has never seen."""

from collections.abc import Callable, Iterator
from math import sqrt
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

from trees.species import KEYS

Predict = Callable[[np.ndarray], np.ndarray]  # pixels (n, 3, size, size) -> scores (n, 8)


def square(image: Image.Image, size: int) -> np.ndarray:
    """The centre square of a photo, as the network wants it."""
    photo = ImageOps.exif_transpose(image).convert("RGB")
    photo = ImageOps.fit(photo, (size, size), Image.Resampling.BILINEAR)
    return np.asarray(photo, np.float32).transpose(2, 0, 1) / 255


def predictor(path: Path) -> tuple[Predict, int]:
    """The exported network, and the size of picture it wants."""
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])

    def predict(pixels: np.ndarray) -> np.ndarray:
        return np.concatenate([session.run(["scores"], {"pixels": p[None]})[0] for p in pixels])

    return predict, session.get_inputs()[0].shape[2]


def photos(folder: Path) -> tuple[list[Path], np.ndarray]:
    files = [p for key in KEYS for p in sorted((folder / key).glob("*.jpg"))]
    return files, np.array([KEYS.index(p.parent.name) for p in files])


def scores(predict: Predict, files: list[Path], size: int, batch: int = 16) -> np.ndarray:
    def batches() -> Iterator[np.ndarray]:
        for i in range(0, len(files), batch):
            yield predict(np.stack([square(Image.open(p), size) for p in files[i : i + batch]]))

    return np.concatenate(list(batches()))


def interval(hits: int, total: int) -> tuple[float, float]:
    """Wilson 95 % interval for a proportion."""
    z, p = 1.96, hits / total
    centre = p + z * z / (2 * total)
    margin = z * sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return (centre - margin) / (1 + z * z / total), (centre + margin) / (1 + z * z / total)


def confusion(truth: np.ndarray, guess: np.ndarray) -> np.ndarray:
    table = np.zeros((len(KEYS), len(KEYS)), int)
    np.add.at(table, (truth, guess), 1)
    return table


def report(truth: np.ndarray, values: np.ndarray) -> dict[str, Any]:
    guess = values.argmax(1)
    hits = int((guess == truth).sum())
    low, high = interval(hits, len(truth))
    in_two = (np.argsort(-values, 1)[:, :2] == truth[:, None]).any(1).mean()
    table = confusion(truth, guess)
    return {
        "photos": len(truth),
        "right": hits,
        "accuracy": round(hits / len(truth), 4),
        "interval_95": [round(low, 4), round(high, 4)],
        "in_first_two": round(float(in_two), 4),
        "recall": {k: round(float(table[i, i] / table[i].sum()), 4) for i, k in enumerate(KEYS)},
        "confusion": table.tolist(),
    }


def by_species(result: dict[str, Any]) -> str:
    """One line per species: how many right, and what it is mistaken for."""
    lines = []
    for i, row in enumerate(result["confusion"]):
        others = sorted(((n, KEYS[j]) for j, n in enumerate(row) if j != i and n), reverse=True)
        mistakes = ", ".join(f"{key} {n}" for n, key in others[:3])
        lines.append(f"{KEYS[i]:12}{row[i]:4} of {sum(row):3}   {mistakes}")
    return "\n".join(lines)
