"""The photos: which ones, where they come from and how they are split.

`collect` reads the monthly iNaturalist open data export and writes data/photos.csv.
`download` fetches the photos on that list. Only the list is in the repository.
"""

import csv
import gzip
import hashlib
import io
import random
import time
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path

from trees.species import SPECIES, Species

BUCKET = "https://inaturalist-open-data.s3.amazonaws.com"
PHOTOS = Path("data/photos.csv")
FIELDS = ("photo_id", "extension", "species", "split", "license", "observer", "taxon")

# Photos anyone may reuse and adapt. The more common CC BY-NC is left out on purpose.
LICENSES = ("CC0", "CC-BY")
EUROPE = (34.0, 72.0, -12.0, 40.0)  # south, north, west, east
LIMITS = {"train": 600, "valid": 50, "test": 80}
PER_OBSERVER = 5  # photos of one species by one person


def in_europe(latitude: str, longitude: str) -> bool:
    south, north, west, east = EUROPE
    if not latitude or not longitude:
        return False
    return south < float(latitude) < north and west < float(longitude) < east


def split_of(observer: str) -> str:
    """Everything by one person goes to the same side, so test photos are never
    near copies of training ones: same tree, same light, same camera."""
    x = int(hashlib.sha256(f"trees-{observer}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "train" if x < 0.70 else "valid" if x < 0.82 else "test"


def choose(rows: list[dict[str, str]], seed: int = 1) -> list[dict[str, str]]:
    """Take the same number of photos per species, as far as there are enough.

    They stay in the order they were drawn, so the first 300 are a fair smaller set."""
    rng = random.Random(seed)
    rows = sorted(rows, key=lambda r: int(r["photo_id"]))
    rng.shuffle(rows)
    taken: Counter[tuple[str, str]] = Counter()
    by_person: Counter[tuple[str, str]] = Counter()
    chosen = []
    for row in rows:
        split = split_of(row["observer"])
        person = (row["species"], row["observer"])
        if taken[row["species"], split] < LIMITS[split] and by_person[person] < PER_OBSERVER:
            taken[row["species"], split] += 1
            by_person[person] += 1
            chosen.append({**row, "split": split})
    return sorted(chosen, key=lambda r: (r["species"], r["split"]))


def _table(name: str) -> Iterator[dict[str, str]]:
    with urllib.request.urlopen(f"{BUCKET}/{name}.csv.gz") as response:
        text = io.TextIOWrapper(gzip.GzipFile(fileobj=response), encoding="utf-8")
        yield from csv.DictReader(text, delimiter="\t", quoting=csv.QUOTE_NONE)


def collect(target: Path = PHOTOS) -> None:
    """Slow: reads about 36 GB, without storing them."""
    names: dict[str, tuple[Species, str]] = {}
    for row in _table("taxa"):
        lineage = {int(t) for t in f"{row['ancestry']}/{row['taxon_id']}".split("/") if t}
        for species in SPECIES:
            if lineage & set(species.taxa):
                names[row["taxon_id"]] = (species, row["name"])

    seen: dict[str, tuple[str, str]] = {}
    for row in _table("observations"):
        # "research" means that several people agree on the species.
        if row["taxon_id"] not in names or row["quality_grade"] != "research":
            continue
        species, name = names[row["taxon_id"]]
        if species.anywhere or in_europe(row["latitude"], row["longitude"]):
            seen[row["observation_uuid"]] = (species.key, name)

    logins = {row["observer_id"]: row["login"] for row in _table("observers")}
    rows = []
    for row in _table("photos"):
        found = seen.get(row["observation_uuid"])
        if found and row["license"] in LICENSES and row["position"] == "0":
            rows.append(
                {
                    "photo_id": row["photo_id"],
                    "extension": row["extension"],
                    "species": found[0],
                    "license": row["license"],
                    "observer": logins.get(row["observer_id"], row["observer_id"]),
                    "taxon": found[1],
                }
            )
    write(choose(rows), target)


def write(rows: list[dict[str, str]], target: Path) -> None:
    with target.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read(source: Path = PHOTOS) -> list[dict[str, str]]:
    with source.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def path_of(row: dict[str, str], folder: Path) -> Path:
    return folder / row["split"] / row["species"] / f"{row['photo_id']}.jpg"


def download(folder: Path, only: str | None = None, source: Path = PHOTOS) -> None:
    """Fetch the 500 px version of every photo on the list, or of one side of it."""

    def fetch(row: dict[str, str]) -> str | None:
        path = path_of(row, folder)
        if path.exists():
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"{BUCKET}/photos/{row['photo_id']}/medium.{row['extension']}"
        for wait in (1, 4, 0):
            try:
                with urllib.request.urlopen(url, timeout=30) as response:
                    partial = path.with_suffix(".part")
                    partial.write_bytes(response.read())
                    partial.rename(path)
                return None
            except (OSError, HTTPException) as error:
                problem = f"{url}: {error}"
                time.sleep(wait)
        return problem

    rows = [row for row in read(source) if only in (None, row["split"])]
    with ThreadPoolExecutor(16) as pool:
        failed = [problem for problem in pool.map(fetch, rows) if problem]
    for problem in failed:
        print(problem)
    print(f"{len(rows) - len(failed)} of {len(rows)} photos in {folder}")


def summary(source: Path = PHOTOS) -> str:
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for row in read(source):
        counts[row["species"]][row["split"]] += 1
    lines = [f"{'':12}{'train':>7}{'valid':>7}{'test':>7}"]
    lines += [
        f"{key:12}" + "".join(f"{n[s]:7d}" for s in LIMITS) for key, n in sorted(counts.items())
    ]
    return "\n".join(lines)
