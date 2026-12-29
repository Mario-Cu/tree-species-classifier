"""Fail if the measured accuracy moved away from the published one.

    python scripts/same_scores.py measured.json published.json

Two things can move it a little. Processors round 8-bit arithmetic in slightly different
ways, and people may delete their photos from iNaturalist. So a point of difference is
allowed, and up to 5 % of the photos may be missing.
"""

import json
import sys
from pathlib import Path

measured, published = (json.loads(Path(p).read_text()) for p in sys.argv[1:3])
for name, result in (("measured", measured), ("published", published)):
    print(f"{name:10}{result['right']} of {result['photos']}: {result['accuracy']:.1%}")
if measured["photos"] < 0.95 * published["photos"]:
    sys.exit("Too many photos are missing.")
if abs(measured["accuracy"] - published["accuracy"]) > 0.01:
    sys.exit("The accuracy is not the published one.")
