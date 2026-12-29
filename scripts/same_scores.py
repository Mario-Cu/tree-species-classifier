"""Fail if the measured accuracy moved away from the published one.

    python scripts/same_scores.py measured.json published.json

Processors round 8-bit arithmetic in slightly different ways, so a few photos near the
border between two species may change sides. One photo in a hundred is allowed.
"""

import json
import sys
from pathlib import Path

measured, published = (json.loads(Path(p).read_text()) for p in sys.argv[1:3])
print(f"measured {measured['right']}, published {published['right']} of {published['photos']}")
if measured["photos"] != published["photos"]:
    sys.exit("The number of photos is not the same. Did a download fail?")
if abs(measured["right"] - published["right"]) > published["photos"] / 100:
    sys.exit("The accuracy is not the published one.")
