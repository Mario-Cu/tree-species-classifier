"""The eight trees, in the order the network was trained with (alphabetical)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Species:
    key: str
    name: str
    latin: str
    taxa: tuple[int, ...]  # iNaturalist taxon ids; everything below them counts
    anywhere: bool = False  # Europe alone has too few free photos of it


SPECIES = (
    Species("almond", "Almond", "Prunus amygdalus", (69936,), anywhere=True),
    Species("beech", "Beech", "Fagus sylvatica", (54227,)),
    Species("birch", "Birch", "Betula", (49156,)),
    Species("chestnut", "Sweet chestnut", "Castanea sativa", (121763,)),
    Species("elm", "Elm", "Ulmus", (53549,)),
    # The two species planted in Spain, out of some seven hundred.
    Species(
        "eucalyptus", "Eucalyptus", "Eucalyptus globulus, E. camaldulensis", (53398, 64128), True
    ),
    # The deciduous oaks a Spanish speaker calls "roble", not every Quercus.
    Species(
        "oak",
        "Oak",
        "Quercus robur, Q. petraea, Q. pyrenaica",
        (56133, 200942, 125848, 125849, 82980),
    ),
    Species("pine", "Pine", "Pinus", (47561,)),
)
KEYS = tuple(s.key for s in SPECIES)
