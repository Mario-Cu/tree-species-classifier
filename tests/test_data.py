from collections import Counter

from trees import data
from trees.species import KEYS, SPECIES


def rows(count: int, people: int, species: str = "oak") -> list[dict[str, str]]:
    return [
        {"photo_id": str(i), "extension": "jpg", "species": species, "license": "CC0",
         "observer": f"person{i % people}", "taxon": "Quercus robur"}
        for i in range(count)
    ]  # fmt: skip


def test_one_person_is_never_on_two_sides():
    sides: dict[str, set[str]] = {}
    for row in data.read():
        sides.setdefault(row["observer"], set()).add(row["split"])
    assert all(len(s) == 1 for s in sides.values())


def test_the_list_is_what_the_readme_says():
    chosen = data.read()
    assert {r["species"] for r in chosen} == set(KEYS)
    assert {r["license"] for r in chosen} <= set(data.LICENSES)
    assert len({r["photo_id"] for r in chosen}) == len(chosen)
    assert all(r["split"] == data.split_of(r["observer"]) for r in chosen)


def test_nobody_dominates_a_species():
    by_person = Counter((r["species"], r["observer"]) for r in data.read())
    assert max(by_person.values()) <= data.PER_OBSERVER


def test_choose_respects_the_limits_and_repeats_itself():
    many = rows(6000, people=2000)
    first = data.choose(many)
    counts = Counter(r["split"] for r in first)
    assert counts == data.LIMITS
    assert first == data.choose(list(reversed(many)))


def test_species_do_not_share_taxa():
    taxa = [t for s in SPECIES for t in s.taxa]
    assert len(taxa) == len(set(taxa))
    assert list(KEYS) == sorted(KEYS)
