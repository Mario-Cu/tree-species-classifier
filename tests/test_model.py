"""These need the training extra: pip install -e '.[train,dev]'"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("h5py")

from trees.model import TreeNet, WithMap, groups  # noqa: E402
from trees.species import KEYS  # noqa: E402


@pytest.fixture(scope="module")
def net() -> TreeNet:
    torch.manual_seed(0)
    return TreeNet().eval()


def test_the_map_adds_up_to_the_score(net):
    pixels = torch.rand(2, 3, 224, 224)
    with torch.no_grad():
        scores, evidence = WithMap(net)(pixels)
        assert evidence.shape == (2, len(KEYS), 7, 7)
        torch.testing.assert_close(scores, net(pixels), atol=1e-4, rtol=1e-4)


def test_every_weight_learns_in_exactly_one_group(net):
    grouped = [id(p) for part in groups(net) for p in part]
    assert sorted(grouped) == sorted(id(p) for p in net.parameters())
