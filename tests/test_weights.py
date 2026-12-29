"""The converted ImageNet weights against the original network, run with Keras."""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("h5py")

from trees import weights  # noqa: E402

FILE = Path("weights/resnet50_imagenet_keras.h5")
# keras.applications.ResNet50 (Keras 3.16) on the picture of noise below
KERAS = {852: 0.47602, 489: 0.07158, 574: 0.06105, 109: 0.03913}


@pytest.mark.skipif(not FILE.exists(), reason="`trees train` downloads the weights")
def test_same_answer_as_keras():
    noise = np.random.RandomState(0).uniform(0, 255, (2, 224, 224, 3)).astype("float32")[:1]
    pixels = torch.from_numpy(noise).permute(0, 3, 1, 2)
    mean = torch.tensor(weights.MEAN).view(1, 3, 1, 1)
    with torch.no_grad():
        answer = weights.resnet50(FILE).eval()(pixels - mean).softmax(1)[0]
    for k, expected in KERAS.items():
        assert float(answer[k]) == pytest.approx(expected, abs=1e-4)
