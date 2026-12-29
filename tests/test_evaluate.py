import numpy as np
import pytest
from PIL import Image

from trees import evaluate


def test_square_takes_the_centre():
    image = Image.new("RGB", (300, 100), "red")
    image.paste("blue", (100, 0, 200, 100))
    pixels = evaluate.square(image, 50)
    assert pixels.shape == (3, 50, 50)
    inside = pixels[:, 1:-1, 1:-1]  # the border mixes with what is next to it
    assert inside[2].min() == 1 and inside[0].max() == 0


def test_interval_matches_a_known_value():
    # 84.5 % of 200, the coursework's test: worked out by hand with Wilson's formula
    low, high = evaluate.interval(169, 200)
    assert low == pytest.approx(0.788, abs=1e-3)
    assert high == pytest.approx(0.889, abs=1e-3)


def test_report_counts_hits_and_second_guesses():
    truth = np.arange(8)
    values = np.eye(8)
    values[0] = [0.4, 0.6, 0, 0, 0, 0, 0, 0]  # wrong, but the right one comes second
    result = evaluate.report(truth, values)
    assert result["right"] == 7
    assert result["in_first_two"] == 1
    assert result["recall"]["almond"] == 0
    assert result["confusion"][0][1] == 1
