import math

import pytest

from var2fold.mechanism import AM_THRESHOLD, MECHANISMS, SPLICING_THRESHOLD, mechanism_hypothesis

HIGH_SPLICE = SPLICING_THRESHOLD + 0.1


@pytest.mark.parametrize(
    ("am", "splicing", "expected"),
    [
        (0.9, 0.1, "protein"),
        (0.1, HIGH_SPLICE, "splicing"),
        (0.1, -HIGH_SPLICE, "splicing"),  # magnitude counts, not direction
        (0.9, HIGH_SPLICE, "both"),
        (0.1, 0.1, "none"),
        (AM_THRESHOLD, 0.0, "protein"),  # inclusive, as published
        (0.0, SPLICING_THRESHOLD, "none"),  # above the benign 95th percentile, not at it
        # A missing score never counts as a low one.
        (None, 0.1, None),
        (0.1, None, None),
        (None, None, None),
        (math.nan, 0.1, None),
        # ...but the other score can still point to a mechanism.
        (None, HIGH_SPLICE, "splicing"),
        (0.9, None, "protein"),
    ],
)
def test_mechanism_hypothesis(am, splicing, expected):
    assert mechanism_hypothesis(am, splicing) == expected
    assert expected is None or expected in MECHANISMS


def test_thresholds_can_be_overridden():
    assert mechanism_hypothesis(0.4, 0.3, am_threshold=0.3, splicing_threshold=0.2) == "both"
