import numpy as np
import pytest
from pydantic import ValidationError

from tt_data.models import FindPlayerRequest
from tt_data.pipeline.player_finder import build_model, signature_from_box


def test_identical_kit_different_head_and_shoes():
    box = (0, 0, 40, 100)
    player = np.full((100, 40, 3), 30, dtype=np.uint8)
    player[17:60] = (20, 140, 50)
    other = player.copy()
    other[:15] = (155, 175, 190)
    other[86:] = (0, 230, 230)
    model = build_model([(player, box)], None, [(other, box)])
    assert model.score(signature_from_box(player, box), (0.1, 0.2)) > 0.8
    for center in ((0.1, 0.2), (0.9, 0.8)):
        assert model.score(signature_from_box(other, box), center) < 0.3
    ambiguous = build_model([(player, box)], None, [(player, box)])
    assert ambiguous.score(signature_from_box(player, box)) < 0.5


def test_negative_references_require_a_positive():
    mark = dict(reference_time_sec=1, bbox=dict(x1=0.1, y1=0.2, x2=0.5, y2=0.8))
    other = dict(**mark, excluded=True)
    with pytest.raises(ValidationError, match="Marca al menos"):
        FindPlayerRequest(references=[other])
    req = FindPlayerRequest(references=[other, mark])
    assert [r.excluded for r in req.references] == [True, False]
