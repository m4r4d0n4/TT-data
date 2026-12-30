import pytest

from tt_data.pipeline import analysis, strokes

# far_left, far_right, near_right, near_left of a table seen diagonally
CORNERS = [(0.25, 0.45), (0.45, 0.42), (0.65, 0.52), (0.42, 0.58)]


def rally_bounces():
    """Fourteen bounces alternating ends, as (time, x, y) in table centimetres."""
    return [dict(time=10 + i * 0.5, x=70 + i, y=220 if i % 2 else 50, track=[]) for i in range(14)]


RALLY = dict(start=9, serve=10, end=18, hits=14)


@pytest.mark.parametrize("turns", [1, 3])
def test_table_marked_from_the_wrong_corner_is_straightened(turns):
    good = rally_bounces()
    assert strokes.straighten(CORNERS, good, [RALLY])[0] == CORNERS
    corners, wrong = CORNERS, good
    for _ in range(turns):
        corners = [*corners[1:], corners[0]]
        wrong = [dict(b, x=b["y"] / 274 * 152.5, y=(1 - b["x"] / 152.5) * 274) for b in wrong]
    fixed, bounces = strokes.straighten(corners, wrong, [RALLY])
    assert fixed == CORNERS
    for a, b in zip(good, bounces, strict=True):
        assert (b["x"], b["y"]) == (pytest.approx(a["x"]), pytest.approx(a["y"]))


def ball(*legs):
    """Straight legs (start time, from x, to x) of half a second at 30 fps."""
    return [(t + i / 30, a + (b - a) * i / 15, 0.4) for t, a, b in legs for i in range(16)]


def test_hits_are_reversals_and_know_the_side():
    along = strokes.depth(CORNERS)
    path = ball((10, 0.35, 0.55), (10.6, 0.55, 0.33), (11.2, 0.33, 0.55))
    found = strokes.hits(path, along, dict(start=9.5, end=13))
    assert [h[3] for h in found] == ["far", "near", "far"]
    assert [h[0] for h in found] == pytest.approx([10, 10.55, 11.15], abs=0.04)
    held = [(10 + i / 30, 0.35 + 0.01 * (i % 2), 0.4) for i in range(60)]
    assert not strokes.hits(held, along, dict(start=9.5, end=13))


def test_strokes_too_close_together_are_a_tracking_error():
    def strike(time, side):
        return (time, 0.4, 0.4, side)

    real = [strike(10, "far"), strike(10.6, "near"), strike(11.2, "far")]
    bogus = [strike(10.8, "far"), strike(10.9, "near")]
    assert strokes.plausible(sorted(real + bogus)) == real
    # The serve was only seen when it was about to be returned.
    late = [strike(10.5, "far"), strike(10.6, "near")]
    assert strokes.plausible(late) == [(pytest.approx(10.35), 0.4, 0.4, "far"), late[1]]


def test_the_flight_right_after_the_first_bounce_is_the_serve():
    assert strokes.serving_side([(10.1, 0, 0, "far")], [(10, "far"), (10.4, "near")]) == "far"


def test_unseen_serve_is_worked_out_from_the_return():
    near_return = [(10.6, 0, 0, "near")]
    assert strokes.serving_side(near_return, [(10, "far"), (10.4, "near")]) == "far"
    assert strokes.serving_side(near_return, [(10.3, "near")]) == "far"
    assert strokes.serving_side([], [(10, "far")]) is None


def person(wrist_x):
    """Player seen from behind: their right is on the right of the image."""
    joints = [None] * 17
    joints[5], joints[6] = [0.55, 0.3], [0.61, 0.3]
    joints[11], joints[12] = [0.56, 0.5], [0.6, 0.5]
    joints[10] = [wrist_x, 0.4]
    return joints


@pytest.mark.parametrize(("wrist", "kind"), [(0.72, "forehand"), (0.57, "backhand")])
def test_arm_tells_forehand_from_backhand(wrist, kind):
    joints = person(wrist)
    stroke = dict(
        time=10,
        rally=0,
        side="near",
        serve=False,
        confirmed=False,
        ball=(0.5, 0.4),
        size=0.2,
        seen=True,
    )
    poses = [dict(time=10, people=[joints])]
    (result,) = strokes.classify([dict(stroke, joints=joints)], poses, ["near"], "right")
    assert (result["kind"], result["mine"], result["sure"]) == (kind, True, True)
    (hidden,) = strokes.classify([dict(stroke, joints=None)], poses, ["far"], "right")
    assert (hidden["kind"], hidden["mine"], hidden["sure"]) == (None, False, False)


def test_corrections_replace_each_other_and_follow_the_stroke(tmp_path):
    dest = tmp_path / "analysis.json"
    analysis.save_label(dest, dict(time=5.0, kind="serve", mine=True))
    analysis.save_label(dest, dict(time=5.05, kind="none", mine=True))
    analysis.save_label(dest, dict(time=9.0, kind="backhand", mine=False))
    data = dict(strokes=[dict(time=5.1), dict(time=7), dict(time=9)])
    kinds = [s["label"] and s["label"]["kind"] for s in analysis.labelled(data, dest)]
    assert kinds == ["none", None, "backhand"]
