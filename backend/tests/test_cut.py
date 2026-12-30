import pytest

from tt_data.pipeline import analysis, cut, report

# A table seen from the side: its far end on the right. One centimetre is 0.0025 of the height.
CORNERS = ((0.7, 0.5), (0.7, 0.6), (0.3, 0.6), (0.3, 0.5))
CM = 0.0025


def bounce(time, x, y):
    return dict(time=time, x=x, y=y, track=[[0, 0]] * 3)


def seen(time, x, y):
    return dict(time=time, track=[[x, y]] * 3)


def thrown(end, high=40, x=0.28):
    """The ball going up and down on the spot until ``end``."""
    count = 18
    middle = count / 60
    return [
        seen(end - 0.6 + i / 30, x, 0.55 - CM * (high - 490 * (i / 30 - middle) ** 2))
        for i in range(count + 1)
    ]


def flight(start, away, length=0.4):
    """The ball from one end to the other."""
    return [
        seen(start + i * length / 12, 0.3 + 0.4 * (i / 12 if away else 1 - i / 12), 0.5)
        for i in range(1, 12)
    ]


def point(serve):
    """A throw and four bounces, one at each end."""
    marks = [(0, 250), (0.4, 60), (1.1, 220), (1.8, 40)]
    trail = thrown(serve - 0.15) + flight(serve, True)
    trail += flight(serve + 0.7, False) + flight(serve + 1.4, True)
    return [bounce(serve + t, 76, y) for t, y in marks], trail


def given_back(time):
    """A ball sent to whoever has to serve."""
    return [bounce(time, 76, 60), bounce(time + 0.9, 76, 200)], flight(time - 0.2, False, 1.2)


def score(time, left, right, kind="point"):
    return dict(time=time, left=left, right=right, kind=kind)


def cut_all(pieces, scores):
    bounces = [b for found, _ in pieces for b in found]
    trail = sorted((p for _, found in pieces for p in found), key=lambda p: p["time"])
    data = dict(bounces=bounces, trail=trail, scores=scores)
    return data | analysis.recut(data, CORNERS)


def counted(data):
    return [round(r["serve"]) for i, r in enumerate(data["rallies"]) if i not in data["doubts"]]


def test_a_throw_goes_up_and_down_on_the_spot():
    ball = [(p["time"], *p["track"][1]) for p in thrown(10) + flight(10.3, True)]
    ((start, end, high),) = cut.throws(ball, CM)
    assert start == pytest.approx(9.4, abs=0.1) and end == pytest.approx(10, abs=0.1)
    assert 35 < high < 50


def test_the_clip_starts_before_the_throw():
    data = cut_all([point(20)], [])
    (rally,) = data["rallies"]
    assert rally["start"] < 19.25 and rally["serve"] == 20 and rally["end"] >= 22.8


def test_a_serve_that_nobody_returns_is_a_point():
    ace = [bounce(30, 76, 60)], thrown(29.7) + flight(29.7, True)
    scores = [score(0, 0, 0, "initial"), score(26, 1, 0), score(35, 2, 0), score(45, 3, 0)]
    data = cut_all([point(20), ace, point(40)], scores)
    assert counted(data) == [20, 30, 40]


def test_the_board_leaves_out_what_is_not_a_point():
    pieces = [point(20), given_back(26), point(32), given_back(38), point(44)]
    scores = [score(0, 0, 0, "initial"), score(25, 1, 0), score(37, 1, 1), score(49, 1, 2)]
    data = cut_all(pieces, scores)
    assert counted(data) == [20, 32, 44]
    assert report.board_winners(data["rallies"], scores)[0] == "left"
    results = report.outcomes(
        data | dict(sides=["near"] * len(data["rallies"])), dict(left="near", winners=[])
    )
    assert [w for w, _ in results if w != "none"] == ["me", "rival", "rival"]


def test_the_warm_up_does_not_count_but_the_first_point_does():
    pieces = [point(t) for t in (10, 20, 30, 60, 72)]
    scores = [score(0, 0, 0, "initial"), score(65, 0, 1), score(77, 0, 2)]
    assert counted(cut_all(pieces, scores)) == [60, 72]


def test_points_played_before_the_board_could_be_read():
    pieces = [point(t) for t in (10, 20, 30, 42)]
    scores = [score(35, 2, 1, "initial"), score(47, 2, 2)]
    data = cut_all(pieces, scores)
    assert counted(data) == [10, 20, 30, 42]
    assert [r.get("pair") for r in data["rallies"]] == [[35, 2, 1]] * 3 + [None]


def test_who_won_when_both_scored_comes_from_the_ball():
    rallies = [dict(serve=t, end=t + 3, pair=[30, 1, 1]) for t in (10, 20)]
    data = dict(rallies=rallies, sides=["near"] * 2, scores=[])
    costs = [dict(near=9.0, far=50.0), dict(near=30.0, far=12.0)]  # by who loses
    told = dict(rallies=[{end: dict(cost=c) for end, c in one.items()} for one in costs])
    assert report.shared(data, "near", told) == {0: "right", 1: "left"}


def test_the_user_can_bring_back_what_was_left_out():
    data = dict(rallies=[dict(serve=5, end=8), dict(serve=15, end=18)], doubts=[0, 1])
    assert report.not_points(data, []) == {0, 1}
    assert report.not_points(data, [dict(time=5.1, winner="me")]) == {1}


def test_marks_of_two_clips_that_are_now_one():
    rally = dict(serve=100, end=108)
    marks = [dict(time=100, winner="none"), dict(time=104, winner="me")]
    assert report.mark_of(rally, marks)["winner"] == "me"
    assert report.mark_of(rally, marks[:1])["winner"] == "none"
    assert report.mark_of(dict(serve=120, end=125), marks) is None


def crowd(shifts):
    """Two people every 0.1 s, moved aside since each of the times in ``shifts``."""
    frames = []
    for k in range(200):
        time = k / 10
        aside = sum(moved for since, moved in shifts if time >= since)
        people = []
        for x in (0.3 + aside, 0.6 - aside):
            joints = [None] * 17
            joints[5], joints[6] = (x - 0.02, 0.4), (x + 0.02, 0.4)
            joints[11], joints[12] = (x - 0.02, 0.5), (x + 0.02, 0.5)
            people.append(joints)
        frames.append(dict(time=time, people=people))
    return frames


def test_an_edited_video_is_split_where_it_was_cut():
    cuts = [(3, 0.06), (8, -0.06), (15, 0.06)]
    assert cut.edits_of(crowd(cuts)) == pytest.approx([2.95, 7.95, 14.95])
    # A single jump is a mistake of the detector, not an edited video.
    assert cut.edits_of(crowd(cuts[:1])) == []
    assert cut.edits_of([]) == []
    bounces = [bounce(t, 76, y) for t, y in ((7, 40), (7.5, 200), (8.4, 200), (8.9, 40))]
    assert len(cut.groups_of(bounces, [])) == 1
    assert [len(g) for g in cut.groups_of(bounces, [], [7.95])] == [2, 2]
    one, two = cut.candidates(bounces, [], CORNERS, [7.95])
    assert one["end"] <= 7.95 <= two["start"] and not two["joined"]


def test_a_point_announced_by_a_misread_comes_when_the_board_changes():
    readings = [(10, 3, 5), (20, 3, 6), (27, 3, 5), (31, 3, 6), (45, 3, 7)]
    scores = [dict(time=t, left=a, right=b, kind="point") for t, a, b in readings]
    times = [c[0] for c in cut.changes_of(scores) if c[0]]
    assert times[-2:] == [31, 45]
