from tt_data.pipeline import scoring, strokes


def rally(serve):
    return dict(start=serve - 1, serve=serve, end=serve + 5, hits=2)


def match():
    """Two games: twelve points in the first one and two in the second one."""
    times = [20 * i for i in range(12)] + [400, 420]
    totals = [*range(1, 13), 1, 2]
    scores = [dict(time=-1, left=0, right=0, kind="initial")]
    for t, n in zip(times, totals, strict=True):
        if n == 1 and t:
            scores.append(dict(time=390, left=0, right=0, kind="reset"))
        scores.append(dict(time=t + 8, left=n // 2, right=n - n // 2, kind="point"))
    return [rally(t) for t in times], ["near"] * 12 + ["far"] * 2, scores


TURNS = [i // 2 % 2 == 0 for i in range(12)] + [False, False]


def test_order_of_service_overrules_wrong_guesses():
    rallies, sides, scores = match()
    guesses = list(TURNS)
    guesses[2] = guesses[9] = not guesses[2]
    guesses[5] = None
    assert scoring.servers(rallies, sides, scores, guesses) == TURNS
    assert scoring.servers(rallies, sides, scores, [not t for t in TURNS]) == [not t for t in TURNS]


def test_order_of_service_is_not_made_up():
    rallies, sides, scores = match()
    split = [t if i % 2 else not t for i, t in enumerate(TURNS)]
    assert set(scoring.servers(rallies, sides, scores, split)) == {None}
    assert set(scoring.servers(rallies, sides, [], TURNS)) == {None}


def stroke(time, side, serve=False, seen=True):
    return dict(time=time, side=side, serve=serve, seen=seen, rally=0, joints=1, size=1)


def shape(found):
    return [(s["time"], s["side"], s["serve"], s["seen"]) for s in found]


def test_strokes_follow_the_order_of_service():
    # Taken for a serve, but it was the return of one that nobody saw.
    found = [stroke(10, "near", serve=True), stroke(10.8, "far")]
    assert shape(strokes.in_turn(found, [rally(9.6)], ["near"], [False])) == [
        (9.3, "far", True, False),
        (10, "near", False, True),
        (10.8, "far", False, True),
    ]
    # A false stroke just before the real serve.
    found = [stroke(9.8, "far", serve=True), stroke(10, "near"), stroke(10.6, "far")]
    assert shape(strokes.in_turn(found, [rally(9.6)], ["near"], [True])) == [
        (10, "near", True, True),
        (10.6, "far", False, True),
    ]
    # The ball had not bounced yet, so the first one cannot be a return.
    found = [stroke(9, "far"), stroke(9.5, "near"), stroke(10.6, "far")]
    assert shape(strokes.in_turn(found, [rally(9.6)], ["near"], [True])) == [
        (9.5, "near", True, True),
        (10.6, "far", False, True),
    ]
    assert strokes.in_turn(found, [rally(9.6)], ["near"], [None]) == found
