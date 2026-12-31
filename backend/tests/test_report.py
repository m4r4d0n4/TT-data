import json

import pytest

from tt_data.pipeline import analysis, report, strokes


def score(time, left, right, kind="point"):
    return dict(time=time, left=left, right=right, kind=kind)


def rally(serve, end):
    return dict(start=serve - 1, serve=serve, end=end, hits=2)


def bounce(time, x, y):
    return dict(time=time, x=x, y=y)


def test_score_steps_survive_misreadings_and_new_games():
    scores = [
        score(0, 0, 0, "initial"),
        score(10, 1, 0),
        score(20, 7, 1, "review"),  # misread: nothing builds on it
        score(30, 1, 1),
        score(40, 0, 0, "reset"),
        score(50, 0, 1),
    ]
    assert list(report.steps(scores)) == [
        (0, 10, 1, 0, (1, 0)),
        (10, 30, 0, 1, (1, 1)),
        (40, 50, 0, 1, (0, 1)),
    ]


def test_deciding_game_change_of_ends_at_five_does_not_split_the_set():
    # At 5-4 in the 5th game players swap ends; the umpire flips 5-4 -> 4-4 -> 4-5.
    scores = [
        score(0, 4, 4, "initial"),
        score(10, 5, 4),
        score(14, 4, 4, "review"),
        score(18, 4, 5),
        score(45, 5, 5),
        score(60, 11, 7),
    ]
    assert list(report.steps(scores)) == [
        (0, 10, 1, 0, (5, 4)),
        (18, 45, 1, 0, (5, 5)),
    ]
    # Include intermediate points up to 11-7 so last_steps/games see a single game.
    full = [
        score(0, 4, 4, "initial"),
        score(10, 5, 4),
        score(14, 4, 4, "review"),
        score(18, 4, 5),
        score(45, 5, 5),
        score(60, 8, 5),
        score(75, 10, 6),
        score(90, 11, 7),
    ]
    rallies = [rally(5, 9), rally(35, 44), rally(50, 58), rally(65, 73), rally(80, 88)]
    data = dict(rallies=rallies, sides=["far", "near", "near", "near", "near"], scores=full)
    assert report.games(data, "near") == [[11, 7]]

    # A spurious mirror reading without a real swap must not block the normal next point.
    glitch = [score(0, 4, 4, "initial"), score(10, 5, 4), score(12, 4, 5), score(25, 6, 4)]
    assert list(report.steps(glitch)) == [(0, 10, 1, 0, (5, 4)), (10, 25, 1, 0, (6, 4))]


def test_each_point_goes_to_the_rally_just_before_the_change():
    scores = [score(0, 0, 0, "initial"), score(10, 1, 0), score(30, 1, 2), score(50, 2, 3)]
    rallies = [rally(1, 3), rally(6, 9), rally(15, 18), rally(24, 28), rally(40, 45)]
    # First change: one point, so the last rally. Second: two points and two rallies.
    # Third: one point each, and there is no telling who won which.
    assert report.board_winners(rallies, scores) == {1: "left", 2: "right", 3: "right"}


def test_the_last_point_of_a_game_is_worked_out():
    scores = [
        score(0, 12, 12, "initial"),
        score(10, 12, 13),
        score(100, 0, 0, "reset"),
        score(110, 10, 3, "review"),
        score(120, 0, 1),
    ]
    rallies = [rally(5, 9), rally(14, 18), rally(30, 33), rally(115, 119)]
    # The rally after 12-13 ends the game; what is hit afterwards does not count.
    assert report.board_winners(rallies, scores) == {0: "right", 1: "right", 3: "right"}
    data = dict(rallies=rallies, sides=["near"] * 4, scores=scores)
    assert report.games(data, "far") == [[14, 12], [1, 0]]


def test_a_game_cut_by_the_video_is_completed_only_if_more_is_played():
    scores = [score(0, 3, 9, "initial"), score(10, 3, 10)]
    data = dict(rallies=[rally(5, 7)], sides=["near"], scores=scores)
    assert report.games(data, "far") == [[10, 3]]
    data = dict(rallies=[rally(5, 7), rally(15, 17)], sides=["near"] * 2, scores=scores)
    assert report.games(data, "far") == [[11, 3]]


def test_nobody_scores_after_the_game_is_over():
    # 11-8 was a misreading of 10-9 and 11-9 was read before the last rally had finished.
    scores = [score(0, 10, 8, "initial"), score(7, 11, 8), score(13, 11, 9, "review")]
    assert report.steps(scores) == [(0, 13, 1, 1, (11, 9))]
    rallies = [rally(16, 17.4)]
    assert report.board_winners(rallies, scores) == {0: "left"}


def test_a_lone_reading_does_not_make_a_readable_board():
    rallies = [rally(t, t + 5) for t in range(0, 300, 10)]
    data = dict(
        rallies=rallies,
        sides=["near"] * 30,
        bounces=[],
        scores=[score(0, 0, 0, "initial"), score(7, 1, 0)],
    )
    built = report.build(data, [], dict(left="far", confirmed=False, winners=[]))
    assert built["games"] == [] and not any(r["winner"] for r in built["rallies"])


def match():
    """Two games of one rally each; the user starts near and then changes ends."""
    return dict(
        rallies=[rally(5, 9), rally(105, 109)],
        sides=["near", "far"],
        scores=[
            score(0, 0, 0, "initial"),
            score(10, 0, 1),
            score(90, 0, 0, "reset"),
            score(110, 1, 0),
        ],
        # Serve of the user (both ends), then a deep ball of the user to the far left corner.
        bounces=[bounce(5, 76, 200), bounce(5.4, 76, 60), bounce(6, 120, 260), bounce(6.5, 10, 5)],
    )


def stroke(rally, mine, kind="forehand", label=None):
    return dict(rally=rally, mine=mine, kind=kind, label=label)


PLAYED = [stroke(0, True, "serve"), stroke(0, False), stroke(0, True), stroke(1, False, "serve")]


def test_report_follows_the_user_through_the_change_of_ends():
    built = report.build(match(), PLAYED, dict(left="far", confirmed=False, winners=[]))
    first, second = built["rallies"]
    assert (first["winner"], first["source"], first["set"]) == ("me", "board", 1)
    assert (first["serving"], first["strokes"], first["phase"]) == (True, 3, "early")
    assert (second["winner"], second["set"], second["serving"]) == ("me", 2, False)
    assert second["phase"] == "start"
    assert (first["last"], second["last"]) == ("forehand", None)
    assert built["games"] == [[1, 0], [1, 0]]
    other = report.build(match(), PLAYED, dict(left="near", confirmed=True, winners=[]))
    assert [r["winner"] for r in other["rallies"]] == ["rival", "rival"]
    assert other["games"] == [[0, 1], [0, 1]]


def test_score_of_a_game_keeps_the_end_where_it_was_played():
    data = match()
    # The board is still showing the old game when the first rally at the other end is over.
    data["scores"] = [score(0, 0, 0, "initial"), score(12, 0, 1), score(120, 0, 0, "reset")]
    assert report.games(data, "far")[0] == [1, 0]


def test_the_user_has_the_last_word():
    marks = [dict(time=5.2, winner="rival"), dict(time=105, winner="none")]
    built = report.build(match(), PLAYED, dict(left="far", confirmed=True, winners=marks))
    assert [(r["winner"], r["source"]) for r in built["rallies"]] == [
        ("rival", "user"),
        ("none", "user"),
    ]


def test_a_warm_up_is_not_a_game():
    marks = [dict(time=5, winner="none")]
    built = report.build(match(), PLAYED, dict(left="far", confirmed=True, winners=marks))
    assert [r["set"] for r in built["rallies"]] == [None, 1]


def test_corrected_strokes_change_the_length_and_the_server():
    fixed = [
        stroke(0, True, "serve", dict(kind="serve", mine=False)),
        stroke(0, False, label=dict(kind="none", mine=False)),
        stroke(0, True),
    ]
    first = report.build(match(), fixed, dict(left="far", confirmed=False, winners=[]))["rallies"][
        0
    ]
    assert (first["serving"], first["strokes"], first["phase"]) == (False, 2, "start")


@pytest.mark.parametrize(
    ("x", "y", "cell"),
    [(10, 5, (0, 2)), (76, 130, (1, 0)), (140, 60, (2, 1)), (10, 270, (2, 2)), (140, 140, (0, 0))],
)
def test_zones_are_seen_from_whoever_hits(x, y, cell):
    assert report.zone(x, y) == cell


def test_landings_skip_the_first_bounce_of_the_serve():
    zones = report.build(match(), PLAYED, dict(left="far", confirmed=False, winners=[]))["zones"]
    # Rows from the net to the end line, columns from left to right.
    assert zones["mine"] == [[0, 0, 0], [0, 1, 0], [1, 0, 0]]
    assert zones["rival"] == [[0, 0, 0], [0, 0, 0], [1, 0, 0]]
    assert zones["mine_won"] == [[0, 0, 0], [0, 0, 0], [1, 0, 0]]
    assert sum(map(sum, zones["rival_lost"])) == 0


def test_ends_change_at_the_break_and_not_a_few_points_later():
    rallies = [rally(t, t + 5) for t in (0, 15, 30, 45, 150, 165, 180, 195)]
    leads = [0.3, 0.3, 0.0, 0.3, 0.05, -0.1, 0.0, -0.1]
    assert strokes.steady(leads, rallies) == ["near"] * 4 + ["far"] * 4
    # One odd rally in the middle of a game is noise.
    assert strokes.steady([0.3, 0.3, -0.3, 0.3], rallies[:4]) == ["near"] * 4


def test_camera_bias_is_removed_only_with_two_clear_groups():
    biased = [-0.15, -0.16, -0.14, -0.15, -0.02, -0.01, -0.03, -0.02, 0.0]
    fixed = strokes.centred(biased)
    assert all(v < 0 for v in fixed[:4]) and all(v > 0 for v in fixed[4:8]) and fixed[8] == 0
    same = [0.2, 0.25, 0.3, 0.22, 0.28, 0.35, 0.24, 0.31]
    assert strokes.centred(same) == same


def test_answers_replace_each_other_and_survive_beside_the_analysis(tmp_path):
    dest = tmp_path / "analysis.json"
    analysis.save_winner(dest, "far", 5.0, "me")
    analysis.save_winner(dest, "far", 5.3, "rival")
    analysis.save_winner(dest, "far", 20.0, "me")
    analysis.save_left(dest, "near")
    analysis.save_winner(dest, "far", 20.1, None)
    assert json.loads((tmp_path / "points.json").read_text()) == dict(
        left="near", confirmed=True, winners=[dict(time=5.3, winner="rival")]
    )


def turns_of(first, count):
    """True when the user serves, two serves each."""
    return [((n // 2) % 2 == 0) == first for n in range(count)]


def test_the_rules_say_who_serves():
    true = turns_of(True, 16) + turns_of(False, 14)
    sets = [1] * 16 + [2] * 14
    seen = [[side] for side in true]
    seen[3], seen[4], seen[20] = [], [not true[4]], [not true[20]]  # not seen, and mistakes
    assert report.servers(sets, [True] * 30, seen) == true
    # What is not a point does not take a turn.
    counted = [True] * 5 + [False] + [True] * 25
    found = report.servers([1, *sets], counted, [*seen[:5], [True], *seen[5:]])
    assert found[5] is None and found[:5] + found[6:] == true


def test_from_ten_all_one_serve_each():
    true = [*turns_of(True, 20), True, False, True, False]
    assert report.servers([1] * 24, [True] * 24, [[side] for side in true]) == true


def test_who_serves_is_not_made_up():
    assert report.servers([1] * 6, [True] * 6, [[True]] * 6) == [None] * 6
    # A game that does not follow the rules is left out: a point is missing.
    true = turns_of(True, 16) + turns_of(False, 14)
    broken = [*true[:16], *(not side for side in true[16:])]
    found = report.servers([1] * 16 + [2] * 14, [True] * 30, [[s] for s in broken])
    assert None in found


def test_the_board_knows_better_than_whoever_looked_at_the_pictures():
    rally = dict(serve=10.0, end=15.0)
    guess, said = dict(time=10.0, winner="me", by="claude"), dict(time=10.0, winner="me")
    assert report.mark_of(rally, [guess]) == guess
    assert report.mark_of(rally | dict(won="left"), [guess]) is None
    assert report.mark_of(rally | dict(won="left"), [guess, said]) == said


def test_match_summary_counts_points_serve_return_and_misses():
    rep = dict(
        rallies=[
            dict(winner="me", serving=True, strokes=3),
            dict(winner="rival", serving=True, strokes=5),
            dict(winner="me", serving=False, strokes=4),
            dict(winner="none", serving=True, strokes=10),  # warm-up ignored
            dict(winner=None, serving=None, strokes=2),  # unknown winner, counts for avg_hits
        ],
        shots=[
            dict(mine=True, kind="forehand", ends="in"),
            dict(mine=True, kind="forehand", ends="net"),
            dict(mine=True, kind="backhand", ends="out"),
            dict(mine=True, kind="serve", ends="in"),  # serves not counted in fh/bh
            dict(mine=False, kind="forehand", ends="out"),  # rival shots ignored
            dict(mine=True, kind="backhand", ends=None),  # unknown outcome ignored
        ],
        games=[[11, 8], [9, 11], [11, 6]],
        confirmed=True,
    )
    assert report.match_summary(rep) == dict(
        points_won=2,
        points_total=3,
        serve_won=1,
        serve_total=2,
        return_won=1,
        return_total=1,
        fh_miss=1,
        fh_total=2,
        bh_miss=1,
        bh_total=1,
        back_lift_n=0,
        back_classified_n=0,
        back_miss_n=0,
        back_faced_n=0,
        avg_hits=3.5,
        games=[[11, 8], [9, 11], [11, 6]],
    )


def test_match_summary_handles_empty_report():
    empty = dict(rallies=[], shots=None, games=[[11, 5]], confirmed=False)
    assert report.match_summary(empty) == dict(
        points_won=0,
        points_total=0,
        serve_won=0,
        serve_total=0,
        return_won=0,
        return_total=0,
        fh_miss=0,
        fh_total=0,
        bh_miss=0,
        bh_total=0,
        back_lift_n=0,
        back_classified_n=0,
        back_miss_n=0,
        back_faced_n=0,
        avg_hits=None,
        games=[],
    )


def test_match_summary_extracts_spin_response_evolution_counts():
    rep = dict(
        rallies=[],
        shots=None,
        games=[],
        confirmed=False,
        spin_response=dict(
            vs_back=dict(
                n=25,
                top=dict(n=6),
                back=dict(n=14),
                miss=dict(n=5),
            )
        ),
    )
    summary = report.match_summary(rep)
    assert summary["back_lift_n"] == 6
    assert summary["back_classified_n"] == 20
    assert summary["back_miss_n"] == 5
    assert summary["back_faced_n"] == 25
