"""Who won each rally and what the numbers say, from a stored analysis."""

from collections import Counter

from . import insights
from .calibration import TABLE_LENGTH_CM, TABLE_WIDTH_CM
from .scoreboard import finished
from .scoring import set_numbers, steps

NET = TABLE_LENGTH_CM / 2
ENDS = ("near", "far")
SAME_RALLY = 1.0
# A board that explains fewer rallies than this is not being read, just guessed at.
READABLE = 0.1
# By number of strokes, the serve included.
PHASES = (("start", 2), ("early", 4), ("long", 10**6))


def last_steps(scores):
    """Last score change of each game, with the time when the next game starts."""
    found = steps(scores)
    for step, following in zip(found, [*found[1:], None], strict=False):
        if following is None or sum(following[4]) <= sum(step[4]):
            yield step, following[0] if following else float("inf")


def completed(score):
    """The final score when the leader needs just one more point, which is rarely on display."""
    final = (score[0] + 1, score[1]) if score[0] > score[1] else (score[0], score[1] + 1)
    return final if not finished(score) and finished(final) else None


def board_winners(rallies, scores):
    """Side of the board ("left"/"right") that won each rally, where it can be told."""
    if any("won" in r or "pair" in r for r in rallies):
        return {i: r["won"] for i, r in enumerate(rallies) if "won" in r}  # see ``cut``
    winners = {}
    for since, time, left, right, _ in steps(scores):
        # The board is turned once the rally is over, never while it is being played.
        ready = [
            i
            for i, r in enumerate(rallies)
            if i not in winners and since - 2 < r["end"] < time + 1.5 and time - r["end"] < 25
        ]
        total = left + right
        if total == 1:
            chosen = ready[-1:]
        elif left and right:
            continue  # both scored: there is no telling in which order
        else:
            chosen = ready if len(ready) == total else []
        for i in chosen:
            winners[i] = "left" if left else "right"
    # The winner of a game always wins its last point, usually gone before it can be read.
    for (since, time, *_, score), until in last_steps(scores):
        if completed(score):
            limit = 40
        elif finished(score) and not any(
            since - 2 < rallies[i]["end"] < time + 1.5 for i in winners
        ):
            limit = 10  # the board was read too early
        else:
            continue
        for i, r in enumerate(rallies):
            if i not in winners and time + 1.5 <= r["end"] < min(time + limit, until):
                winners[i] = "left" if score[0] > score[1] else "right"
                break
    return winners if len(winners) >= READABLE * len(rallies) else {}


def games(data, left):
    """Final score of each game, as [mine, rival]."""
    result = []
    for (_, time, *_, score), until in last_steps(data["scores"]):
        later = [
            s
            for r, s in zip(data["rallies"], data["sides"], strict=True)
            if time - 2 < r["end"] < until
        ]
        # At the end of the video the game may be unfinished, unless more is played.
        if later or until < float("inf"):
            score = completed(score) or score
        # Not the side of the next rallies: they may already be after changing ends.
        side = side_at(data, time)
        result.append(list(score if side == left else score[::-1]))
    return result


def side_at(data, time):
    """End of the user in the last rally before ``time``."""
    before = [s for r, s in zip(data["rallies"], data["sides"], strict=True) if r["serve"] <= time]
    return before[-1] if before else data["sides"][0]


def mark_of(rally, marks):
    """What the user said about a rally, if anything. Cutting it again may have joined several.

    With ``by``, somebody else looked at the pictures: the scoreboard knows better.
    """
    if "won" in rally or "pair" in rally:
        marks = [m for m in marks if not m.get("by")]
    near = [m for m in marks if abs(m["time"] - rally["serve"]) < SAME_RALLY]
    if not near or all(m["winner"] == "none" for m in near):
        inside = [m for m in marks if rally["serve"] < m["time"] < rally["end"]]
        near = [m for m in inside if m["winner"] != "none"] or near or inside
    return min(near, key=lambda m: abs(m["time"] - rally["serve"]), default=None)


def not_points(data, marks):
    """Rallies that do not count: the user says so or, without a word, they do not look like it."""
    doubts = set(data.get("doubts", ()))
    if not marks:
        return doubts
    said = {i: mark_of(rally, marks) for i, rally in enumerate(data["rallies"])}
    return {i for i, mark in said.items() if (mark["winner"] == "none" if mark else i in doubts)}


def shared(data, left, told):
    """Side of the board that won each rally when both scored before it was read again.

    How many points each one got is known; the order is the one that fits the ball best.
    """
    pairs = {}
    for i, rally in enumerate(data["rallies"]):
        if "pair" in rally:
            pairs.setdefault(tuple(rally["pair"]), []).append(i)
    winners = {}
    for (_, ones, others), members in pairs.items():
        if len(members) != ones + others:
            continue
        lean = {}
        for i in members:
            cost = {end: told["rallies"][i].get(end, {}).get("cost", 200.0) for end in ENDS}
            loser = "far" if left == "near" else "near"
            lean[i] = min(60.0, max(-60.0, cost[loser] - cost[left]))
        order = sorted(members, key=lean.get)  # first those that the left side won for sure
        winners |= {i: "left" if k < ones else "right" for k, i in enumerate(order)}
    return winners


def outcomes(data, points, told=None):
    """Result of every rally: winner ("me", "rival", "none" or None) and where it comes from."""
    rallies, sides = data["rallies"], data["sides"]
    board = board_winners(rallies, data["scores"])
    if told:
        board |= shared(data, points["left"], told)
    marks = points["winners"]
    result = []
    for i, rally in enumerate(rallies):
        mark = mark_of(rally, marks)
        if mark:
            winner, source = mark["winner"], "user"
        elif i in data.get("doubts", ()):
            winner, source = "none", "doubt"
        elif i in board:
            # The left number belongs to the player at one end, also after changing ends.
            left_is_me = sides[i] == points["left"]
            winner = "me" if (board[i] == "left") == left_is_me else "rival"
            source = "board"
        else:
            winner, source = None, None
        result.append((winner, source))
    return result


def end_of(winner, side):
    """End of the table of who won, None if unknown. ``side`` is that of the user."""
    if winner not in ("me", "rival"):
        return None
    return side if winner == "me" else "far" if side == "near" else "near"


def zone(x, y):
    """Cell of the half table as seen by whoever hits: (0 left..2 right, 0 short..2 long)."""
    if y > NET:  # hit from the far end: look from there
        x, y = TABLE_WIDTH_CM - x, TABLE_LENGTH_CM - y
    across = min(2, max(0, int(x / (TABLE_WIDTH_CM / 3))))
    return across, min(2, max(0, int((NET - y) / (NET / 3))))


def square(across, away):
    """The same for a place already seen by whoever hits: from the left and from the net."""
    return (
        min(2, max(0, int(across / (TABLE_WIDTH_CM / 3)))),
        min(2, max(0, int(away / (NET / 3)))),
    )


def landings(rally, bounces, strokes, side):
    """Bounces of the rally as (is it my shot, cell), without the first bounce of a serve."""
    inside = [b for b in bounces if rally["serve"] - 0.01 <= b["time"] <= rally["end"]]
    server = strokes[0]["mine"] if strokes and strokes[0]["kind"] == "serve" else None
    result = []
    for i, b in enumerate(inside):
        on_mine = ("near" if b["y"] > NET else "far") == side
        if i == 0 and server is not None and on_mine == server:
            continue
        result.append((not on_mine, zone(b["x"], b["y"])))
    return result


def servers(sets, counted, seen):
    """Who serves each point, by the rules, or None where they do not explain what was seen.

    Two serves each, one each from 10-10 on, and whoever starts a game does not start the next.
    ``seen`` are the votes of each rally, True for the user: a single one may be wrong.
    """
    order = {}
    for i, number in enumerate(sets):
        if counted[i]:
            order.setdefault(number, []).append(i)
    turns = {}
    for game, members in enumerate(order.values()):
        for n, i in enumerate(members):
            turns[i] = (game + (n // 2 if n < 20 else n)) % 2 == 0

    def fits(members, first):
        votes = [(turns[i] == first) == vote for i in members for vote in seen[i]]
        return sum(votes), len(votes)

    first = max((True, False), key=lambda first: fits(turns, first)[0])
    good, votes = fits(turns, first)
    result = [None] * len(sets)
    if votes < 8 or good < 0.7 * votes:
        return result
    for members in order.values():
        good, votes = fits(members, first)
        # A point missing in the middle of a game puts the rest of it out of step.
        if good >= 0.6 * votes:
            for i in members:
                result[i] = turns[i] == first
    return result


def phase_of(count):
    return next(name for name, limit in PHASES if count <= limit)


def build(data, strokes, points, told=None, spins=None):
    """``strokes`` already carry the corrections of the user in ``label``.

    ``told`` are the stories of the rallies. Without them, bounces are only those seen.
    """
    sides, sets = data["sides"], set_numbers(data["sides"], data["rallies"])
    shots = {}
    for s in strokes:
        label = s.get("label")
        if label and label["kind"] == "none":
            continue
        final = dict(s, kind=label["kind"], mine=label["mine"]) if label else s
        shots.setdefault(s["rally"], []).append(final)
    rallies = []
    cells = {name: Counter() for name in ("mine", "rival", "mine_won", "rival_lost")}
    results = outcomes(data, points, told)
    found, guesses = [], {}
    if told:
        from . import shots as shots_mod  # these modules need this one
        from .story import pick

        final = [s for played in shots.values() for s in played]
        found, guesses = shots_mod.of_match(told, data, final, results, spins=spins)
        landed_in = {}
        for shot in found:
            if shot["land"]:
                landed_in.setdefault(shot["rally"], []).append(
                    (shot["mine"], square(*shot["land"]))
                )
    # The warm-up is not a game.
    games_played = sorted({n for n, (w, _) in zip(sets, results, strict=True) if w != "none"})
    seen = [[] for _ in results]
    for i, votes in enumerate(seen):
        played = shots.get(i)
        if played and played[0]["kind"] == "serve":
            votes.append(played[0]["mine"])
        if told and told["rallies"][i]:
            tale, _ = pick(told["rallies"][i], end_of(results[i][0], sides[i]))
            hit = next((n for n in tale["nodes"] if n["kind"] == "hit"), None)
            if hit:
                votes.append(hit["side"] == sides[i])
    turns = servers(sets, [winner != "none" for winner, _ in results], seen)
    for i, (rally, (winner, source)) in enumerate(zip(data["rallies"], results, strict=True)):
        played = shots.get(i, [])
        serving = turns[i]
        if serving is None and played and played[0]["kind"] == "serve":
            serving = played[0]["mine"]
        rallies.append(
            dict(
                start=rally["start"],
                serve=rally["serve"],
                end=rally["end"],
                set=games_played.index(sets[i]) + 1 if sets[i] in games_played else None,
                winner=winner,
                source=source,
                guess=guesses.get(i),
                serving=serving,
                strokes=len(played),
                last=next((p["kind"] for p in reversed(played) if p["mine"]), None),
                phase=phase_of(len(played)) if played else None,
            )
        )
        if winner == "none":
            continue
        if told:
            landed = landed_in.get(i, [])
        else:
            landed = landings(rally, data["bounces"], played, sides[i])
        for mine, cell in landed:
            cells["mine" if mine else "rival"][cell] += 1
        last = {mine: cell for mine, cell in landed}
        if winner == "me" and True in last:
            cells["mine_won"][last[True]] += 1
        if winner == "rival" and False in last:
            cells["rival_lost"][last[False]] += 1
    built = dict(
        rallies=rallies,
        zones={
            name: [[count[x, depth] for x in range(3)] for depth in range(3)]
            for name, count in cells.items()
        },
        games=games(data, points["left"]) if board_winners(data["rallies"], data["scores"]) else [],
        shots=found if told else None,
        left=points["left"],
        confirmed=points["confirmed"],
    )
    return built | insights.summarize(rallies, built["shots"])


def match_summary(rep: dict) -> dict:
    """Compact per-match metrics for cross-match evolution tracking."""
    rallies = rep.get("rallies") or []
    shots = rep.get("shots") or []
    pts_won = pts_total = 0
    srv_won = srv_total = 0
    ret_won = ret_total = 0
    hits = []
    for r in rallies:
        w = r.get("winner")
        if w == "none":
            continue
        n_strokes = r.get("strokes") or 0
        if n_strokes > 0:
            hits.append(n_strokes)
        if w not in ("me", "rival"):
            continue
        won = w == "me"
        pts_total += 1
        pts_won += int(won)
        if r.get("serving") is True:
            srv_total += 1
            srv_won += int(won)
        elif r.get("serving") is False:
            ret_total += 1
            ret_won += int(won)
    fh_miss = fh_total = bh_miss = bh_total = 0
    for s in shots:
        if not s.get("mine"):
            continue
        ends = s.get("ends")
        if ends not in ("in", "net", "out"):
            continue
        miss = int(ends in ("net", "out"))
        kind = s.get("kind")
        if kind == "forehand":
            fh_total += 1
            fh_miss += miss
        elif kind == "backhand":
            bh_total += 1
            bh_miss += miss
    sr = rep.get("spin_response") or {}
    vb = sr.get("vs_back") or {}
    back_lift_n = int((vb.get("top") or {}).get("n") or 0)
    back_push_n = int((vb.get("back") or {}).get("n") or 0)
    back_miss_n = int((vb.get("miss") or {}).get("n") or 0)
    back_faced_n = int(vb.get("n") or 0)
    return dict(
        points_won=pts_won,
        points_total=pts_total,
        serve_won=srv_won,
        serve_total=srv_total,
        return_won=ret_won,
        return_total=ret_total,
        fh_miss=fh_miss,
        fh_total=fh_total,
        bh_miss=bh_miss,
        bh_total=bh_total,
        back_lift_n=back_lift_n,
        back_classified_n=back_lift_n + back_push_n,
        back_miss_n=back_miss_n,
        back_faced_n=back_faced_n,
        avg_hits=round(sum(hits) / len(hits), 1) if hits else None,
        games=list(rep.get("games") or []) if rep.get("confirmed") else [],
    )
