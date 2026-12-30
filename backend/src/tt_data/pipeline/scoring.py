"""What the scoreboard and the rules say: points, games and whose turn it is to serve."""

from .scoreboard import finished

# Seconds without play that are normal between games and rare between points.
BREAK = 40


def _swapped(base, score):
    """Mid-game change of ends in a deciding game: at 5-x, the board mirrors to x-5."""
    return max(base) == 5 and min(base) < 5 and score == (base[1], base[0])


def steps(scores):
    """Trustworthy score changes as (since, time, left points, right points, score).

    A misread board is ignored unless the following reading builds on it.
    """
    found = []
    trusted, since, doubt = None, 0.0, None
    for s in scores:
        score, time = (s["left"], s["right"]), s["time"]

        def gained(base, score=score):
            left, right = score[0] - base[0], score[1] - base[1]
            return (left, right) if left >= 0 and right >= 0 and 0 < left + right <= 3 else None

        if found and trusted == found[-1][4] and finished(trusted) and score != trusted:
            # Nobody scores once the game is over, so the reading that ended it was wrong.
            start, _, left, right, _ = found[-1]
            base = (trusted[0] - left, trusted[1] - right)
            if gained(base):
                found.pop()
                trusted, since, doubt = base, start, None
        if trusted is None:
            trusted, since = score, time
        elif score == trusted:
            doubt = None
        elif _swapped(trusted, score):
            # Players changed ends at 5 in a deciding game; wait for the next point to confirm.
            doubt = (score, time)
        elif s["kind"] != "review" and doubt and gained(doubt[0]) and sum(gained(doubt[0])) == 1:
            # The doubtful reading was right after all: carry on from there.
            found.append((doubt[1], time, *gained(doubt[0]), score))
            trusted, since, doubt = score, time, None
        elif score == (0, 0):
            trusted, since, doubt = score, time, None
        elif gained(trusted):
            found.append((since, time, *gained(trusted), score))
            trusted, since, doubt = score, time, None
        else:
            doubt = (score, time)
    return found


def set_numbers(sides, rallies):
    """Changing ends after a break starts a game; in the last one they also change halfway."""
    number, numbers = 1, []
    for i, side in enumerate(sides):
        if i and side != sides[i - 1] and rallies[i]["serve"] - rallies[i - 1]["end"] >= BREAK:
            number += 1
        numbers.append(number)
    return numbers


def points_before(rallies, scores):
    """Points already played in the game when each rally starts, or None if unclear."""
    changes = steps(scores)
    result = []
    for r in rallies:
        played = None
        for since, time, left, right, score in changes:
            if since - 2 < r["end"] < time + 1.5:
                played = sum(score) - 1 if left + right == 1 else None
                break
            if time + 1.5 <= r["end"]:
                played = sum(score)
        result.append(played)
    return result


def servers(rallies, sides, scores, guesses):
    """Whether the user serves each rally (None if unknown), from the order of service.

    Players serve two points each, one each from 10-10, and take turns to start the games.
    That leaves a single doubt, who started the match, settled by a vote of ``guesses``.
    """
    turns = []
    for number, played in zip(
        set_numbers(sides, rallies), points_before(rallies, scores), strict=True
    ):
        if played is None:
            turns.append(None)
        else:
            turns.append((number + (played // 2 if played < 20 else played)) % 2 == 1)
    votes = [
        turn == guess
        for turn, guess in zip(turns, guesses, strict=True)
        if turn is not None and guess is not None
    ]
    agree = sum(votes) / len(votes) if votes else 0.5
    if len(votes) < 8 or 0.4 < agree < 0.6:
        return [None] * len(rallies)
    return [turn if turn is None else turn == (agree > 0.5) for turn in turns]
