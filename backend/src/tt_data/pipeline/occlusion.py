"""Bridge short gaps with motion measured independently on both sides."""

from math import hypot


def supports(samples, index, point, direction, scale):
    x, y, r = point
    for step in (1, 2, 3):
        other = index + step * direction
        if not 0 <= other < len(samples):
            break
        # A duplicated frame contributes no independent motion measurement.
        elapsed = step
        if step > 1 and any(
            hypot(a - x, b - y) < scale for a, b, _ in samples[index + direction][1]
        ):
            elapsed -= 1
        for a, b, r2 in samples[other][1]:
            vx, vy = (a - x) / (elapsed * direction), (b - y) / (elapsed * direction)
            if (
                6 * scale < abs(vx) < 120 * scale
                and abs(vy) < 70 * scale
                and max(r, r2) < 2.2 * min(r, r2)
            ):
                yield vx, vy, step


def bridge(samples, i, j, scale):
    """Match endpoints using horizontal continuity, then intersect vertical tangents."""
    gap = j - i
    if not 2 <= gap <= 5 or not 0 < samples[j][0] - samples[i][0] <= 0.18:
        return None
    best = None
    for x, y, r in samples[i][1]:
        for a, b, s in samples[j][1]:
            vx, vy = (a - x) / gap, (b - y) / gap
            if abs(vx) < 7 * scale or max(r, s) > 1.8 * min(r, s) or min(r, s) < 3 * scale:
                continue
            tolerance = max(4 * scale, 0.24 * abs(vx))
            for u, v, pre in supports(samples, i, (x, y, r), -1, scale):
                if abs(u - vx) > tolerance:
                    continue
                for p, q, post in supports(samples, j, (a, b, s), 1, scale):
                    if min(pre, post) > 1 or (gap >= 4 and max(pre, post) > 1):
                        continue
                    if abs(p - vx) > tolerance or abs(p - u) > 1.5 * tolerance:
                        continue
                    cost = (abs(u - vx) + abs(p - vx)) / tolerance + 0.15 * (pre + post - 2)
                    if best and cost >= best[0]:
                        continue
                    impact = None
                    if v > 4 * scale and q < -4 * scale:
                        # Two flight arcs meet where their projected heights coincide.
                        hit = (b - y - gap * q) / (v - q)
                        if not 0.3 < hit < gap - 0.3:
                            continue
                        impact = (hit, x + vx * hit, y + v * hit + (r + s) / 2)
                        line = [(x, y), (impact[1], y + v * hit), (a, b)]
                    elif max(abs(v - vy), abs(q - vy)) < max(5 * scale, 0.28 * abs(vx)):
                        line = [(x, y), ((x + a) / 2, (y + b) / 2), (a, b)]
                    else:
                        continue
                    # A compatible observation inside the gap takes priority.
                    if any(
                        hypot(
                            cx - (x + vx * k),
                            cy - (min(y + v * k, b + q * (k - gap)) if impact else y + vy * k),
                        )
                        < max(8 * scale, r + s)
                        for k in range(1, gap)
                        for cx, cy, _ in samples[i + k][1]
                    ):
                        continue
                    best = (cost, line, impact)
    if best and gap >= 4:
        # Long gaps need a third observation on at least one side.
        _, line, impact = best
        (x, y), (mx, my), (a, b) = line
        vx = (a - x) / gap
        hit = impact[0] if impact else gap / 2
        lead = (my - y) / hit
        tail = (b - my) / (gap - hit)
        if not any(
            0 <= idx < len(samples)
            and any(hypot(cx - px, cy - py) < 12 * scale for cx, cy, _ in samples[idx][1])
            for idx, px, py in [
                (i - 2, x - 2 * vx, y - 2 * lead),
                (j + 2, a + 2 * vx, b + 2 * tail),
            ]
        ):
            return None
    return best


def recover(samples, scale):
    for i, (_, points) in enumerate(samples):
        if not points:
            continue
        for j in range(i + 2, min(len(samples), i + 6)):
            result = bridge(samples, i, j, scale)
            if result:
                _, line, impact = result
                yield i, j, line, impact
                break
