"""Learn to tell forehands from backhands from strokes checked by hand.

    python scripts/train_gesture.py <folder of a match> [<another> ...]

Each folder has the analysis, the strokes and the ``labels.json`` with the corrections. It needs
scikit-learn, which the app itself does not use. It first tells how often it is right in each
match after learning only from the others, then learns from all and saves the result.
"""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tt_data.pipeline import gesture, strokes  # noqa: E402

TREES, LEAF = 100, 3
SHIFTS = (-0.05, 0.0, 0.05)  # the moment of the hit is not known that well


def examples(folder):
    data = json.loads((folder / "analysis.json").read_text())
    known = json.loads((folder / "strokes.json").read_text())["strokes"]
    times = [p["time"] for p in data["poses"]]
    path = np.array(strokes.path_of(data["trail"]))
    for label in json.loads((folder / "labels.json").read_text()):
        if label["kind"] not in ("forehand", "backhand"):
            continue
        stroke = min(known, key=lambda s: abs(s["time"] - label["time"]))
        if abs(stroke["time"] - label["time"]) > 0.5:
            continue
        time = label["time"]
        ball = [np.interp(time, path[:, 0], path[:, k]) for k in (1, 2)]
        person = strokes.player_at(
            data["poses"], times, strokes.depth(CORNERS[folder.name]), time, *ball, stroke["side"]
        )
        if person is None:
            continue
        found = gesture.track(data["poses"], times, person[1], time)
        rows = [gesture.features(found, ball, stroke["side"], "right", s) for s in SHIFTS]
        if all(r is not None for r in rows):
            yield rows, label["kind"] == "forehand"


def learn(items):
    rng = np.random.default_rng(0)
    rows = np.array([row for many, _ in items for row in many])
    rows[:, -3:-1] += rng.normal(0, 0.15, (len(rows), 2))
    truth = np.repeat([kind for _, kind in items], len(SHIFTS))
    model = ExtraTreesClassifier(TREES, min_samples_leaf=LEAF, random_state=0)
    return model.fit(rows, truth)


def flatten(model):
    parts = dict(column=[], limit=[], low=[], high=[], share=[])
    roots, count = [], 0
    for tree in (e.tree_ for e in model.estimators_):
        roots.append(count)
        parts["column"].append(np.maximum(tree.feature, -1))
        parts["limit"].append(tree.threshold)
        parts["low"].append(tree.children_left + count)
        parts["high"].append(tree.children_right + count)
        votes = tree.value[:, 0]
        parts["share"].append(votes[:, 1] / votes.sum(axis=1))
        count += tree.node_count
    kinds = dict(column=np.int8, limit=np.float32, low=np.int32, high=np.int32, share=np.float32)
    joined = {k: np.concatenate(v).astype(kinds[k]) for k, v in parts.items()}
    return joined | dict(roots=np.array(roots))


def main(folders):
    items = {f: list(examples(f)) for f in folders}
    for folder in folders if len(folders) > 1 else ():
        model = learn([i for f in folders if f != folder for i in items[f]])
        ok = [(model.predict_proba([rows[1]])[0, 1] > 0.5) == kind for rows, kind in items[folder]]
        print(f"{folder.name}: {np.mean(ok):.3f} de {len(ok)}")
    model = learn([i for f in folders for i in items[f]])
    np.savez_compressed(gesture.MODEL, **flatten(model))


if __name__ == "__main__":
    given = [Path(a) for a in sys.argv[1:]]
    # Corners as the analysis used them, kept with its signature.
    CORNERS = {}
    for f in given:
        stored = json.loads((f / "analysis.json").read_text())
        corners = json.loads(stored["signature"])[3][0]
        CORNERS[f.name], _ = strokes.straighten(corners, stored["bounces"], stored["rallies"])
    main(given)
