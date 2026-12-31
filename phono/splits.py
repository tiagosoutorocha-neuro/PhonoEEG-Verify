"""Pair-preserving MSEEG splits. Local row numbers are mapped to idx_mat in exports."""

from itertools import combinations

import numpy as np


def paired(d):
    r = d[d.inicial.isin(["b", "f"]) & d.v.isin([1, 3])].copy()
    keys = ["s", "bloco", "v", "tom"]
    if r.duplicated(keys + ["inicial"]).any():
        raise ValueError("Ambiguous pair")
    r = r[r.groupby(keys).inicial.transform("nunique") == 2].copy()
    r["target"] = r.inicial.eq("f").astype(int)
    return r.reset_index(drop=True)


def validate(r, tr, te, exclude=()):
    if not len(tr) or not len(te) or np.intersect1d(tr, te).size:
        raise ValueError("Empty or shared IDs")
    for k in ("idx_mat", "hash_mat", *exclude):
        if k in r and set(r[k].values[tr]) & set(r[k].values[te]):
            raise ValueError("Leaked " + k)
    for ids in (tr, te):
        if len(set(ids)) != len(ids) or 2 * r.target.values[ids].sum() != len(ids):
            raise ValueError("Unbalanced/repeated rows")


def splits(r, repeats=100, curves=True, tones=True):
    """Yield (regime, repetition, train, test). Matched controls use identical test IDs."""
    if r.s.nunique() != 1:
        raise ValueError("One participant per split")
    pairs = {
        k: np.array(v) for k, v in r.groupby(["bloco", "v", "tom"]).indices.items()
    }
    keys = sorted(pairs)
    blocks = sorted(set(k[0] for k in keys))
    if len(blocks) < 2:
        return

    def emit(tag, t, train, test, exclude=("bloco",)):
        if not train or not test:
            return
        tr = np.sort(np.concatenate([pairs[k] for k in train]))
        te = np.sort(np.concatenate([pairs[k] for k in test]))
        validate(r, tr, te, exclude)
        yield tag, t, tr, te

    both = all(len(set(b for b, x, _ in keys if x == v)) >= 2 for v in [1, 3])
    for b in blocks:
        left = [k for k in keys if k[0] != b]
        right = [k for k in keys if k[0] == b]
        yield from emit("block", 0, left, right)
        # Replace one training pair with another from the target block with the same vowel and tone.
        for j, target in enumerate(right):
            for other in right:
                if other == target:
                    continue
                match = next((p for p in left if p[1:] == other[1:]), None)
                if match is None:
                    continue
                mix = [p if p != match else other for p in left]
                yield from emit("independent", j, left, [target])
                yield from emit("mixed", j, mix, [target], ())
                break
        if not both:
            continue
        for v in (1, 3):
            test = [k for k in right if k[1] == v]
            train = [k for k in left if k[1] != v]
            yield from emit("cross", 0, train, test, ("bloco", "v"))
            common = [k for k in train if (k[0], v, k[2]) in pairs]
            same = [(a, v, t) for a, _, t in common]
            yield from emit("cross_equal", 0, common, test, ("bloco", "v"))
            yield from emit("same_equal", 0, same, test)
            if curves and test:
                for pct in (25, 50, 75):
                    count = int(np.floor(len(train) * pct / 100 + 0.5))
                    if count < 2:
                        continue
                    for rep in range(50):
                        rng = np.random.default_rng(31031 + rep)
                        # Greedy balanced sampling across available blocks and tones.
                        pool = train.copy()
                        rng.shuffle(pool)
                        chosen = []
                        while len(chosen) < count:
                            key = min(
                                pool,
                                key=lambda p: sum(
                                    (int(q[0] == p[0]) + int(q[2] == p[2]))
                                    for q in chosen
                                ),
                            )
                            chosen.append(key)
                            pool.remove(key)
                        yield from emit(
                            "curve" + str(pct), rep, chosen, test, ("bloco", "v")
                        )
            if not tones:
                continue
            for target in test:
                tone = target[2]
                alt = [j for j in range(1, 5) if j != tone]
                for rep, aux in enumerate(combinations(alt, 2)):
                    known, novel = [], []
                    for bb in blocks:
                        if bb == b:
                            continue
                        avail = {
                            t
                            for t in range(1, 5)
                            if (bb, v, t) in pairs and (bb, 4 - v, t) in pairs
                        }
                        if tone not in avail:
                            continue
                        kt = [t for t in (tone, *aux) if t in avail]
                        nt = [t for t in alt if t in avail]
                        n = min(len(kt), len(nt))
                        known.extend((bb, t) for t in kt[:n])
                        novel.extend((bb, t) for t in nt[:n])
                    if not known:
                        continue
                    for name, vv, items in [
                        ("G1", v, known),
                        ("G2", 4 - v, known),
                        ("G3", v, novel),
                        ("G4", 4 - v, novel),
                    ]:
                        ex = (
                            ["bloco"]
                            + (["v"] if vv != v else [])
                            + (["tom"] if name in ("G3", "G4") else [])
                        )
                        yield from emit(
                            name, rep, [(bb, vv, t) for bb, t in items], [target], ex
                        )
    for rep in range(repeats):
        order = np.random.default_rng(31031 + rep).permutation(len(keys))
        for j, ix in enumerate(np.array_split(order, len(blocks))):
            yield from emit(
                "random",
                rep,
                [p for i, p in enumerate(keys) if i not in ix],
                [keys[i] for i in ix],
                (),
            )
