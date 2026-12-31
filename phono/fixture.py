"""Integration test of the signal branch with explicitly artificial EEG."""

import numpy as np
import pandas as pd

from .acquire import OUT
from .experiment import run_subject, summarize
from .runtime import dump


def artificial():
    rng = np.random.default_rng(9011)
    b, v, t, y = np.indices([3, 2, 4, 2]).reshape(4, -1)
    n = len(b)
    r = pd.DataFrame(
        dict(
            s=999,
            bloco=b + 1,
            v=1 + 2 * v,
            tom=t + 1,
            target=y,
            idx_mat=np.arange(n),
            pos=np.arange(n) % 16 + 1,
            inicial=np.where(y, "f", "b"),
        )
    )
    d = rng.normal(size=(62, n * 4500)).astype("float32")
    r["go0"] = np.arange(n) * 4500 + 3000
    r["cue0"] = r.go0 - 800
    r["rest0"] = r.cue0 - 900
    r["next0"] = r.go0 + 1450
    for row in r.itertuples():
        h = 4 + row.target
        for anchor in (row.cue0, row.go0):
            d[h, anchor + 50 : anchor + 550] += rng.normal(scale=4, size=500)
    x = np.stack([d[:, g - 99 : g + 1001] for g in r.go0])
    base = OUT / "synthetic_integration"
    df = run_subject(
        r,
        x,
        base / "S999" / "sim",
        "sim",
        original=x,
        continuous=(d, []),
        smoke=True,
        unit_uv=True,
    )
    summarize(base, "sim")
    models = set(
        df[df.feature.isin(["OAS", "PSD"])].groupby(["feature", "model"]).size().index
    )
    if len(models) != 10 or not {
        "causal_listen_to_imagine",
        "unfiltered_precue",
        "QC150",
        "V0_common",
    } <= set(df.feature):
        raise ValueError("Missing integration outputs")
    dump(
        base / "report.json",
        dict(
            source="synthetic only",
            models=sorted(models),
            predictions=len(df),
            features=sorted(df.feature.unique()),
        ),
    )
