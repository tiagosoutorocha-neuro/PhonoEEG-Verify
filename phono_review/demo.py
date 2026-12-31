"""Generate deterministic synthetic inputs for the audit; no EEG data used."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    out = p.parse_args().directory
    out.mkdir(parents=True, exist_ok=False)
    x = np.random.default_rng(42).standard_normal((4, 2000)).astype(np.float32)
    x[:, 900:1000] = x[:, 600:700]
    z = np.stack([x[:, a : a + 100] for a in (100, 300, 360, 600, 1100, 1300)]).copy()
    z[4, 1, 50] += np.float32(10)
    np.save(out / "signal.npy", x)
    np.save(out / "epochs.npy", z)
    pd.DataFrame(
        {
            "id": ["T01", "T02", "T03", "T04", "T05", "T06"],
            "epoch_index": range(6),
            "expected_start": [100, 350, 360, 600, 1100, 1300],
            "expected_length": [100] * 6,
            "onset": [0.2, 0.6, 0.72, 1.2, 2.2, 2.6],
            "split": ["train", "train", "test", "test", "train", "test"],
        }
    ).to_csv(out / "events.csv", index=False)
    pd.DataFrame({"boundary_sample": [1350]}).to_csv(
        out / "boundaries.csv", index=False
    )


if __name__ == "__main__":
    main()
