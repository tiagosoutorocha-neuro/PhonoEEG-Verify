"""Prepare a local, reviewable public-data derivative. Never submits anything."""

from phono.acquire import ROOT, PILOT
import pandas as pd


def main():
    d = pd.read_csv(PILOT / "auditoria.csv")
    cols = "s idx_mat bloco pos silaba codigo inicial v tom escuta desvio_amostras hash_mat direto".split()
    if len(d) != 3393 or d.hash_mat.nunique() != 3393:
        raise ValueError("Unexpected annotation map")
    out = ROOT / "annotations"
    out.mkdir(exist_ok=True)
    d[cols].to_csv(
        out / "epochs.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    print("Review annotations/epochs.csv.gz before including it in a repository.")


if __name__ == "__main__":
    main()
