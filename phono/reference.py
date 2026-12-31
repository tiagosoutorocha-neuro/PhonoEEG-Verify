"""Optional annotated epoch map for independent signal analysis after review."""

from .acquire import PILOT, ROOT


def annotation_path():
    q = PILOT / "auditoria.csv"
    if q.exists():
        return q
    p = ROOT / "annotations" / "epochs.csv.gz"
    if p.exists():
        return p
    raise FileNotFoundError(
        "The MSEEG v1 mapping is missing. See README.md, section Input files."
    )
