"""PhonoEEG-Verify. Audit source intervals, event clocks and exact provenance."""

from .api import intervals, check_epoch, check_clocks, audit_files

__version__ = "0.2.0"
__all__ = ["intervals", "check_epoch", "check_clocks", "audit_files"]
