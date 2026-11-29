"""Minimal, optional TopSpin connection (no processing or dataset writes)."""

from pathlib import Path


def current_dataset():
    """Return the saved pdata selected in TopSpin and the server version.

    The Bruker SDK is imported only here. CPython launched by xpy3 does not
    inherit TopSpin's Jython globals.
    """
    try:
        from bruker.api.topspin import Topspin
    except ImportError as exc:
        raise RuntimeError(
            "Install the optional Bruker Python API to use TopSpin"
        ) from exc
    try:
        top = Topspin()
        selected = top.getDataProvider().getCurrentDatasetIdentifier()
        if not selected:
            raise ValueError("No dataset selected in TopSpin")
        return Path(selected).resolve(), str(top.getVersion())
    except ValueError:
        raise
    except Exception as exc:
        raise RuntimeError("Cannot connect to TopSpin or obtain its selection") from exc
