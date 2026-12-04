"""One-command download of the official raw data of TACO, OakInk2 and DexterHand."""

from .download import RAW_SOURCES, main, resolve_datasets

__all__ = ["RAW_SOURCES", "main", "resolve_datasets"]
