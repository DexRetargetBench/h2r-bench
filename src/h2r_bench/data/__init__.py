"""One-command dataset access: official raw sources and the bench's preprocessed packages."""

from .download import DATA_REPO, RAW_SOURCES, main, resolve_datasets
from .manifest import build_manifest, verify_manifest

__all__ = ["DATA_REPO", "RAW_SOURCES", "build_manifest", "main", "resolve_datasets", "verify_manifest"]
