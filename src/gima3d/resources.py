"""Locate a source checkout without relying on personal paths."""
from pathlib import Path


def repository_root(root=None):
    candidates = [Path(root)] if root is not None else [Path(__file__).resolve().parents[2], Path.cwd()]
    for path in candidates:
        path = path.expanduser().resolve()
        if (path / "pyproject.toml").is_file() and (path / "artifacts/frozen/descriptor_schema.json").is_file():
            return path
    raise FileNotFoundError(
        "The source release is required for examples and paper artifacts. "
        "Run from the extracted repository or supply --repository-root PATH."
    )
