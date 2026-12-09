"""Refuse to publish text that contains a path from this machine."""

from pathlib import Path


def local_path_needles(root: Path) -> list[str]:
    paths = {str(root), root.as_posix(), str(Path.home()), Path.home().as_posix()}
    # JSON files store Windows backslashes escaped.
    paths |= {p.replace("\\", "\\\\") for p in paths}
    return sorted(p.lower() for p in paths)


def check_no_local_paths(name: str, text: str, root: Path) -> None:
    lowered = text.lower()
    for needle in local_path_needles(root):
        if needle in lowered:
            raise ValueError(f"{name} contains the local path {needle}")
