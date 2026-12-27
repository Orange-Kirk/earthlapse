"""A small on-disk cache, so running the same place again downloads nothing twice.

It lives in ~/.cache/earthlapse (or $EARTHLAPSE_CACHE) and is safe to delete at any time.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import tempfile
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import IO, Any

import numpy as np


def default_root() -> Path:
    custom = os.environ.get("EARTHLAPSE_CACHE")
    if custom:
        return Path(custom).expanduser()
    base = os.environ.get("XDG_CACHE_HOME")
    return (Path(base) if base else Path.home() / ".cache") / "earthlapse"


# Answers that couldn't be written to the disk, and when they came. Without them, an agent's follow-up
# calls would each ask the shared, free place search for the same name again.
_unwritten: dict[Path, tuple[float, Any]] = {}


def make_key(*parts: object) -> str:
    """A short, stable file name for anything we can describe with a few values."""
    return hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()[:24]


class Cache:
    def __init__(self, enabled: bool = True, root: Path | None = None) -> None:
        self.enabled = enabled
        self.root = root or default_root()
        self.trouble: OSError | None = None  # why something couldn't be kept; the work goes on without it

    def _path(self, kind: str, key: str, suffix: str) -> Path:
        return self.root / kind / f"{key}{suffix}"

    def _entries(self) -> Iterator[Path]:
        """A shared cache root can contain other files, even inside these folders."""
        kinds = {".json": ("geocode", "scenes", "months"), ".npz": ("scl", "visual", "water", "vegetation", "colour")}
        for suffix, folders in kinds.items():
            for folder in folders:
                directory = self.root / folder
                try:
                    if not stat.S_ISDIR(directory.lstat().st_mode):
                        continue
                    for path in directory.iterdir():
                        if path.suffix == suffix and re.fullmatch("[0-9a-f]{24}", path.stem):
                            yield path
                except FileNotFoundError:
                    continue

    def size_bytes(self, *, clear: bool = False) -> int:
        """Count cached bytes, optionally removing each entry before counting it."""
        total = 0
        for path in self._entries():
            try:
                info = path.lstat()
                if not stat.S_ISREG(info.st_mode):
                    continue
                if clear:
                    path.unlink()
                total += info.st_size
            except FileNotFoundError:
                continue  # another process cleared it
        return total

    @staticmethod
    def _write(path: Path, write: Callable[[IO[bytes]], object]) -> None:
        # Write to a temporary file, then rename: a run killed halfway never leaves a broken entry.
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
        try:
            with os.fdopen(fd, "wb") as f:
                write(f)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def get_json(self, kind: str, key: str, max_age_s: float | None = None) -> Any | None:
        if not self.enabled:
            return None
        path = self._path(kind, key, ".json")
        if path in _unwritten:
            when, value = _unwritten[path]
            return value if max_age_s is None or time.time() - when <= max_age_s else None
        try:
            if max_age_s is not None and time.time() - path.stat().st_mtime > max_age_s:
                return None
            return json.loads(path.read_text())
        except Exception:  # missing or damaged entry: just fetch again
            return None

    def put_json(self, kind: str, key: str, value: Any) -> None:
        if not self.enabled:
            return
        path = self._path(kind, key, ".json")
        try:
            self._write(path, lambda f: f.write(json.dumps(value).encode()))
            _unwritten.pop(path, None)
        except OSError as error:  # a full disk, or a folder that can't be written
            self.trouble = error
            _unwritten[path] = (time.time(), value)

    def get_array(self, kind: str, key: str) -> np.ndarray | None:
        if not self.enabled:
            return None
        try:
            with np.load(self._path(kind, key, ".npz"), allow_pickle=False) as data:
                return data["a"]
        except Exception:  # missing or damaged entry: just fetch again
            return None

    def put_array(self, kind: str, key: str, array: np.ndarray) -> None:
        if self.enabled:
            try:
                self._write(self._path(kind, key, ".npz"), lambda f: np.savez_compressed(f, a=array))
            except OSError as error:
                self.trouble = error
