from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from multiprocessing.shared_memory import SharedMemory
from operator import index as integer_index
from os import getpid
from pathlib import Path
from shutil import disk_usage
import sys
from typing import TYPE_CHECKING, Generic, Literal, TypeVar

if TYPE_CHECKING:
    from PIL.Image import Image


_Source = TypeVar("_Source")
_BYTES_PER_PIXEL = {"L": 1, "RGB": 3, "RGBA": 4}


def _pillow():
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Install Pillow with your BatchMargin image cache: pip install 'batchmargin[images]'.") from exc
    return Image


@dataclass(frozen=True)
class _Entry:
    offset: int
    length: int
    size: tuple[int, int]


class DecodedImageCache(Generic[_Source]):
    """Share a bounded cache of decoded PIL image pixels with DataLoader workers.

    Open this context before starting workers, and finish using the loader
    before exiting. Images that do not fit are decoded on access. Each read
    returns an independent image, so transforms belong after the cache lookup.

    Set max_size to bound the decoded dimensions before caching and on a miss.
    The resize preserves aspect ratio and leaves smaller images at their size.

    The default opener is Pillow's Image.open. A custom opener takes a source
    and returns a PIL image. The cache closes that image after use. When using
    spawned workers, the sources and opener must be picklable.
    """

    def __init__(
        self,
        sources: Iterable[_Source],
        *,
        max_bytes: int,
        mode: Literal["L", "RGB", "RGBA"] = "RGB",
        open_image: Callable[[_Source], Image] | None = None,
        max_size: tuple[int, int] | None = None,
    ) -> None:
        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("max_bytes must be a nonnegative integer.")
        if mode not in _BYTES_PER_PIXEL:
            raise ValueError("mode must be L, RGB, or RGBA.")
        if max_size is not None and (
            not isinstance(max_size, tuple) or len(max_size) != 2
            or any(type(dimension) is not int or dimension < 1 for dimension in max_size)
        ):
            raise ValueError("max_size must be a (width, height) tuple of positive integers.")
        self._sources = tuple(sources)
        self._budget = max_bytes
        self._mode = mode
        self._opener = open_image
        self._max_size = max_size
        self._entries: dict[int, _Entry] = {}
        self._memory: SharedMemory | None = None
        self._name: str | None = None
        self._owner_pid: int | None = None
        self._size = 0

    def __len__(self) -> int:
        return len(self._sources)

    @property
    def cached_images(self) -> int:
        return len(self._entries)

    @property
    def cached_bytes(self) -> int:
        return self._size

    def _open(self, source: _Source):
        opener = self._opener if self._opener is not None else _pillow().open
        return opener(source)

    def _target_size(self, size: tuple[int, int]) -> tuple[int, int]:
        if self._max_size is None:
            return size
        width, height = size
        max_width, max_height = self._max_size
        if width <= max_width and height <= max_height:
            return size
        if width * max_height >= height * max_width:
            return max_width, max(1, round(height * max_width / width))
        return max(1, round(width * max_height / height)), max_height

    def _decode(self, source: _Source) -> Image:
        with self._open(source) as original:
            decoded = original.convert(self._mode)
        size = self._target_size(decoded.size)
        if size != decoded.size:
            decoded = decoded.resize(size)
        decoded.info.clear()
        return decoded

    def __enter__(self) -> DecodedImageCache[_Source]:
        if self._owner_pid is not None:
            raise RuntimeError("The decoded image cache is already open.")
        _pillow()
        budget = self._budget
        # A Linux container may have much less shared memory than system RAM.
        shm_path = Path("/dev/shm")
        if budget and sys.platform == "linux" and shm_path.is_dir():
            budget = min(budget, disk_usage(shm_path).free)

        entries = {}
        offset = 0
        bytes_per_pixel = _BYTES_PER_PIXEL[self._mode]
        for index, source in enumerate(self._sources):
            remaining = budget - offset
            if remaining < bytes_per_pixel:
                break
            with self._open(source) as image:
                width, height = self._target_size(image.size)
            length = width * height * bytes_per_pixel
            if 0 < length <= remaining:
                entries[index] = _Entry(offset, length, (width, height))
                offset += length

        memory = SharedMemory(create=True, size=offset) if entries else None
        try:
            if memory is not None:
                for index, entry in entries.items():
                    with self._decode(self._sources[index]) as image:
                        if image.size != entry.size:
                            raise ValueError(f"Image at index {index} changed dimensions during cache setup.")
                        pixels = image.tobytes()
                    memory.buf[entry.offset:entry.offset + entry.length] = pixels
        except BaseException:
            if memory is not None:
                try:
                    memory.unlink()
                finally:
                    memory.close()
            raise

        self._entries = entries
        self._memory = memory
        self._name = memory.name if memory is not None else None
        self._owner_pid = getpid()
        self._size = offset
        return self

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_memory"] = None
        return state

    def __getitem__(self, index: int) -> Image:
        if self._owner_pid is None:
            raise RuntimeError("Open the decoded image cache with a with block before reading it.")
        index = integer_index(index)
        source = self._sources[index]
        entry = self._entries.get(index % len(self))
        if entry is None:
            return self._decode(source)
        if self._memory is None:
            self._memory = SharedMemory(name=self._name)
        pixels = self._memory.buf[entry.offset:entry.offset + entry.length].tobytes()
        return _pillow().frombytes(self._mode, entry.size, pixels)

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        memory = self._memory
        try:
            if memory is not None:
                try:
                    if self._owner_pid == getpid():
                        memory.unlink()
                finally:
                    memory.close()
        finally:
            self._entries = {}
            self._memory = None
            self._name = None
            self._owner_pid = None
            self._size = 0
