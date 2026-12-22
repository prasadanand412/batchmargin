from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager, ExitStack
from dataclasses import dataclass
import json
import mmap
from os import getpid
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from threading import Event, RLock, Thread
from time import perf_counter
from typing import TYPE_CHECKING

from .image_cache import DecodedImageCache, _BYTES_PER_PIXEL, _pillow

if TYPE_CHECKING:
    from PIL.Image import Image


def _positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer.")


def _shard_path(folder: Path, shard: int) -> Path:
    return folder / f"{shard:06d}.bin"


@dataclass(frozen=True)
class PackedCacheConfig:
    shard_bytes: int = 64 * 2**20
    max_open_mappings: int = 2

    def __post_init__(self):
        _positive(self.shard_bytes, "shard_bytes")
        _positive(self.max_open_mappings, "max_open_mappings")


class PackedImageCache:
    """Read losslessly stored PIL pixels with a process-local LRU of read-only mappings."""

    def __init__(self, directory: str | Path, *, max_open_mappings: int = 2) -> None:
        _positive(max_open_mappings, "max_open_mappings")
        self.directory = Path(directory).resolve()
        self._max_open_mappings = max_open_mappings
        manifest = self.directory / "index.json"
        index = json.loads(manifest.read_text(encoding="utf-8"))
        if index.get("version") != 1 or index.get("mode") not in _BYTES_PER_PIXEL:
            raise ValueError("Unsupported packed image cache index.")
        self.mode = index["mode"]
        self._entries = tuple(tuple(row) for row in index["entries"])
        sizes: list[int] = []
        for shard, offset, width, height in self._entries:
            if (any(type(value) is not int for value in (shard, offset, width, height))
                    or not 0 <= shard <= len(sizes) or min(width, height) < 1):
                raise ValueError("Invalid packed image entry.")
            if shard == len(sizes):
                sizes.append(0)
            if offset != sizes[shard]:
                raise ValueError("Invalid packed image offset.")
            sizes[shard] += width * height * _BYTES_PER_PIXEL[self.mode]
        if not sizes or any(_shard_path(self.directory, shard).stat().st_size != size
                            for shard, size in enumerate(sizes)):
            raise ValueError("Packed image cache is empty or contains an incomplete shard.")
        self.disk_bytes = sum(sizes) + manifest.stat().st_size
        self.shard_count = len(sizes)
        self._maps: OrderedDict[int, mmap.mmap] = OrderedDict()
        self._lock = RLock()
        self._pid = getpid()

    @classmethod
    def build(
        cls, sources, directory: str | Path, *, config: PackedCacheConfig = PackedCacheConfig(),
        mode="RGB", open_image=None, max_size=None,
    ) -> PackedImageCache:
        """Decode ordered sources once and write a new cache directory on disk."""
        destination = Path(directory).resolve()
        if destination.exists():
            raise FileExistsError(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with (TemporaryDirectory(prefix=".packed-", dir=destination.parent) as scratch,
              DecodedImageCache(sources, max_bytes=0, mode=mode, open_image=open_image, max_size=max_size) as decoded,
              ExitStack() as files):
            if not len(decoded):
                raise ValueError("Provide at least one image to cache.")
            staging = Path(scratch) / "cache"
            staging.mkdir()
            entries = []
            stream = None
            shard = -1
            for image in decoded:
                with image:
                    width, height = image.size
                    size = width * height * _BYTES_PER_PIXEL[mode]
                    if size > config.shard_bytes:
                        raise ValueError("A decoded image exceeds shard_bytes. Increase the shard size or set max_size.")
                    if stream is None or stream.tell() + size > config.shard_bytes:
                        files.close()
                        shard += 1
                        stream = files.enter_context(_shard_path(staging, shard).open("wb"))
                    entries.append((shard, stream.tell(), width, height))
                    stream.write(image.tobytes())
            files.close()
            (staging / "index.json").write_text(
                json.dumps({"version": 1, "mode": mode, "entries": entries}, separators=(",", ":")),
                encoding="utf-8",
            )
            if destination.exists():
                raise FileExistsError(destination)
            staging.rename(destination)
        return cls(destination, max_open_mappings=config.max_open_mappings)

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def open_mappings(self) -> int:
        return len(self._maps)

    @property
    def max_open_mappings(self) -> int:
        return self._max_open_mappings

    def __getitem__(self, index: int) -> Image:
        shard, offset, width, height = self._entries[index]
        if self._pid != getpid():
            # A forked worker owns its copies of the parent's handles.
            self._lock = RLock()
            self.close()
            self._pid = getpid()
        with self._lock:
            if shard not in self._maps:
                if len(self._maps) == self.max_open_mappings:
                    _, oldest = self._maps.popitem(last=False)
                    oldest.close()
                with _shard_path(self.directory, shard).open("rb") as stream:
                    self._maps[shard] = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
            self._maps.move_to_end(shard)
            end = offset + width * height * _BYTES_PER_PIXEL[self.mode]
            pixels = self._maps[shard][offset:end]
        return _pillow().frombytes(self.mode, (width, height), pixels)

    def close(self) -> None:
        """Release this process's mappings. A subsequent read can reopen them."""
        with self._lock:
            while self._maps:
                _, mapping = self._maps.popitem()
                mapping.close()

    def __enter__(self) -> PackedImageCache:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def __getstate__(self):
        return {name: value for name, value in vars(self).items() if name not in ("_maps", "_lock")}

    def __setstate__(self, state):
        vars(self).update(state)
        self._maps = OrderedDict()
        self._lock = RLock()
        self._pid = getpid()


@dataclass(frozen=True)
class PackedCacheTrial:
    images_per_second: float
    peak_rss_bytes: int


@dataclass(frozen=True)
class PackedCacheResult:
    config: PackedCacheConfig
    trials: tuple[PackedCacheTrial, ...]
    fits: bool

    @property
    def median_images_per_second(self) -> float:
        return median(row.images_per_second for row in self.trials)


@dataclass(frozen=True)
class PackedCacheReport:
    ram_budget_bytes: int
    results: tuple[PackedCacheResult, ...]
    recommended: PackedCacheConfig | None


def _run_trial(opener, cache, process, psutil) -> tuple[PackedCacheTrial, int]:
    def rss():
        total = 0
        for entry in (process, *process.children(recursive=True)):
            try:
                total += entry.memory_info().rss
            except psutil.NoSuchProcess:
                continue
        return total

    stop = Event()
    peak = rss()
    error = None

    def sample():
        nonlocal peak, error
        try:
            while not stop.wait(.025):
                peak = max(peak, rss())
        except Exception as exc:
            error = exc

    watcher = Thread(target=sample, daemon=True)
    watcher.start()
    try:
        with opener(cache) as run:
            start = perf_counter()
            images = run()
            elapsed = perf_counter() - start
            _positive(images, "timed image count")
            last = rss()
    finally:
        stop.set()
        watcher.join()
    if error is not None:
        raise error
    return PackedCacheTrial(images / elapsed, max(peak, last)), images


def tune_packed_image_cache(
    sources, directory: str | Path, configs: Iterable[PackedCacheConfig],
    make_trial: Callable[[PackedImageCache], AbstractContextManager[Callable[[], int]]],
    *, ram_budget_bytes: int, repeats: int = 3, mode="RGB", open_image=None, max_size=None,
) -> PackedCacheReport:
    """Pick the fastest median trial rate whose sampled process-tree RSS fits every repeat.

    The trial context sets up and shuts down its workers; its timed callable
    processes a fixed workload, synchronizes any GPU work, and returns image count.
    The RAM budget is a sampled selection gate. It does not limit OS memory.
    """
    try:
        import psutil
    except ImportError as exc:
        raise RuntimeError("Install BatchMargin's image-tuning extra to sample process RAM.") from exc

    _positive(ram_budget_bytes, "ram_budget_bytes")
    _positive(repeats, "repeats")
    configs = tuple(configs)
    if not configs or len(set(configs)) != len(configs):
        raise ValueError("Provide distinct packed cache configs.")
    sources = tuple(sources)
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    process = psutil.Process()
    results: dict[PackedCacheConfig, list[PackedCacheTrial]] = {config: [] for config in configs}
    expected = None
    with TemporaryDirectory(prefix=".packed-tune-", dir=root) as scratch:
        paths = {}
        for config in configs:
            if config.shard_bytes not in paths:
                path = Path(scratch) / str(config.shard_bytes)
                with PackedImageCache.build(sources, path, config=config, mode=mode,
                                            open_image=open_image, max_size=max_size):
                    paths[config.shard_bytes] = path
        for repeat in range(repeats):
            offset = repeat % len(configs)
            for config in configs[offset:] + configs[:offset]:
                with PackedImageCache(paths[config.shard_bytes], max_open_mappings=config.max_open_mappings) as cache:
                    trial, count = _run_trial(make_trial, cache, process, psutil)
                if expected is None:
                    expected = count
                if count != expected:
                    raise ValueError("Every trial must time the same number of images.")
                results[config].append(trial)
    rows = tuple(PackedCacheResult(config, tuple(trials), all(t.peak_rss_bytes <= ram_budget_bytes for t in trials))
                 for config, trials in results.items())
    fastest = max((row for row in rows if row.fits), key=lambda row: row.median_images_per_second, default=None)
    return PackedCacheReport(ram_budget_bytes, rows, fastest.config if fastest else None)
