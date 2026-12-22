from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from batchmargin import PackedCacheConfig, PackedCacheTrial, PackedImageCache, tune_packed_image_cache

try:
    from PIL import Image
except ImportError:
    Image = None


class WorkerReads(torch.utils.data.Dataset):
    def __init__(self, cache):
        self.cache = cache

    def __len__(self):
        return len(self.cache)

    def __getitem__(self, index):
        with self.cache[index] as image:
            return image.getpixel((0, 0)), self.cache.open_mappings


@unittest.skipIf(Image is None, "Pillow is optional")
class PackedImageCacheTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.sources = []
        for index in range(6):
            source = self.root / f"{index}.png"
            Image.new("L", (4, 4), index + 11).save(source)
            self.sources.append(source)

    def test_reopens_exact_pixels_and_limits_mappings_with_spawn(self):
        directory = self.root / "packed"
        with PackedImageCache.build(self.sources, directory, config=PackedCacheConfig(16, 1), mode="L") as cache:
            self.assertEqual(cache.shard_count, 6)
        for source in self.sources:
            source.unlink()
        with PackedImageCache(directory, max_open_mappings=1) as cache:
            cache[0].putpixel((0, 0), 0)
            self.assertEqual(cache[0].getpixel((0, 0)), 11)
            loader = torch.utils.data.DataLoader(
                WorkerReads(cache), batch_size=2, num_workers=2, multiprocessing_context="spawn",
            )
            rows = list(loader)
            self.assertEqual(torch.cat([batch[0] for batch in rows]).tolist(), list(range(11, 17)))
            self.assertEqual(torch.cat([batch[1] for batch in rows]).tolist(), [1] * 6)
        self.assertEqual(cache.open_mappings, 0)

    def test_failing_build_leaves_destination_available_for_retry(self):
        destination = self.root / "packed"
        with self.assertRaisesRegex(ValueError, "exceeds shard_bytes"):
            PackedImageCache.build(self.sources, destination, config=PackedCacheConfig(12), mode="L")
        self.assertFalse(destination.exists())
        with PackedImageCache.build(self.sources, destination, config=PackedCacheConfig(16), mode="L"):
            with self.assertRaises(FileExistsError):
                PackedImageCache.build(self.sources, destination)

    def test_tuner_uses_fastest_all_round_fit_and_leaves_no_temporary_caches(self):
        first, fast, over = (PackedCacheConfig(16, count) for count in (1, 2, 3))
        readings = {
            1: iter((PackedCacheTrial(12, 100), PackedCacheTrial(12, 80))),
            2: iter((PackedCacheTrial(14, 100), PackedCacheTrial(16, 98))),
            3: iter((PackedCacheTrial(20, 101), PackedCacheTrial(20, 99))),
        }

        @contextmanager
        def opener(cache):
            self.assertEqual(cache[2].getpixel((0, 0)), 13)
            yield lambda: 6

        def fake_trial(make_trial, cache, process, psutil):
            with make_trial(cache) as run:
                return next(readings[cache.max_open_mappings]), run()

        scratch = self.root / "tuning"
        with patch.dict("sys.modules", {"psutil": type("Sample", (), {"Process": object})}):
            with patch("batchmargin.packed_image_cache._run_trial", side_effect=fake_trial):
                report = tune_packed_image_cache(
                    self.sources, scratch, (first, fast, over), opener, ram_budget_bytes=100, repeats=2, mode="L",
                )
        self.assertEqual(report.recommended, fast)
        self.assertEqual([row.fits for row in report.results], [True, True, False])
        self.assertEqual(list(scratch.iterdir()), [])
