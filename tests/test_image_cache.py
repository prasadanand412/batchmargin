from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from batchmargin import DecodedImageCache

try:
    from PIL import Image
except ImportError:
    Image = None


def pixel_values(images):
    return [image.getpixel((0, 0)) for image in images]


@unittest.skipIf(Image is None, "Pillow is optional")
class DecodedImageCacheTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        directory = temporary.name
        self.paths = []
        for index, size in enumerate(((8, 8), (2, 2), (3, 2), (1, 1))):
            path = Path(directory) / f"{index}.png"
            Image.new("L", size, index + 10).save(path)
            self.paths.append(path)

    def test_partial_cache_skips_oversize_images_and_matches_disk_fallback(self):
        with DecodedImageCache(self.paths, max_bytes=10, mode="L") as cache:
            self.assertEqual((cache.cached_images, cache.cached_bytes), (2, 10))
            self.assertEqual(pixel_values(cache), [10, 11, 12, 13])
            self.paths[1].unlink()
            self.assertEqual(cache[1].getpixel((0, 0)), 11)
            self.assertEqual(cache[-1].getpixel((0, 0)), 13)
            with self.assertRaises(IndexError):
                cache[-5]

    def test_online_changes_to_returned_image_do_not_change_cached_pixels(self):
        with DecodedImageCache(self.paths, max_bytes=512) as cache:
            original = cache[0]
            original.putpixel((0, 0), (240, 240, 240))
            self.assertEqual(cache[0].getpixel((0, 0)), (10, 10, 10))
        self.assertEqual(original.getpixel((0, 0)), (240, 240, 240))
        with self.assertRaisesRegex(RuntimeError, "with block"):
            cache[0]

    def test_zero_budget_decodes_on_access_and_accepts_custom_openers(self):
        def opener(data):
            return Image.open(BytesIO(data))

        inputs = [path.read_bytes() for path in self.paths]
        with DecodedImageCache(inputs, max_bytes=0, mode="L", open_image=opener) as cache:
            self.assertEqual((cache.cached_images, cache.cached_bytes), (0, 0))
            self.assertEqual(pixel_values(cache), [10, 11, 12, 13])

    def test_resize_counts_output_bytes_and_matches_fallback(self):
        for path, size in zip(self.paths, ((8, 4), (2, 7), (1, 1), (1, 20)), strict=True):
            image = Image.new("L", size)
            image.putdata([pixel % 256 for pixel in range(size[0] * size[1])])
            image.save(path)
        options = {"mode": "L", "max_size": (4, 4)}
        with DecodedImageCache(self.paths, max_bytes=13, **options) as cache:
            self.assertEqual((cache.cached_images, cache.cached_bytes), (3, 13))
            with DecodedImageCache(self.paths, max_bytes=0, **options) as uncached:
                for index, size in enumerate(((4, 2), (1, 4), (1, 1), (1, 4))):
                    with self.subTest(index=index):
                        self.assertEqual(cache[index].size, size)
                        self.assertEqual(cache[index].tobytes(), uncached[index].tobytes())

    def test_rejects_invalid_resize_bounds(self):
        for size in ((0, 8), (8,), (8, True)):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "max_size"):
                DecodedImageCache(self.paths, max_bytes=0, max_size=size)

    def test_spawned_dataloader_workers_read_shared_entries(self):
        with DecodedImageCache(self.paths, max_bytes=74, mode="L") as cache:
            # Remove a cached file before spawning. Its pixels must come from
            # the shared cache, while the last image still loads from disk.
            self.paths[0].unlink()
            loader = torch.utils.data.DataLoader(
                cache, batch_size=2, num_workers=2, multiprocessing_context="spawn",
                collate_fn=pixel_values,
            )
            self.assertEqual(list(loader), [[10, 11], [12, 13]])
