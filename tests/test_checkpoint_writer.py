from collections import OrderedDict
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
import unittest
from unittest.mock import patch

import torch

from batchmargin import BackgroundCheckpointWriter
from batchmargin import checkpoint_writer


class BackgroundCheckpointTests(unittest.TestCase):
    def test_cpu_snapshot_budget_views_and_metadata(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "training.pt"
            original = torch.arange(12).view(3, 4)
            model = OrderedDict(weight=original, column=original[:, 1])
            model._metadata = {"": {"version": 1}}
            payload = original.untyped_storage().nbytes()
            with BackgroundCheckpointWriter(max_bytes=payload - 1) as writer:
                with patch("torch.UntypedStorage.clone", side_effect=AssertionError("allocated early")):
                    with self.assertRaisesRegex(MemoryError, "above"):
                        writer.save({"model": model}, path)
            self.assertFalse(path.exists())
            with BackgroundCheckpointWriter(max_bytes=payload) as writer:
                writer.save({"model": model, "step": 5}, path)
                original.zero_()
                model._metadata[""]["version"] = 2
            saved = torch.load(path, weights_only=True)
            self.assertEqual(saved["model"]._metadata, {"": {"version": 1}})
            self.assertTrue(torch.equal(saved["model"]["weight"], torch.arange(12).view(3, 4)))
            self.assertEqual(saved["model"]["column"].stride(), (4,))
            saved["model"]["column"].zero_()
            self.assertEqual(saved["model"]["weight"][:, 1].count_nonzero().item(), 0)
            with self.assertRaises(RuntimeError):
                writer.save({}, path)

    def test_second_snapshot_waits_for_first_write(self):
        starts = []
        entered, release, submitted = Event(), Event(), Event()
        errors = []
        stage = checkpoint_writer._snapshot
        write = checkpoint_writer._write_checkpoint

        def wait_write(state, path):
            if state["step"] == 1:
                entered.set()
                if not release.wait(5):
                    raise TimeoutError("test did not release the first save")
            write(state, path)

        def record_stage(state, cap):
            starts.append(state["step"])
            return stage(state, cap)

        with TemporaryDirectory() as directory:
            path = Path(directory) / "training.pt"
            with patch.object(checkpoint_writer, "_write_checkpoint", wait_write), patch.object(
                checkpoint_writer, "_snapshot", record_stage
            ), BackgroundCheckpointWriter(max_bytes=8) as writer:
                writer.save({"step": 1}, path)
                self.assertTrue(entered.wait(5))

                def submit_next():
                    try:
                        submitted.set()
                        writer.save({"step": 2}, path)
                    except Exception as exc:
                        errors.append(exc)

                thread = Thread(target=submit_next)
                thread.start()
                try:
                    self.assertTrue(submitted.wait(5))
                    thread.join(.05)
                    self.assertTrue(thread.is_alive())
                    self.assertEqual(starts, [1])
                finally:
                    release.set()
                    thread.join(5)
                writer.flush()
                self.assertEqual(errors, [])
                self.assertEqual(starts, [1, 2])
            self.assertEqual(torch.load(path, weights_only=True), {"step": 2})

    def test_failed_write_keeps_previous_checkpoint(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "training.pt"
            with BackgroundCheckpointWriter(max_bytes=0) as writer:
                writer.save({"step": 1}, path)
                writer.flush()

                def fail_after_write(state, file):
                    file.write(b"partial")
                    raise OSError("disk error")

                with patch("torch.save", fail_after_write):
                    writer.save({"step": 2}, path)
                    with self.assertRaisesRegex(OSError, "disk error"):
                        writer.flush()
                self.assertEqual(list(root.iterdir()), [path])
                self.assertEqual(torch.load(path, weights_only=True), {"step": 1})

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "BF16 CUDA required")
    def test_cuda_fused_adamw_and_rng_resume_exactly(self):
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(82)

            def create():
                model = torch.nn.Linear(8, 4, device="cuda")
                return model, torch.optim.AdamW(model.parameters(), fused=True)

            def update(model, optimizer):
                optimizer.zero_grad()
                for _ in range(2):
                    inputs = torch.randn(8, 8, device="cuda")
                    multiplier = torch.rand(())
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss = model(inputs).float().square().mean() * multiplier / 2
                    loss.backward()
                optimizer.step()

            model, opt = create()
            update(model, opt)
            with TemporaryDirectory() as directory:
                path = Path(directory) / "training.pt"
                with BackgroundCheckpointWriter(max_bytes=2**20) as writer:
                    writer.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                                 "cpu_rng": torch.random.get_rng_state(),
                                 "cuda_rng": torch.cuda.get_rng_state()}, path)
                    update(model, opt)
                checkpoint = torch.load(path, map_location="cpu", weights_only=True)
                resumed, resumed_opt = create()
                resumed.load_state_dict(checkpoint["model"])
                resumed_opt.load_state_dict(checkpoint["optimizer"])
                torch.random.set_rng_state(checkpoint["cpu_rng"])
                torch.cuda.set_rng_state(checkpoint["cuda_rng"])
                update(resumed, resumed_opt)
                torch.testing.assert_close(resumed.state_dict(), model.state_dict(), atol=0, rtol=0)
                torch.testing.assert_close(resumed_opt.state_dict(), opt.state_dict(), atol=0, rtol=0)
