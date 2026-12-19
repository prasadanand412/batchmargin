from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock


def _map_state(value, tensor):
    import torch

    if isinstance(value, torch.Tensor):
        return tensor(value)
    if type(value) in (dict, OrderedDict):
        result = type(value)()
        for key, item in value.items():
            if type(key) not in (str, int, float, bool, bytes, type(None)):
                raise TypeError("Checkpoint keys must be basic scalar values.")
            result[key] = _map_state(item, tensor)
        if isinstance(value, OrderedDict) and hasattr(value, "_metadata"):
            result._metadata = _map_state(value._metadata, tensor)
        return result
    if type(value) in (list, tuple):
        return type(value)(_map_state(item, tensor) for item in value)
    if type(value) in (str, int, float, bool, bytes, type(None), torch.dtype, torch.device):
        return value
    raise TypeError(f"Unsupported checkpoint value: {type(value).__name__}.")


def _snapshot(state, max_bytes):
    import torch

    storages = {}

    def record(tensor):
        if (type(tensor) not in (torch.Tensor, torch.nn.Parameter)
                or tensor.layout != torch.strided or tensor.device.type not in ("cpu", "cuda")
                or tensor.is_quantized or tensor.is_conj() or tensor.is_neg()):
            raise TypeError("Checkpoint tensors must be ordinary dense CPU or CUDA tensors.")
        storage = tensor.untyped_storage()
        storages[storage._cdata] = storage

    _map_state(state, record)
    size = sum(storage.nbytes() for storage in storages.values())
    if size > max_bytes:
        raise MemoryError(f"Checkpoint snapshot needs {size:,} bytes, above the {max_bytes:,}-byte cap.")
    copies = {key: storage.clone() if storage.device.type == "cpu" else storage.cpu()
              for key, storage in storages.items()}

    def restore_view(tensor):
        storage = copies[tensor.untyped_storage()._cdata]
        return torch.empty(0, dtype=tensor.dtype, device="cpu").set_(
            storage, tensor.storage_offset(), tensor.shape, tensor.stride(),
        )

    with torch.inference_mode(False), torch.no_grad():
        return _map_state(state, restore_view)


def _write_checkpoint(state, path):
    import torch

    temporary = None
    try:
        with NamedTemporaryFile(mode="wb", dir=path.parent, prefix=".batchmargin-", suffix=".part",
                                delete=False) as file:
            temporary = Path(file.name)
            torch.save(state, file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class BackgroundCheckpointWriter:
    """Write one training-safe CPU snapshot at a time using torch.save.

    max_bytes caps the unique tensor storage copied to CPU. Python objects,
    serialization buffers and OS disk cache are outside the cap. Call save at
    an optimizer boundary on the training stream. Synchronize other streams
    that write checkpoint tensors before submitting. The caller may continue
    changing training state once save returns.
    """

    def __init__(self, *, max_bytes: int) -> None:
        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("max_bytes must be a nonnegative integer.")
        self._max_bytes = max_bytes
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="batchmargin-checkpoint")
        self._lock = Lock()
        self._pending = None
        self._closed = False

    def __enter__(self) -> BackgroundCheckpointWriter:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def _finish(self) -> None:
        if self._pending is not None:
            pending, self._pending = self._pending, None
            pending.result()

    def save(self, state: dict, path: str | os.PathLike[str]) -> None:
        """Wait for the previous write, capture state, then enqueue disk I/O."""
        destination = Path(path).absolute()
        with self._lock:
            if self._closed:
                raise RuntimeError("This checkpoint writer has closed.")
            self._finish()
            snapshot = _snapshot(state, self._max_bytes)
            self._pending = self._worker.submit(_write_checkpoint, snapshot, destination)

    def flush(self) -> None:
        """Wait for a pending checkpoint and raise any write error."""
        with self._lock:
            self._finish()

    def close(self) -> None:
        """Drain the pending write and shut down the worker."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._finish()
            finally:
                self._worker.shutdown()
