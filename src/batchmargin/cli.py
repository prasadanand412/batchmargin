import argparse
import json
from dataclasses import asdict
from math import isfinite

from .cuda import find_batch_size
from .dataloader import LoaderConfig
from .preflight import PreflightWorkload, run_preflight

MIB = 1024 ** 2


def _print_json(command: str, ok: bool, report: dict | None = None, error: str | None = None) -> None:
    print(json.dumps(
        {"schema_version": 1, "command": command, "ok": ok, "error": error, "report": report},
        allow_nan=False,
    ))


def run_demo(device: str, cap: int, headroom: float, *, json_output: bool = False) -> int:
    try:
        import torch
        from torch import nn
    except ImportError:
        raise RuntimeError("Install CUDA-enabled PyTorch before running the demo.")

    def workload(batch: int) -> None:
        model = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, 3, padding=1),
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters())
        inputs = torch.zeros((batch, 1, 256, 512), device=device)
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            model(inputs).square().mean().backward()
            optimizer.step()

    report = find_batch_size(workload, device=device, cap=cap, headroom=headroom)
    if json_output:
        ok = report.verified_batch is not None
        _print_json("demo", ok, asdict(report), error=None if ok else "No batch verified.")
        return 0 if ok else 1

    for reading in report.readings:
        result = reading.result
        allocated = "—" if result.allocated_bytes is None else f"{result.allocated_bytes / MIB:.1f} MiB"
        reserved = "—" if result.reserved_bytes is None else f"{result.reserved_bytes / MIB:.1f} MiB"
        print(
            f"Batch {reading.batch:>3} | {reading.phase:>19} | {result.status:>11} | "
            f"{allocated} allocated | {reserved} reserved | {result.budget_bytes / MIB:.1f} MiB budget | "
            f"{reading.seconds:.2f}s"
        )
    print(f"Elapsed: {report.seconds:.2f}s | headroom: {report.headroom_bytes / MIB:.1f} MiB | device: {report.device}")
    if report.verified_batch is None:
        print("No batch verified.")
        return 1
    print(f"Verified batch: {report.verified_batch}")
    return 0


def run_preflight_demo(device: str, *, json_output: bool = False) -> int:
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError as exc:
        raise RuntimeError("Install CUDA-enabled PyTorch before running the preflight demo.") from exc

    target = torch.device(device)
    if target.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("The preflight demo requires an available CUDA device.")

    rng = torch.Generator().manual_seed(42)
    labels = torch.arange(512) % 2
    beats = torch.randn(512, 1, 256, generator=rng) * 0.25
    beats += (2 * labels - 1).view(-1, 1, 1)
    dataset = TensorDataset(beats, labels)

    def make_state():
        torch.manual_seed(42)
        model = nn.Sequential(
            nn.Conv1d(1, 16, 5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(16, 2),
        ).to(target)
        return model, torch.optim.AdamW(model.parameters(), lr=0.02)

    def make_batch(size):
        return beats[:size].to(target), labels[:size].to(target)

    def batch_loss(model, batch):
        inputs, targets = batch
        return nn.functional.cross_entropy(
            model(inputs.to(target, non_blocking=True)),
            targets.to(target, non_blocking=True),
        )

    def make_loader(size, config):
        return DataLoader(
            dataset, batch_size=size, num_workers=config.num_workers,
            pin_memory=config.pin_memory, drop_last=True,
        )

    workload = PreflightWorkload.from_training(
        make_state=make_state, make_batch=make_batch, loss=batch_loss, make_loader=make_loader,
    )
    report = run_preflight(
        workload, [8, 16, 32, 64], [LoaderConfig(0), LoaderConfig(0, True)],
        device=str(target), cap=64, check_steps=20, warmup_steps=2, measured_steps=4, repeats=3,
    )
    best_loader = report.loader.best_config if report.loader else None
    ok = best_loader is not None
    if json_output:
        payload = asdict(report)
        payload["one_batch"]["losses"] = [value if isfinite(value) else None for value in report.one_batch.losses]
        payload["best_loader"] = asdict(best_loader) if best_loader is not None else None
        error = None if ok else report.stop_reason or "No loader configuration completed within the VRAM budget."
        _print_json("preflight", ok, payload, error=error)
    else:
        print(f"BatchMargin preflight | {torch.cuda.get_device_name(target)}")
        print(report.summary())
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Check and tune PyTorch training on CUDA.")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Run the synthetic PyTorch demo")
    demo.add_argument("--device", default="cuda:0")
    demo.add_argument("--cap", type=int, default=32)
    demo.add_argument("--headroom", type=float, default=0.15)
    preflight = commands.add_parser("preflight", help="Run all four checks on a synthetic workload")
    preflight.add_argument("--device", default="cuda:0")
    for command in (demo, preflight):
        command.add_argument("--json", action="store_true", help="Print a versioned JSON report")
    args = parser.parse_args()
    try:
        if args.command == "preflight":
            return run_preflight_demo(args.device, json_output=args.json)
        return run_demo(args.device, args.cap, args.headroom, json_output=args.json)
    except (RuntimeError, ValueError) as exc:
        if args.json:
            _print_json(args.command, False, error=str(exc))
            return 1
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    raise SystemExit(main())
