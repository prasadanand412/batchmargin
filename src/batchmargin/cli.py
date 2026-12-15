import argparse
import json
import platform
import sys
from contextlib import contextmanager, nullcontext, redirect_stdout
from dataclasses import asdict
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from math import isfinite
from pathlib import Path

from .cuda import find_batch_size
from .dataloader import LoaderConfig
from .precision import tune_precision
from .preflight import DEFAULT_MIN_LOSS_DROP, PreflightReport, PreflightWorkload, run_preflight
from .reporting import compare_preflight_reports, render_preflight_markdown

MIB = 1024 ** 2


def _document(command: str, ok: bool, report: dict | None = None, error: str | None = None) -> dict:
    return {"schema_version": 1, "command": command, "ok": ok, "error": error, "report": report}


def _print_json(command: str, ok: bool, report: dict | None = None, error: str | None = None) -> None:
    print(json.dumps(_document(command, ok, report, error), allow_nan=False))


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


def _demo_workload(device: str) -> PreflightWorkload:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    rng = torch.Generator().manual_seed(42)
    labels = torch.arange(1024) % 2
    beats = torch.randn(len(labels), 1, 256, generator=rng) * 0.25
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
        ).to(device)
        return model, torch.optim.AdamW(model.parameters(), lr=0.02)

    def make_batch(size):
        return beats[:size].to(device), labels[:size].to(device)

    def batch_loss(model, batch):
        inputs, targets = batch
        return nn.functional.cross_entropy(
            model(inputs.to(device, non_blocking=True)),
            targets.to(device, non_blocking=True),
        )

    def make_loader(size, config):
        return DataLoader(
            dataset, batch_size=size, num_workers=config.num_workers,
            pin_memory=config.pin_memory, drop_last=True,
        )

    return PreflightWorkload.from_training(
        make_state=make_state, make_batch=make_batch, loss=batch_loss, make_loader=make_loader,
    )


@contextmanager
def _workload_factory(reference: str):
    source, separator, attribute = reference.rpartition(":")
    if not separator or not source or not attribute.isidentifier():
        raise ValueError("Use workload.py:factory or package.module:factory.")

    file = Path(source).resolve() if source.lower().endswith(".py") else None
    directory = file.parent if file else Path.cwd()
    added_module = None
    original_path = sys.path[:]
    sys.path.insert(0, str(directory))
    try:
        if file:
            if not file.is_file():
                raise ValueError(f"Workload file does not exist: {file}")
            if not file.stem.isidentifier():
                raise ValueError("The workload filename must be a valid Python module name.")
            if file.stem in sys.modules:
                raise ValueError(f"Module name {file.stem!r} is already in use. Choose a distinct filename.")
            spec = spec_from_file_location(file.stem, file)
            if spec is None or spec.loader is None:
                raise ValueError(f"Could not load workload file: {file}")
            module = module_from_spec(spec)
            sys.modules[spec.name] = module
            added_module = spec.name
            spec.loader.exec_module(module)
        else:
            if not all(part.isidentifier() for part in source.split(".")):
                raise ValueError("Use workload.py:factory or package.module:factory.")
            module = import_module(source)
        factory = getattr(module, attribute, None)
        if not callable(factory):
            raise ValueError(f"Workload factory {attribute!r} is missing or not callable.")
        yield factory
    finally:
        sys.path[:] = original_path
        if added_module is not None:
            sys.modules.pop(added_module, None)


def _preflight_command(args: argparse.Namespace) -> int:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Install CUDA-enabled PyTorch before running preflight.") from exc

    structured = args.json or args.markdown
    with redirect_stdout(sys.stderr) if structured else nullcontext():
        target = torch.device(args.device)
        if target.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("Preflight requires an available CUDA device.")
        if target.index is None:
            target = torch.device("cuda", torch.cuda.current_device())
        device = str(target)
        if not args.workload and (args.precision is not None or args.sample_shape is not None):
            raise ValueError("--precision and --sample-shape describe custom workloads only.")
        if args.sample_shape and any(size < 1 for size in args.sample_shape):
            raise ValueError("--sample-shape must contain positive dimensions.")
        if not isfinite(args.min_loss_drop) or not 0 <= args.min_loss_drop <= 1:
            raise ValueError("--min-loss-drop must be a finite fraction between 0 and 1.")
        if args.min_throughput is not None and (
            not isfinite(args.min_throughput) or args.min_throughput <= 0
        ):
            raise ValueError("--min-throughput must be a finite positive number.")
        cap = max(args.batch_sizes) if args.cap is None else args.cap
        if not args.workload and cap > 512:
            raise ValueError("The synthetic workload supports batch sizes up to 512.")
        loader_configs = [
            LoaderConfig(workers, pin_memory)
            for workers in args.loader_workers
            for pin_memory in (False, True)
        ]
        settings = dict(
            cap=cap, headroom=args.headroom, check_steps=args.check_steps, probe_steps=args.probe_steps,
            warmup_steps=args.warmup_steps, measured_steps=args.measured_steps, repeats=args.repeats,
            verify_steps=args.verify_steps,
        )
        factory_context = _workload_factory(args.workload) if args.workload else nullcontext(_demo_workload)
        try:
            with factory_context as factory:
                workload = factory(device=device)
                if not isinstance(workload, PreflightWorkload):
                    raise ValueError("The workload factory must return a PreflightWorkload.")
                report = run_preflight(workload, args.batch_sizes, loader_configs, device=device, **settings)
        except Exception as exc:
            if not args.workload:
                raise
            raise RuntimeError(f"Workload {args.workload}: {type(exc).__name__}: {exc}") from exc
        label = torch.cuda.get_device_name(target)
        context = None
        if structured:
            context = {
                "workload_id": args.workload_id or ("batchmargin-synthetic-ecg-v2" if not args.workload else None),
                "gpu": label, "device": device,
                "os": platform.platform(), "python": platform.python_version(), "pytorch": str(torch.__version__),
                "backend": "rocm" if torch.version.hip else "cuda",
                "backend_version": torch.version.hip or torch.version.cuda,
                "precision": args.precision or ("fp32" if not args.workload else None),
                "sample_shape": args.sample_shape or ([1, 256] if not args.workload else None),
                "settings": {**settings, "batch_sizes": args.batch_sizes, "loader_workers": args.loader_workers},
            }

    return _show_preflight_report(
        report, label, json_output=args.json, markdown=args.markdown, minimum=args.min_throughput, context=context,
        min_loss_drop=args.min_loss_drop, fail_on_warning=args.fail_on_warning,
    )


def _show_preflight_report(
    report: PreflightReport, device_label: str, *, json_output: bool, markdown: bool = False,
    minimum: float | None = None, context: dict | None = None,
    min_loss_drop: float = DEFAULT_MIN_LOSS_DROP, fail_on_warning: bool = False,
) -> int:
    warnings = report.warnings(min_loss_drop)
    best = report.loader.best_result if report.loader else None
    error = report.failure_reason
    observed = best.median_samples_per_second if best else None
    threshold = None
    if minimum is not None:
        passed = observed is not None and observed >= minimum
        threshold = {"minimum_samples_per_second": minimum, "observed_samples_per_second": observed, "passed": passed}
        if observed is not None and not passed and not error:
            error = f"Median loader throughput {observed:.3g} samples/s is below the required {minimum:.3g} samples/s."
    warning_failure = bool(not error and fail_on_warning and warnings)
    if warning_failure:
        error = "Preflight produced warnings and --fail-on-warning was set."
    ok = error is None
    if json_output or markdown:
        payload = asdict(report)
        payload["benchmark_context"] = context
        payload["warnings"] = [asdict(warning) for warning in warnings]
        one_batch = payload["one_batch"]
        one_batch["losses"] = [value if isfinite(value) else None for value in report.one_batch.losses]
        one_batch["observed_loss_change"] = report.one_batch.observed_loss_change
        one_batch["relative_loss_drop"] = report.one_batch.relative_loss_drop
        one_batch["min_relative_loss_drop"] = min_loss_drop
        one_batch["trainable_without_gradients"] = report.one_batch.trainable_without_gradients
        payload["best_loader"] = asdict(best.config) if best else None
        payload["loader_diagnosis"] = asdict(report.loader.diagnosis) if report.loader else None
        if threshold is not None:
            payload["throughput_check"] = threshold
        if markdown:
            print(render_preflight_markdown(_document("preflight", ok, payload, error)))
        else:
            _print_json("preflight", ok, payload, error=error)
    else:
        print(f"BatchMargin preflight | {device_label}")
        print(report.summary(min_relative_loss_drop=min_loss_drop))
        if warning_failure:
            print(error)
        if threshold is not None:
            if threshold["passed"]:
                print(f"Throughput check passed at {observed:.3g} samples/s (minimum {minimum:.3g}).")
            else:
                print(f"Throughput check failed. {error}")
    return 0 if ok else 1


def _compare_command(args: argparse.Namespace) -> int:
    try:
        reports = [json.loads(path.read_text(encoding="utf-8-sig")) for path in (args.baseline, args.candidate)]
    except OSError as exc:
        raise ValueError(f"Could not read a report: {exc}") from exc
    comparison = compare_preflight_reports(*reports, max_regression=args.max_regression)
    gate = comparison.get("regression_check")
    error = None
    if gate is not None and not gate["passed"]:
        error = (
            f"{len(gate['failures'])} comparison rows exceeded the {args.max_regression:.1%} regression limit."
            if gate["assessed_rows"] else "The regression gate needs at least two trials per report in a matching row."
        )
    if args.json:
        _print_json("compare", error is None, comparison, error)
        return int(error is not None)

    before, after = (comparison[key] for key in ("baseline_context", "candidate_context"))
    print(f"Baseline: {before.get('gpu')} | PyTorch {before.get('pytorch')}")
    print(f"Candidate: {after.get('gpu')} | PyTorch {after.get('pytorch')}")
    print(f"Workload: {before['workload_id']}")
    for key, values in comparison["environment_differences"].items():
        print(f"Environment differs ({key}): {values['baseline']} -> {values['candidate']}")

    def show(label, row):
        old_min, old_max = row["baseline_range"]
        new_min, new_max = row["candidate_range"]
        signal = row["signal"].replace("_", " ")
        print(
            f"{label}: {row['baseline_samples_per_second']:.1f} to "
            f"{row['candidate_samples_per_second']:.1f} samples/s ({row['relative_change']:+.1%}) "
            f"| trial ranges {old_min:.1f}-{old_max:.1f} to {new_min:.1f}-{new_max:.1f} | {signal}"
        )

    for row in comparison["batches"]:
        show(f"Batch {row['batch_size']}", row)
    if comparison["loaders"]:
        print(f"Loader comparison at batch {comparison['loader_batch']}:")
        for row in comparison["loaders"]:
            config = row["config"]
            show(f"  {config['num_workers']} workers, pin_memory={config['pin_memory']}", row)
    if gate is not None:
        print(error or f"Regression gate passed ({gate['assessed_rows']} rows assessed).")
    return int(error is not None)


def _precision_command(args: argparse.Namespace) -> int:
    with redirect_stdout(sys.stderr) if args.json else nullcontext():
        try:
            with _workload_factory(args.workload) as factory:
                workload = factory(device=args.device, batch_size=args.batch_size)
                if callable(workload):
                    make_run, evaluate_quality = workload, None
                elif isinstance(workload, tuple) and len(workload) == 2 and all(map(callable, workload)):
                    make_run, evaluate_quality = workload
                else:
                    raise ValueError("Return make_run or (make_run, evaluate_quality) from the factory.")
                quality_settings = {"quality_seeds": tuple(args.quality_seeds)} if args.quality_seeds else {}
                report = tune_precision(
                    make_run, batch_size=args.batch_size, budget_bytes=args.budget_mib * MIB,
                    device=args.device, warmup_steps=args.warmup_steps, measured_steps=args.measured_steps,
                    repeats=args.repeats, min_gradient_cosine=args.min_gradient_cosine,
                    max_relative_gradient_error=args.max_relative_gradient_error, evaluate_quality=evaluate_quality,
                    quality_rule=args.quality_rule, quality_margin=args.quality_margin, **quality_settings,
                )
        except Exception as exc:
            raise RuntimeError(f"Workload {args.workload}: {type(exc).__name__}: {exc}") from exc
    ok = report.recommended is not None
    if args.json:
        _print_json("precision", ok, asdict(report), None if ok else "No eligible precision mode.")
    else:
        print(report.summary())
    return int(not ok)


def main() -> int:
    parser = argparse.ArgumentParser(description="Check and tune PyTorch training on CUDA.")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Run the synthetic PyTorch demo")
    demo.add_argument("--device", default="cuda:0")
    demo.add_argument("--cap", type=int, default=32)
    demo.add_argument("--headroom", type=float, default=0.15)
    preflight = commands.add_parser("preflight", help="Run all four checks on a synthetic or custom workload")
    preflight.add_argument("workload", nargs="?", help="Python file or importable module and factory, e.g. workload.py:make_workload")
    preflight.add_argument("--device", default="cuda:0")
    preflight.add_argument("--batch-sizes", nargs="+", type=int, default=[8, 16, 32, 64], help="candidate batch sizes")
    preflight.add_argument("--cap", type=int, help="largest batch to probe (default: largest candidate)")
    preflight.add_argument("--headroom", type=float, default=0.15)
    preflight.add_argument("--loader-workers", nargs="+", type=int, default=[0], help="worker counts to test with and without pinning")
    preflight.add_argument("--check-steps", type=int, default=20)
    preflight.add_argument("--probe-steps", type=int, default=3)
    preflight.add_argument("--warmup-steps", type=int, default=3)
    preflight.add_argument("--measured-steps", type=int, default=10)
    preflight.add_argument("--min-loss-drop", type=float, default=DEFAULT_MIN_LOSS_DROP, help="minimum relative one-batch loss drop")
    preflight.add_argument("--fail-on-warning", action="store_true", help="fail preflight on advisory warnings")
    preflight.add_argument("--repeats", type=int, default=3)
    preflight.add_argument("--verify-steps", type=int, default=0, help="optional fixed-batch memory-growth steps (at least 6)")
    preflight.add_argument("--min-throughput", type=float, help="required median loader samples per second")
    preflight.add_argument("--workload-id", help="stable label for the workload and data revision")
    preflight.add_argument("--precision", help="record the workload precision without changing how it runs")
    preflight.add_argument("--sample-shape", nargs="+", type=int, help="record input dimensions excluding the batch")
    formats = preflight.add_mutually_exclusive_group()
    formats.add_argument("--json", action="store_true", help="Print a versioned JSON report")
    formats.add_argument("--markdown", action="store_true", help="Print a shareable Markdown report")
    demo.add_argument("--json", action="store_true", help="Print a versioned JSON report")
    precision = commands.add_parser("precision", help="Tune CUDA training precision on a custom workload")
    precision.add_argument("workload", help="Python file or module and factory, e.g. workload.py:make_workload")
    precision.add_argument("--device", default="cuda:0")
    precision.add_argument("--batch-size", type=int, required=True)
    precision.add_argument("--budget-mib", type=int, required=True, help="absolute peak PyTorch reserved MiB")
    precision.add_argument("--warmup-steps", type=int, default=3)
    precision.add_argument("--measured-steps", type=int, default=10)
    precision.add_argument("--repeats", type=int, default=4)
    precision.add_argument("--min-gradient-cosine", type=float)
    precision.add_argument("--max-relative-gradient-error", type=float)
    precision.add_argument("--quality-seeds", nargs="+", type=int)
    precision.add_argument("--quality-margin", type=float, default=.01)
    precision.add_argument("--quality-rule", choices=("noninferiority", "equivalence"), default="noninferiority")
    precision.add_argument("--json", action="store_true", help="Print a versioned JSON report")
    compare = commands.add_parser("compare", help="Compare compatible preflight JSON reports")
    compare.add_argument("baseline", type=Path)
    compare.add_argument("candidate", type=Path)
    compare.add_argument("--max-regression", type=float, help="maximum relative regression after accounting for trial ranges (0.05 means 5%%)")
    compare.add_argument("--json", action="store_true", help="Print a versioned JSON report")
    args = parser.parse_args()
    try:
        if args.command == "preflight":
            return _preflight_command(args)
        if args.command == "precision":
            return _precision_command(args)
        if args.command == "compare":
            return _compare_command(args)
        return run_demo(args.device, args.cap, args.headroom, json_output=args.json)
    except (RuntimeError, ValueError) as exc:
        if args.json:
            _print_json(args.command, False, error=str(exc))
            return 1
        if getattr(args, "markdown", False):
            print(render_preflight_markdown(_document(args.command, False, error=str(exc))))
            return 1
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    raise SystemExit(main())
