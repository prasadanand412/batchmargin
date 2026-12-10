from __future__ import annotations

import re
from collections.abc import Mapping
from statistics import median


def _escape(value) -> str:
    # Treat labels and errors from workload modules as plain Markdown text.
    return re.sub(r"([\\`*_{}\[\]<>()#+\-.!|])", r"\\\1", " ".join(str(value).split()))


def _trial_columns(trials):
    rates = [trial["samples_per_second"] for trial in trials if trial["samples_per_second"] is not None]
    peaks = [trial["peak_reserved_bytes"] for trial in trials if trial["peak_reserved_bytes"] is not None]
    fit = sum(trial["status"] == "ok" for trial in trials)
    return (
        f"{median(rates):.1f}" if rates else "—",
        f"{min(rates):.1f}–{max(rates):.1f}" if len(rates) > 1 else "—",
        f"{max(peaks) / 1024**2:.2f}" if peaks else "—",
        f"{fit}/{len(trials)}",
    )


def render_preflight_markdown(document: Mapping) -> str:
    """Render a version 1 preflight JSON document without rerunning the benchmark."""
    if document.get("schema_version") != 1 or document.get("command") != "preflight":
        raise ValueError("Expected a version 1 BatchMargin preflight report.")
    lines = ["# BatchMargin preflight", "", f"**Result:** {'Passed' if document['ok'] else 'Failed'}"]
    if document.get("error"):
        lines.extend(("", _escape(document["error"])))
    report = document.get("report")
    if report is None:
        return "\n".join(lines)
    context = report.get("benchmark_context")
    if context:
        lines.extend(("", "## Benchmark context", ""))
        for key in ("workload_id", "gpu", "device", "os", "python", "pytorch", "backend", "backend_version", "precision", "sample_shape"):
            value = context.get(key)
            lines.append(f"- **{key.replace('_', ' ').capitalize()}:** {_escape(value) if value is not None else 'Unspecified'}")
        for key, value in context["settings"].items():
            lines.append(f"- **{key.replace('_', ' ').capitalize()}:** {_escape(value)}")
    check = report["one_batch"]
    lines.extend(("", "## Checks", "", f"- One-batch status: {_escape(check['stop_reason'])}, {check['steps_completed']} completed steps."))
    change = check.get("observed_loss_change")
    if change is not None:
        lines.append(f"- Observed loss change: {change:+.4g}.")
    if check.get("trainable_without_gradients"):
        names = ", ".join(_escape(name) for name in check["trainable_without_gradients"])
        lines.append(f"- Trainable parameters without gradients: {names}.")
    if report.get("verification"):
        status = report["verification"]["status"]
        lines.append(f"- Longer verification: {_escape(status.replace('_', ' '))}.")
    if report.get("throughput_check"):
        gate = report["throughput_check"]
        rate = gate["observed_samples_per_second"]
        measured = f"{rate:.1f}" if rate is not None else "unavailable"
        lines.append(f"- Throughput gate: {measured} samples/s observed, {gate['minimum_samples_per_second']:.1f} required.")
    if report.get("recommended_batch") is not None:
        lines.append(f"- Recommended batch: {report['recommended_batch']}.")
    if report.get("best_loader"):
        config = report["best_loader"]
        lines.append(f"- Selected loader: {config['num_workers']} workers, pinned memory {'on' if config['pin_memory'] else 'off'}.")
    if report.get("throughput"):
        lines.extend((
            "", "## Batch throughput", "",
            "| Batch | Median samples/s | Trial range | Peak added reserved MiB | Fit |",
            "| ---: | ---: | ---: | ---: | ---: |",
        ))
        for batch in report["throughput"]["batches"]:
            cells = (str(batch["batch_size"]), *_trial_columns(batch["trials"]))
            lines.append("| " + " | ".join(cells) + " |")
    if report.get("loader"):
        lines.extend((
            "", "## DataLoader throughput", "",
            "| Workers | Pinned memory | Median samples/s | Trial range | Peak added reserved MiB | Fit |",
            "| ---: | --- | ---: | ---: | ---: | ---: |",
        ))
        for result in report["loader"]["configurations"]:
            config = result["config"]
            trials = [trial["throughput"] for trial in result["trials"]]
            cells = (str(config["num_workers"]), "On" if config["pin_memory"] else "Off", *_trial_columns(trials))
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
