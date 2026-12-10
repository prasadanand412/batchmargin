from __future__ import annotations

import re
from collections.abc import Mapping
from math import isfinite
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
    if "warnings" not in report and check.get("trainable_without_gradients"):
        names = ", ".join(_escape(name) for name in check["trainable_without_gradients"])
        lines.append(f"- Trainable parameters without gradients: {names}.")
    for warning in report.get("warnings", ()):
        lines.append(f"- Warning: {_escape(warning['message'])}")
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


def compare_preflight_reports(baseline: Mapping, candidate: Mapping) -> dict:
    """Compare fully verified rates for an identical workload and trial protocol."""
    reports = []
    contexts = []
    for document in (baseline, candidate):
        if not isinstance(document, Mapping) or (
            document.get("schema_version") != 1 or document.get("command") != "preflight"
            or document.get("ok") is not True
        ):
            raise ValueError("Both inputs must be successful version 1 preflight reports.")
        report = document.get("report")
        context = report.get("benchmark_context") if isinstance(report, Mapping) else None
        if not isinstance(context, Mapping):
            raise ValueError("Both reports must include benchmark_context.")
        reports.append(report)
        contexts.append(context)
    before, after = reports
    first, second = contexts
    for key in ("workload_id", "precision", "sample_shape", "settings"):
        if not first.get(key) or not second.get(key):
            raise ValueError(f"Both reports must specify {key}.")
        if first[key] != second[key]:
            raise ValueError(f"Benchmark context differs for {key}.")
    if first.get("comparison_controls") != second.get("comparison_controls"):
        raise ValueError("Benchmark context differs for comparison_controls.")

    if not isinstance(first["settings"], Mapping):
        raise ValueError("Both reports must include a settings object.")
    expected_repeats = first["settings"].get("repeats")

    def rate(trials):
        if type(expected_repeats) is int and len(trials) != expected_repeats:
            return None
        values = []
        for trial in trials:
            value = trial["samples_per_second"]
            if trial["status"] != "ok" or type(value) not in (int, float) or not isfinite(value) or value <= 0:
                return None
            values.append(value)
        return median(values) if values else None

    def changes(before_rows, after_rows, key, get_trials):
        old_rows = {key(row): row for row in before_rows}
        rows = []
        for row in after_rows:
            identity = key(row)
            if identity not in old_rows:
                continue
            old = rate(get_trials(old_rows[identity]))
            new = rate(get_trials(row))
            if old is not None and new is not None:
                rows.append((row, {
                    "baseline_samples_per_second": old,
                    "candidate_samples_per_second": new,
                    "relative_change": new / old - 1,
                }))
        return rows

    def loader_key(row):
        config = row["config"]
        return config["num_workers"], config["pin_memory"]

    try:
        batches = [
            {"batch_size": row["batch_size"], **data}
            for row, data in changes(
                before["throughput"]["batches"], after["throughput"]["batches"],
                lambda row: row["batch_size"], lambda row: row["trials"],
            )
        ]
        loader_batch = before.get("recommended_batch")
        loaders = []
        if loader_batch is not None and loader_batch == after.get("recommended_batch"):
            loaders = [
                {"config": row["config"], **data}
                for row, data in changes(
                    before["loader"]["configurations"], after["loader"]["configurations"],
                    loader_key, lambda row: [item["throughput"] for item in row["trials"]],
                )
            ]
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("A report is missing valid throughput or loader results.") from exc
    if not batches and not loaders:
        raise ValueError("The reports have no matching fully verified throughput trials.")
    return {
        "baseline_context": dict(first), "candidate_context": dict(second),
        "batches": batches, "loaders": loaders, "loader_batch": loader_batch if loaders else None,
    }
