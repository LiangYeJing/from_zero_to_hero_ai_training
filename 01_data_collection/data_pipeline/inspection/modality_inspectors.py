from __future__ import annotations

import base64
import hashlib
import html
import io
import json
import math
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from data_pipeline.acquisition.handle import DatasetHandle


def _imports():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError(
            "Modality inspection requires the 'inspection' extra. "
            "Run: uv pip install -e '.[inspection]'"
        ) from exc
    return plt, np, pd


def _label_name(dataset: Any, label: Any, class_names: list[str] | None = None) -> str:
    if label is None:
        return "unlabeled"
    try:
        numeric = int(label)
    except (TypeError, ValueError, OverflowError):
        return str(label)
    if numeric < 0:
        return "unlabeled"
    names = class_names
    if names is None:
        try:
            names = dataset.features["label"].names
        except (AttributeError, KeyError, TypeError):
            names = None
    if names is not None:
        return str(names[numeric]) if numeric < len(names) else f"unknown_label_{numeric}"
    return str(numeric)


def _sample_rows(dataset: Any, *, max_rows: int, strategy: str, seed: int,
                 label_column: str = "label"):
    """Return a reproducible sample. For HF map-style datasets, stratification
    uses the dataset's label column; iterable datasets fall back to reservoir sampling.
    """
    if max_rows <= 0:
        return iter(dataset)
    try:
        total = len(dataset)
    except (TypeError, AttributeError):
        total = None

    if total is not None and hasattr(dataset, "select"):
        count = min(max_rows, total)
        rng = random.Random(seed)
        if strategy == "sequential":
            indices = list(range(count))
        elif strategy == "random":
            indices = sorted(rng.sample(range(total), count))
        elif strategy == "stratified":
            try:
                labels = dataset[label_column]
                buckets = {}
                for idx, label in enumerate(labels):
                    buckets.setdefault(str(label), []).append(idx)
                chosen = []
                # Proportional allocation with deterministic largest-remainder correction.
                quotas = {key: count * len(ids) / total for key, ids in buckets.items()}
                allocations = {key: int(value) for key, value in quotas.items()}
                remainder = count - sum(allocations.values())
                for key in sorted(quotas, key=lambda k: quotas[k] - allocations[k], reverse=True)[:remainder]:
                    allocations[key] += 1
                for key, ids in buckets.items():
                    chosen.extend(rng.sample(ids, min(allocations[key], len(ids))))
                indices = sorted(chosen)
            except (KeyError, TypeError, AttributeError):
                indices = sorted(rng.sample(range(total), count))
        else:
            raise ValueError("sampling strategy must be sequential, random, or stratified")
        selected = dataset.select(indices)
        return iter(selected)

    # Streaming / iterable fallback: deterministic reservoir sampling.
    if strategy == "sequential":
        def sequential():
            for i, row in enumerate(dataset):
                if i >= max_rows:
                    break
                yield row
        return sequential()
    rng = random.Random(seed)
    reservoir = []
    for i, row in enumerate(dataset):
        if i < max_rows:
            reservoir.append(row)
        else:
            j = rng.randint(0, i)
            if j < max_rows:
                reservoir[j] = row
    return iter(reservoir)


def _full_label_counts(dataset: Any, label_column: str, class_names: list[str] | None = None):
    counts = Counter()
    for row in dataset:
        if label_column in row:
            counts[_label_name(dataset, row[label_column], class_names)] += 1
    return dict(counts)


def _feature_class_names(dataset: Any, label_column: str = "label"):
    try:
        return list(dataset.features[label_column].names)
    except (AttributeError, KeyError, TypeError):
        return None


def _save_figure(plt, figure, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(figure)
    return str(path)


def _image_to_jpeg_bytes(image: Any, max_edge: int = 320) -> bytes | None:
    try:
        from PIL import Image
        if not isinstance(image, Image.Image):
            return None
        preview = image.copy()
        preview.thumbnail((max_edge, max_edge))
        if preview.mode not in ("RGB", "L"):
            preview = preview.convert("RGB")
        buffer = io.BytesIO()
        preview.save(buffer, format="JPEG", quality=82)
        return buffer.getvalue()
    except ImportError:
        return None


def _img_tag(image: Any, alt: str) -> str:
    raw = _image_to_jpeg_bytes(image)
    if raw is None:
        return f"<span>{html.escape(alt)} (image unavailable)</span>"
    encoded = base64.b64encode(raw).decode("ascii")
    return f'<img src="data:image/jpeg;base64,{encoded}" alt="{html.escape(alt)}"/>'


def _write_html(path: Path, title: str, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{html.escape(title)}</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:1200px;margin:30px auto;padding:0 20px;background:#fafafa;color:#202124}}
section,.card,article{{background:white;border:1px solid #ddd;border-radius:10px;padding:16px;margin:14px 0}}
.cards,.gallery,.charts{{display:flex;gap:12px;flex-wrap:wrap}} .card{{min-width:130px}}
table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ddd;padding:8px;text-align:left;vertical-align:top}}
th{{background:#f1f3f4}} img{{max-width:100%;height:auto}} .gallery img{{width:150px;height:150px;object-fit:contain;background:#eee}}
figure{{margin:5px;max-width:48%}} figure img{{width:100%}} figcaption{{text-align:center;color:#555}}
pre{{white-space:pre-wrap;overflow-wrap:anywhere}} .muted{{color:#666}}
</style></head><body><h1>{html.escape(title)}</h1>{body}</body></html>"""
    path.write_text(page, encoding="utf-8")


class TextDatasetInspector:
    """Full-pass text profiling with bounded raw examples."""

    def inspect(self, handle: DatasetHandle, *, output_dir: str | Path,
                text_column: str = "text", label_column: str = "label",
                max_rows: int = 0, sample_count: int = 12,
                sampling_strategy: str = "random", seed: int = 42,
                full_label_counts: bool = False,
                class_names: list[str] | None = None) -> dict[str, Any]:
        plt, np, pd = _imports()
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        result = {"dataset_id": handle.dataset_id, "modality": "text",
                  "created_at": datetime.now(timezone.utc).isoformat(), "splits": {}}
        html_sections = []

        for split in handle.split_names():
            dataset = handle.get_split(split)
            total = handle.split_num_rows(split)
            limit = max_rows or None
            lengths, word_lengths = [], []
            label_counts = Counter()
            hashes = Counter()
            empty_count = 0
            samples = []
            scanned = 0

            for row in _sample_rows(dataset, max_rows=max_rows, strategy=sampling_strategy,
                                    seed=seed, label_column=label_column):
                scanned += 1
                text_value = row.get(text_column)
                if text_value is None:
                    text_value = ""
                text_value = str(text_value)
                stripped = text_value.strip()
                if not stripped:
                    empty_count += 1
                lengths.append(len(text_value))
                word_lengths.append(len(stripped.split()))
                digest = hashlib.sha256(" ".join(stripped.lower().split()).encode("utf-8")).hexdigest()
                hashes[digest] += 1
                if label_column in row:
                    label_counts[_label_name(dataset, row[label_column], class_names)] += 1
                if len(samples) < sample_count:
                    samples.append({
                        "text": text_value[:1800],
                        "label": row.get(label_column),
                        "label_name": _label_name(dataset, row.get(label_column), class_names)
                        if label_column in row else None,
                    })

            duplicates_excess = sum(count - 1 for count in hashes.values() if count > 1)
            stats = {
                "source_rows": total, "scanned_rows": scanned,
                "truncated": total is not None and scanned < total,
                "empty_or_missing_text_count": empty_count,
                "exact_normalized_duplicate_excess": duplicates_excess,
                "label_counts_sample": dict(label_counts),
                "label_counts_full": _full_label_counts(dataset, label_column, class_names)
                    if full_label_counts else None,
                "sampling_strategy": sampling_strategy,
                "sampling_seed": seed,
                "character_length": self._stats(lengths),
                "word_length": self._stats(word_lengths),
                "samples": samples,
            }
            result["splits"][split] = stats

            length_plot = output / f"{split}_text_length.png"
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.hist(lengths, bins=40)
            ax.set(title=f"{split}: text length (characters)", xlabel="Characters", ylabel="Rows")
            _save_figure(plt, fig, length_plot)

            label_plot = output / f"{split}_label_distribution.png"
            fig, ax = plt.subplots(figsize=(7, 4))
            if label_counts:
                ax.bar(list(label_counts), list(label_counts.values()))
            ax.set(title=f"{split}: label distribution", ylabel="Rows")
            _save_figure(plt, fig, label_plot)

            sample_html = "".join(
                f"<article><h3>Sample {i+1} · label={html.escape(str(s['label_name']))}</h3>"
                f"<pre>{html.escape(s['text'])}</pre></article>"
                for i, s in enumerate(samples)
            )
            html_sections.append(
                f"<section><h2>Split: {html.escape(split)}</h2>"
                f"<p>Rows: {total}; scanned: {scanned}; empty/missing: {empty_count}; "
                f"normalized duplicates (excess): {duplicates_excess}</p>"
                f"<div class='charts'><figure><img src='{length_plot.name}'/>"
                f"<figcaption>Character-length distribution</figcaption></figure>"
                f"<figure><img src='{label_plot.name}'/>"
                f"<figcaption>Label distribution</figcaption></figure></div>{sample_html}</section>"
            )

        json_path = output / "text_profile.json"
        html_path = output / "text_inspection.html"
        result["report_files"] = {"json": str(json_path), "html": str(html_path)}
        json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        _write_html(html_path, f"Text inspection — {handle.dataset_id}", "".join(html_sections))
        return result

    @staticmethod
    def _stats(values: list[int]) -> dict[str, float | int | None]:
        if not values:
            return {"count": 0, "min": None, "median": None, "mean": None, "max": None}
        return {"count": len(values), "min": min(values),
                "median": float(__import__("statistics").median(values)),
                "mean": sum(values) / len(values), "max": max(values)}


class ImageDatasetInspector:
    """Image gallery, label distribution, dimensions and mode diagnostics."""

    def inspect(self, handle: DatasetHandle, *, output_dir: str | Path,
                image_column: str = "image", label_column: str = "label",
                max_rows: int = 0, gallery_count: int = 36,
                sampling_strategy: str = "random", seed: int = 42,
                full_label_counts: bool = False,
                class_names: list[str] | None = None) -> dict[str, Any]:
        plt, np, pd = _imports()
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        result = {"dataset_id": handle.dataset_id, "modality": "image",
                  "created_at": datetime.now(timezone.utc).isoformat(), "splits": {}}
        sections = []

        for split in handle.split_names():
            dataset = handle.get_split(split)
            total = handle.split_num_rows(split)
            label_counts = Counter()
            dimensions = Counter()
            modes = Counter()
            samples = []
            missing_images = 0
            scanned = 0

            for row in _sample_rows(dataset, max_rows=max_rows, strategy=sampling_strategy,
                                    seed=seed, label_column=label_column):
                scanned += 1
                image = row.get(image_column)
                if image is None:
                    missing_images += 1
                else:
                    try:
                        dimensions[f"{image.width}x{image.height}"] += 1
                        modes[str(image.mode)] += 1
                    except AttributeError:
                        missing_images += 1
                if label_column in row:
                    label_counts[_label_name(dataset, row[label_column], class_names)] += 1
                if image is not None and len(samples) < gallery_count:
                    samples.append((image, row.get(label_column)))

            label_plot = output / f"{split}_class_distribution.png"
            fig, ax = plt.subplots(figsize=(8, 4))
            if label_counts:
                ax.bar(list(label_counts), list(label_counts.values()))
                ax.tick_params(axis="x", rotation=35)
            ax.set(title=f"{split}: class distribution", ylabel="Rows")
            _save_figure(plt, fig, label_plot)

            gallery = "".join(
                f"<figure>{_img_tag(image, f'sample {i+1}')}"
                f"<figcaption>Sample {i+1} · label={html.escape(_label_name(dataset, label, class_names))}</figcaption></figure>"
                for i, (image, label) in enumerate(samples)
            )
            stats = {
                "source_rows": total, "scanned_rows": scanned,
                "truncated": total is not None and scanned < total,
                "missing_or_undecoded_images": missing_images,
                "dimensions": dict(dimensions), "image_modes": dict(modes),
                "label_counts_sample": dict(label_counts),
                "label_counts_full": _full_label_counts(dataset, label_column, class_names)
                    if full_label_counts else None,
                "sampling_strategy": sampling_strategy, "sampling_seed": seed,
                "gallery_samples": len(samples),
            }
            result["splits"][split] = stats
            sections.append(
                f"<section><h2>Split: {html.escape(split)}</h2>"
                f"<p>Rows: {total}; scanned: {scanned}; missing/undecoded images: {missing_images}</p>"
                f"<p>Dimensions: {html.escape(str(dict(dimensions)))} · "
                f"Modes: {html.escape(str(dict(modes)))}</p>"
                f"<figure><img src='{label_plot.name}'/><figcaption>Class distribution</figcaption></figure>"
                f"<h3>Raw image gallery</h3><div class='gallery'>{gallery}</div></section>"
            )

        json_path = output / "image_profile.json"
        html_path = output / "image_inspection.html"
        result["report_files"] = {"json": str(json_path), "html": str(html_path)}
        json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        _write_html(html_path, f"Image inspection — {handle.dataset_id}", "".join(sections))
        return result



def _normalize_column_name(name: Any) -> str:
    """Normalize a column name and remove a trailing unit annotation."""
    import re
    value = str(name).strip().lower()
    value = re.sub(r"\s*\([^)]*\)\s*$", "", value)
    value = re.sub(r"\s+", " ", value)
    return value


def _resolve_variable_groups(
    columns: list[Any], variable_groups: dict[str, list[str]] | None
) -> tuple[dict[str, list[Any]], dict[str, str]]:
    """Resolve configured names against actual columns, allowing unit suffixes."""
    if not variable_groups:
        return {"all_numeric": list(columns)}, {}
    normalized: dict[str, list[Any]] = {}
    for column in columns:
        normalized.setdefault(_normalize_column_name(column), []).append(column)

    resolved: dict[str, list[Any]] = {}
    unmatched: dict[str, str] = {}
    for group_name, requested_names in variable_groups.items():
        matched = []
        for requested in requested_names:
            candidates = normalized.get(_normalize_column_name(requested), [])
            if candidates:
                matched.append(candidates[0])
            else:
                unmatched[str(requested)] = group_name
        if matched:
            resolved[group_name] = matched
    return resolved, unmatched


def _time_anomaly_details(frame, time_column: str, expected_interval):
    """Return concrete duplicate and interval-anomaly locations."""
    if time_column not in frame.columns:
        return [], [], 0
    valid = frame[time_column].dropna().sort_values(kind="stable")
    duplicate_mask = valid.duplicated(keep="first")
    duplicates = [
        {"timestamp": value.isoformat() if hasattr(value, "isoformat") else str(value)}
        for value in valid[duplicate_mask].drop_duplicates().tolist()
    ]
    anomalies = []
    if expected_interval is not None:
        previous = None
        for current in valid.tolist():
            if previous is not None:
                delta = current - previous
                if delta != expected_interval:
                    estimated = None
                    try:
                        ratio = delta / expected_interval
                        if ratio > 1 and abs(float(ratio) - round(float(ratio))) < 1e-8:
                            estimated = int(round(float(ratio))) - 1
                    except (TypeError, ZeroDivisionError, ValueError):
                        pass
                    anomalies.append({
                        "previous_timestamp": previous.isoformat() if hasattr(previous, "isoformat") else str(previous),
                        "current_timestamp": current.isoformat() if hasattr(current, "isoformat") else str(current),
                        "observed_interval": str(delta),
                        "expected_interval": str(expected_interval),
                        "estimated_missing_points": estimated,
                    })
            previous = current
    invalid_timestamp_count = int(frame[time_column].isna().sum())
    return duplicates, anomalies, invalid_timestamp_count


class TimeSeriesDatasetInspector:
    """Time-aware numeric profile and visualization for multivariate series."""

    def inspect(self, handle: DatasetHandle, *, output_dir: str | Path,
                time_column: str = "date", max_rows: int = 0,
                max_plot_points: int = 5000,
                variable_groups: dict[str, list[str]] | None = None,
                sentinel_values: list[float] | None = None,
                max_anomaly_examples: int = 100) -> dict[str, Any]:
        plt, np, pd = _imports()
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        result = {"dataset_id": handle.dataset_id, "modality": "timeseries",
                  "created_at": datetime.now(timezone.utc).isoformat(), "splits": {}}
        sections = []

        for split in handle.split_names():
            rows = list(handle.iter_split(split, limit=max_rows or None))
            frame = pd.DataFrame(rows)
            if time_column in frame.columns:
                frame[time_column] = pd.to_datetime(frame[time_column], errors="coerce")
                frame = frame.sort_values(time_column, kind="stable")
            # Keep `frame` untouched as the raw observation. Sentinel values are
            # counted separately and masked only in this temporary analysis copy.
            numeric_raw = frame.select_dtypes(include="number")
            sentinel_values = sentinel_values or []
            sentinel_counts = {
                str(col): int(frame[col].isin(sentinel_values).sum())
                for col in numeric_raw.columns
                if frame[col].isin(sentinel_values).any()
            }
            sentinel_examples = {}
            for col in numeric_raw.columns:
                positions = frame.index[frame[col].isin(sentinel_values)].tolist()
                if positions:
                    sentinel_examples[str(col)] = [
                        {
                            "row_index": int(idx) if isinstance(idx, (int, np.integer)) else str(idx),
                            "timestamp": (
                                str(frame.loc[idx, time_column])
                                if time_column in frame.columns else None
                            ),
                            "value": frame.loc[idx, col].item()
                            if hasattr(frame.loc[idx, col], "item") else frame.loc[idx, col],
                        }
                        for idx in positions[:max_anomaly_examples]
                    ]
            analysis_frame = frame.copy()
            if sentinel_values:
                analysis_frame[numeric_raw.columns] = analysis_frame[numeric_raw.columns].replace(
                    sentinel_values, np.nan
                )
            numeric = analysis_frame.select_dtypes(include="number")
            missing = frame.isna().sum().to_dict()
            duplicate_timestamps = (
                int(frame[time_column].duplicated().sum())
                if time_column in frame.columns else None
            )
            time_gaps = {}
            expected_interval = None
            missing_time_points = None
            if time_column in frame.columns:
                times = frame[time_column].dropna().sort_values()
                diffs = times.diff().dropna()
                time_gaps = {str(k): int(v) for k, v in diffs.value_counts().head(10).items()}
                modes = diffs.mode()
                if not modes.empty:
                    expected_interval = modes.iloc[0]
                    missing_time_points = 0
                    for delta in diffs:
                        try:
                            ratio = delta / expected_interval
                            if ratio > 1 and abs(float(ratio) - round(float(ratio))) < 1e-8:
                                missing_time_points += int(round(float(ratio))) - 1
                        except (TypeError, ZeroDivisionError, ValueError):
                            continue
            duplicate_timestamp_details, timestamp_anomalies, invalid_timestamp_count = (
                _time_anomaly_details(frame, time_column, expected_interval)
            )

            summary = numeric.describe().T.to_dict(orient="index") if not numeric.empty else {}
            numeric_summary = {
                str(col): {str(k): (None if pd.isna(v) else float(v))
                           for k, v in values.items()}
                for col, values in summary.items()
            }
            plot_frame = frame
            if len(plot_frame) > max_plot_points:
                indices = np.linspace(0, len(plot_frame) - 1, max_plot_points, dtype=int)
                plot_frame = plot_frame.iloc[indices]

            line_plots = {}
            if not numeric.empty:
                groups, unmatched_group_columns = _resolve_variable_groups(
                    list(numeric.columns), variable_groups
                )
                assigned = set()
                for group_name, columns in groups.items():
                    if not columns:
                        continue
                    assigned.update(columns)
                    fig, ax = plt.subplots(figsize=(12, 4.5))
                    x = plot_frame[time_column] if time_column in plot_frame.columns else plot_frame.index
                    for col in columns:
                        ax.plot(x, plot_frame[col], label=str(col), linewidth=0.8)
                    ax.set(title=f"{split}: {group_name}", xlabel=time_column, ylabel="Value (shared axis within group)")
                    ax.legend(loc="best", ncol=3, fontsize="small")
                    ax.tick_params(axis="x", rotation=25)
                    plot_filename = (
                        f"{split}_time_series.png"
                        if variable_groups is None and group_name == "all_numeric"
                        else f"{split}_timeseries_{group_name}.png"
                    )
                    plot_path = output / plot_filename
                    line_plots[group_name] = _save_figure(plt, fig, plot_path)
                remaining = [c for c in numeric.columns if c not in assigned]
                if remaining:
                    fig, ax = plt.subplots(figsize=(12, 4.5))
                    x = plot_frame[time_column] if time_column in plot_frame.columns else plot_frame.index
                    for col in remaining:
                        ax.plot(x, plot_frame[col], label=str(col), linewidth=0.8)
                    ax.set(title=f"{split}: other numeric variables", xlabel=time_column, ylabel="Value")
                    ax.legend(loc="best", ncol=3, fontsize="small")
                    ax.tick_params(axis="x", rotation=25)
                    line_plots["other"] = _save_figure(plt, fig, output / f"{split}_timeseries_other.png")

                corr_plot = output / f"{split}_correlation.png"
                fig, ax = plt.subplots(figsize=(8, 7))
                corr = numeric.corr()
                image = ax.imshow(corr, vmin=-1, vmax=1, aspect="auto")
                ax.set_xticks(range(len(corr.columns)), labels=corr.columns, rotation=45, ha="right")
                ax.set_yticks(range(len(corr.index)), labels=corr.index)
                fig.colorbar(image, ax=ax, label="Pearson correlation")
                ax.set_title(f"{split}: variable correlation")
                _save_figure(plt, fig, corr_plot)
            else:
                corr_plot = None

            stats = {
                "source_rows": handle.split_num_rows(split),
                "scanned_rows": len(frame),
                "truncated": handle.split_num_rows(split) is not None
                    and len(frame) < handle.split_num_rows(split),
                "columns": list(frame.columns),
                "time_column": time_column if time_column in frame.columns else None,
                "time_min": str(frame[time_column].min()) if time_column in frame.columns else None,
                "time_max": str(frame[time_column].max()) if time_column in frame.columns else None,
                "duplicate_timestamps": duplicate_timestamps,
                "duplicate_timestamp_details": duplicate_timestamp_details[:max_anomaly_examples],
                "invalid_timestamp_count": invalid_timestamp_count,
                "timestamp_anomalies": timestamp_anomalies[:max_anomaly_examples],
                "timestamp_anomaly_count": len(timestamp_anomalies),
                "top_time_intervals": time_gaps,
                "expected_interval": str(expected_interval) if expected_interval is not None else None,
                "estimated_missing_time_points": missing_time_points,
                "numeric_outlier_counts_iqr": {
                    str(col): int(((numeric[col] < numeric[col].quantile(0.25) - 1.5 * (numeric[col].quantile(0.75)-numeric[col].quantile(0.25))) |
                                   (numeric[col] > numeric[col].quantile(0.75) + 1.5 * (numeric[col].quantile(0.75)-numeric[col].quantile(0.25)))).sum())
                    for col in numeric.columns
                },
                "missing_by_column": {str(k): int(v) for k, v in missing.items()},
                "sentinel_values": sentinel_values,
                "sentinel_counts_by_column": sentinel_counts,
                "sentinel_examples": sentinel_examples,
                "numeric_summary": numeric_summary,
                "resolved_variable_groups": {
                    str(group): [str(column) for column in columns]
                    for group, columns in groups.items()
                } if numeric.shape[1] else {},
                "unmatched_variable_group_columns": unmatched_group_columns if numeric.shape[1] else {},
                "sample_rows": frame.head(8).astype(object).where(pd.notna(frame.head(8)), None).to_dict(orient="records"),
                "plots": {"time_series_by_group": line_plots, "correlation": str(corr_plot) if corr_plot else None},
            }
            result["splits"][split] = stats
            plot_html = "".join(
                f"<figure><img src='{Path(plot_path).name}'/><figcaption>{html.escape(group_name)} (plot downsampled if needed)</figcaption></figure>"
                for group_name, plot_path in line_plots.items()
            ) if not numeric.empty else ""
            if corr_plot:
                plot_html += f"<figure><img src='{corr_plot.name}'/><figcaption>Pearson correlation</figcaption></figure>"
            sections.append(
                f"<section><h2>Split: {html.escape(split)}</h2>"
                f"<p>Rows scanned: {len(frame)} · columns: {html.escape(str(list(frame.columns)))}</p>"
                f"<p>Time range: {html.escape(stats['time_min'] or 'n/a')} → "
                f"{html.escape(stats['time_max'] or 'n/a')}</p>"
                f"<p>Duplicate timestamps: {duplicate_timestamps}; invalid timestamps: "
                f"{invalid_timestamp_count}; expected interval: "
                f"{html.escape(str(stats['expected_interval']))}; estimated missing time points: "
                f"{html.escape(str(stats['estimated_missing_time_points']))}</p>"
                f"<p>Native missing by column: {html.escape(str(stats['missing_by_column']))}</p>"
                f"<p>Sentinel counts: {html.escape(str(stats['sentinel_counts_by_column']))}</p>"
                f"<p>Timestamp anomalies: {html.escape(str(stats['timestamp_anomalies'][:10]))}</p>"
                f"<p>Resolved variable groups: {html.escape(str(stats['resolved_variable_groups']))}</p>"
                f"<p>Unmatched group names: {html.escape(str(stats['unmatched_variable_group_columns']))}</p>"
                f"<p>IQR outlier counts (sentinels masked in analysis only): "
                f"{html.escape(str(stats['numeric_outlier_counts_iqr']))}</p>{plot_html}"
                f"<h3>Numeric summary</h3><pre>{html.escape(json.dumps(numeric_summary, indent=2))}</pre>"
                f"</section>"
            )

        json_path = output / "timeseries_profile.json"
        html_path = output / "timeseries_inspection.html"
        result["report_files"] = {"json": str(json_path), "html": str(html_path)}
        json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
        _write_html(html_path, f"Time-series inspection — {handle.dataset_id}", "".join(sections))
        return result
