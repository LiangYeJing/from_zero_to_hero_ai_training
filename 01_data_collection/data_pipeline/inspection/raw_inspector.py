from __future__ import annotations

import base64
import html
import io
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from data_pipeline.acquisition.handle import DatasetHandle


def _is_pil_image(value: Any) -> bool:
    try:
        from PIL import Image
        return isinstance(value, Image.Image)
    except ImportError:
        return False


def _image_data_uri(image: Any, max_edge: int = 480) -> str | None:
    if not _is_pil_image(image):
        return None
    from PIL import Image
    preview = image.copy()
    preview.thumbnail((max_edge, max_edge))
    if preview.mode not in ("RGB", "L"):
        preview = preview.convert("RGB")
    buffer = io.BytesIO()
    preview.save(buffer, format="JPEG", quality=82)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _safe_value(value: Any, limit: int = 500) -> str:
    if value is None:
        return "null"
    if _is_pil_image(value):
        return f"[PIL image: {value.width} × {value.height}, mode={value.mode}]"
    if isinstance(value, bytes):
        return f"[binary data: {len(value):,} bytes]"
    if isinstance(value, dict):
        return json.dumps(
            {str(k): _safe_value(v, 120) for k, v in list(value.items())[:12]},
            ensure_ascii=False,
        )[:limit]
    text = str(value)
    return text if len(text) <= limit else text[:limit] + "…"


def _feature_description(dataset: Any) -> dict[str, str]:
    features = getattr(dataset, "features", None)
    if features is None:
        return {}
    try:
        return {str(key): str(value) for key, value in features.items()}
    except AttributeError:
        return {"features": str(features)}


def _numeric_columns(rows: list[dict[str, Any]]) -> dict[str, list[float]]:
    if not rows:
        return {}
    result: dict[str, list[float]] = {}
    for key in rows[0]:
        values = []
        for row in rows:
            value = row.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                values = []
                break
            if not math.isfinite(float(value)):
                continue
            values.append(float(value))
        if len(values) >= 2:
            result[key] = values
    return result


class RawDatasetInspector:
    """Profiles and previews raw HF splits before modality-specific extraction.

    This is an observation step: it does not modify, normalize, or remove samples.
    """

    def inspect(
        self,
        handle: DatasetHandle,
        *,
        output_dir: str | Path,
        samples_per_split: int = 8,
    ) -> dict[str, Any]:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        report: dict[str, Any] = {
            "dataset_id": handle.dataset_id,
            "streaming": handle.streaming,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source_metadata": handle.metadata,
            "splits": {},
        }

        rendered_splits = []
        for split_name in handle.split_names():
            dataset = handle.get_split(split_name)
            rows = list(handle.iter_split(split_name, limit=samples_per_split))
            feature_info = _feature_description(dataset)
            columns = list(rows[0].keys()) if rows else list(feature_info)
            counts = Counter()
            for row in rows:
                counts.update(row.keys())

            numeric = _numeric_columns(rows)
            image_cells: dict[tuple[int, str], str] = {}
            for row_index, row in enumerate(rows):
                for key, value in row.items():
                    uri = _image_data_uri(value)
                    if uri:
                        image_cells[(row_index, key)] = uri

            split_report = {
                "num_rows": handle.split_num_rows(split_name),
                "sampled_rows": len(rows),
                "columns": columns,
                "features": feature_info,
                "sample_field_presence": dict(counts),
                "numeric_sample_summary": {
                    key: {
                        "min": min(values),
                        "max": max(values),
                        "mean": sum(values) / len(values),
                    }
                    for key, values in numeric.items()
                },
                "samples": [
                    {key: _safe_value(value) for key, value in row.items()}
                    for row in rows
                ],
            }
            report["splits"][split_name] = split_report
            rendered_splits.append(
                self._render_split(
                    split_name, split_report, rows, image_cells, numeric
                )
            )

        json_path = output / "raw_profile.json"
        json_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        html_path = output / "raw_preview.html"
        html_path.write_text(
            self._render_html(handle, report, rendered_splits),
            encoding="utf-8",
        )
        report["report_files"] = {
            "json": str(json_path.resolve()),
            "html": str(html_path.resolve()),
        }
        # Rewrite JSON to include paths to both reports.
        json_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        return report

    def _render_split(
        self,
        split_name: str,
        profile: dict[str, Any],
        rows: list[dict[str, Any]],
        image_cells: dict[tuple[int, str], str],
        numeric: dict[str, list[float]],
    ) -> str:
        parts = [
            f"<section><h2>Split: {html.escape(split_name)}</h2>",
            f"<p>Rows: {profile['num_rows']} | Previewed: {profile['sampled_rows']}</p>",
            "<h3>Features / columns</h3><table><tr><th>Field</th><th>Feature type</th></tr>",
        ]
        for column in profile["columns"]:
            parts.append(
                f"<tr><td>{html.escape(str(column))}</td>"
                f"<td>{html.escape(profile['features'].get(column, 'unknown'))}</td></tr>"
            )
        parts.append("</table><h3>Raw sample preview</h3>")
        for index, row in enumerate(rows):
            parts.append(f"<article><h4>Sample {index}</h4><table>")
            for key, value in row.items():
                parts.append(f"<tr><th>{html.escape(str(key))}</th><td>")
                uri = image_cells.get((index, key))
                if uri:
                    parts.append(
                        f'<img class="sample-image" src="{uri}" alt="raw image sample"/>'
                    )
                else:
                    parts.append(f"<pre>{html.escape(_safe_value(value, 1600))}</pre>")
                parts.append("</td></tr>")
            parts.append("</table></article>")
        if numeric:
            parts.append("<h3>Numeric sample distributions</h3><div class='charts'>")
            for key, values in numeric.items():
                histogram_uri = self._histogram_data_uri(values, key)
                trend_uri = self._trend_data_uri(values, key)
                if histogram_uri:
                    parts.append(
                        f"<figure><img src='{histogram_uri}' alt='distribution for "
                        f"{html.escape(key)}'/><figcaption>{html.escape(key)} — sample distribution</figcaption></figure>"
                    )
                if trend_uri:
                    parts.append(
                        f"<figure><img src='{trend_uri}' alt='sample-order trend for "
                        f"{html.escape(key)}'/><figcaption>{html.escape(key)} — values in sample order</figcaption></figure>"
                    )
            parts.append("</div>")
        parts.append("</section>")
        return "\n".join(parts)

    @staticmethod
    def _histogram_data_uri(values: list[float], title: str) -> str | None:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            return None
        figure, axis = plt.subplots(figsize=(5, 2.8))
        axis.hist(values, bins=min(20, max(5, len(values) // 2)))
        axis.set_title(title)
        axis.set_ylabel("Sample count")
        figure.tight_layout()
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png", dpi=110)
        plt.close(figure)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/png;base64,{encoded}"

    @staticmethod
    def _trend_data_uri(values: list[float], title: str) -> str | None:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            return None
        figure, axis = plt.subplots(figsize=(5, 2.8))
        axis.plot(range(len(values)), values, marker=".", linewidth=1)
        axis.set_title(f"{title} (sample order)")
        axis.set_xlabel("Sample index")
        axis.set_ylabel("Value")
        figure.tight_layout()
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png", dpi=110)
        plt.close(figure)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/png;base64,{encoded}"

    @staticmethod
    def _render_html(
        handle: DatasetHandle, report: dict[str, Any], rendered_splits: list[str]
    ) -> str:
        dataset_name = html.escape(handle.dataset_id)
        split_cards = []
        for name, data in report["splits"].items():
            split_cards.append(
                f"<div class='card'><b>{html.escape(name)}</b>"
                f"<div>{data['num_rows']} rows</div>"
                f"<div>{len(data['columns'])} fields</div></div>"
            )
        return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Raw dataset inspection — {dataset_name}</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:1100px;margin:32px auto;padding:0 20px;color:#202124;background:#fafafa}}
h1,h2,h3{{line-height:1.25}} .muted{{color:#666}} .cards,.charts{{display:flex;gap:12px;flex-wrap:wrap}}
.card,article,section{{background:white;border:1px solid #ddd;border-radius:10px;padding:16px;margin:14px 0}}
.card{{min-width:130px}} table{{border-collapse:collapse;width:100%;margin:8px 0 18px}}
th,td{{border:1px solid #ddd;padding:8px;text-align:left;vertical-align:top}} th{{background:#f1f3f4}}
pre{{white-space:pre-wrap;overflow-wrap:anywhere;margin:0;font-family:ui-monospace,monospace}}
.sample-image{{max-width:360px;max-height:300px;object-fit:contain;display:block}}
figure{{margin:4px}} figure img{{max-width:100%;width:420px}} figcaption{{text-align:center;color:#555}}
</style></head><body>
<h1>Raw dataset inspection</h1>
<p><b>Dataset:</b> {dataset_name}</p>
<p class="muted">Streaming: {handle.streaming} · Generated: {html.escape(report['created_at'])}</p>
<h2>Split overview</h2><div class="cards">{''.join(split_cards)}</div>
<p class="muted">This report previews raw samples before extraction or cleaning.
It does not modify the dataset.</p>
{''.join(rendered_splits)}
</body></html>"""


def inspect_handle(
    handle: DatasetHandle, *, output_dir: str | Path, samples_per_split: int = 8
) -> dict[str, Any]:
    return RawDatasetInspector().inspect(
        handle, output_dir=output_dir, samples_per_split=samples_per_split
    )
