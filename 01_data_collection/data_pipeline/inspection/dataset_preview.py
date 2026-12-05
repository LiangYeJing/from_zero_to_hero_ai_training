from __future__ import annotations

import base64
import html
import json
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Any

from typing import Protocol


class DatasetPreviewHandle(Protocol):
    dataset_id: str
    metadata: dict[str, Any]
    streaming: bool

    def split_names(self) -> list[str]: ...
    def get_split(self, name: str) -> Any: ...
    def iter_split(self, name: str, *, limit: int | None = None) -> Any: ...
    def split_num_rows(self, name: str) -> int | None: ...


def _feature_description(feature: Any) -> str:
    """Describe Hugging Face Features without assuming a particular feature class."""
    name = feature.__class__.__name__
    if hasattr(feature, "names") and getattr(feature, "names") is not None:
        return f"{name}(names={list(feature.names)!r})"
    if hasattr(feature, "dtype"):
        shape = getattr(feature, "shape", None)
        suffix = f", shape={shape}" if shape is not None else ""
        return f"{name}(dtype={feature.dtype}{suffix})"
    if isinstance(feature, Mapping):
        inner = ", ".join(f"{k}: {_feature_description(v)}" for k, v in feature.items())
        return f"{name}({inner})"
    if isinstance(feature, Sequence) and not isinstance(feature, (str, bytes)):
        return f"{name}([{', '.join(_feature_description(v) for v in feature)}])"
    return repr(feature)


def _value_description(value: Any, *, depth: int = 0) -> str:
    """Describe the runtime value, preserving nested structure and useful dimensions."""
    if value is None:
        return "None"
    if isinstance(value, Mapping):
        if "bytes" in value or "path" in value:
            parts = []
            if value.get("path") is not None:
                parts.append(f"path={value['path']!r}")
            if value.get("bytes") is not None:
                parts.append(f"bytes={len(value['bytes'])} bytes")
            return f"ImageLike({', '.join(parts)})"
        if depth >= 2:
            return f"dict(keys={list(value.keys())!r})"
        return "{" + ", ".join(
            f"{k}: {_value_description(v, depth=depth + 1)}" for k, v in value.items()
        ) + "}"
    if isinstance(value, (str, bytes, bytearray)):
        if isinstance(value, str):
            return f"str(length={len(value)})"
        return f"{type(value).__name__}(length={len(value)})"
    if hasattr(value, "size") and hasattr(value, "mode") and hasattr(value, "format"):
        return f"PIL.Image(size={value.size}, mode={value.mode}, format={value.format})"
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        return f"{type(value).__name__}(shape={tuple(value.shape)}, dtype={value.dtype})"
    if isinstance(value, Sequence):
        if depth >= 2:
            return f"{type(value).__name__}(length={len(value)})"
        preview = list(value[:5]) if hasattr(value, "__getitem__") else list(value)[:5]
        return f"{type(value).__name__}(length={len(value)}, items=[" + ", ".join(
            _value_description(v, depth=depth + 1) for v in preview
        ) + "])"
    return type(value).__name__


def _json_safe(value: Any, *, text_limit: int = 1200) -> Any:
    """Convert raw examples into bounded JSON-safe structures; do not mutate source values."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, str):
        return value if len(value) <= text_limit else value[:text_limit] + f"... [truncated; {len(value)} chars]"
    if isinstance(value, (bytes, bytearray)):
        return f"<{type(value).__name__}: {len(value)} bytes>"
    if isinstance(value, Mapping):
        if "bytes" in value or "path" in value:
            return {
                "_type": "image_like",
                "path": value.get("path"),
                "bytes_length": len(value["bytes"]) if value.get("bytes") is not None else None,
            }
        return {str(k): _json_safe(v, text_limit=text_limit) for k, v in value.items()}
    if isinstance(value, Sequence):
        if isinstance(value, (str, bytes, bytearray)):
            return str(value)
        return [_json_safe(v, text_limit=text_limit) for v in value[:100]]
    if hasattr(value, "size") and hasattr(value, "mode"):
        return {"_type": "PIL.Image", "size": list(value.size), "mode": value.mode}
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        return {"_type": type(value).__name__, "shape": list(value.shape), "dtype": str(value.dtype)}
    return repr(value)


def _image_data_uri(value: Any) -> str | None:
    try:
        from PIL import Image
        import io
        image = value
        if isinstance(value, Mapping) and value.get("bytes"):
            image = Image.open(io.BytesIO(value["bytes"]))
        elif isinstance(value, Mapping) and value.get("path"):
            image = Image.open(value["path"])
        if not isinstance(image, Image.Image):
            return None
        image = image.copy()
        image.thumbnail((360, 360))
        if image.mode not in ("RGB", "L"):
            image = image.convert("RGB")
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=82)
        return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    except Exception:
        return None


class DatasetPreview:
    """The mandatory first-look report: schema plus two real examples per split."""

    def preview(
        self,
        handle: DatasetPreviewHandle,
        *,
        output_dir: str | Path,
        examples_per_split: int = 2,
        text_limit: int = 1200,
    ) -> dict[str, Any]:
        if examples_per_split < 1:
            raise ValueError("examples_per_split must be >= 1")

        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        report: dict[str, Any] = {
            "dataset_id": handle.dataset_id,
            "metadata": handle.metadata,
            "streaming": handle.streaming,
            "splits": {},
        }
        sections: list[str] = []
        console: list[str] = [
            f"Dataset: {handle.dataset_id}",
            f"Streaming: {handle.streaming}",
            f"Metadata: {json.dumps(_json_safe(handle.metadata), ensure_ascii=False, indent=2)}",
        ]

        for split_name in handle.split_names():
            dataset = handle.get_split(split_name)
            total = handle.split_num_rows(split_name)
            features = getattr(dataset, "features", None)
            rows = list(handle.iter_split(split_name, limit=examples_per_split))
            column_names = list(
                getattr(dataset, "column_names", [])
                or (features.keys() if isinstance(features, Mapping) else [])
                or (rows[0].keys() if rows else [])
            )
            schema = {
                str(column): _feature_description(features[column]) if features and column in features
                else "Feature metadata unavailable"
                for column in column_names
            }
            examples = []
            for index, row in enumerate(rows, start=1):
                examples.append({
                    "example_index": index,
                    "fields": {
                        str(key): {
                            "runtime_type": type(value).__name__,
                            "structure": _value_description(value),
                            "value": _json_safe(value, text_limit=text_limit),
                        }
                        for key, value in row.items()
                    },
                })
            split_report = {
                "num_rows": total,
                "column_names": column_names,
                "features": schema,
                "examples": examples,
                "examples_shown": len(examples),
            }
            report["splits"][split_name] = split_report

            console.extend([
                "",
                f"=== Split: {split_name} | rows: {total if total is not None else 'unknown'} ===",
                "Schema:",
            ])
            console.extend([f"  - {key}: {value}" for key, value in schema.items()])
            for example in examples:
                console.append(f"Example {example['example_index']}:")
                for key, field in example["fields"].items():
                    console.append(f"  {key} [{field['runtime_type']}] {field['structure']}")
                    value = field["value"]
                    if isinstance(value, str) and len(value) > text_limit:
                        value = value[:text_limit] + "..."
                    console.append(f"    value: {json.dumps(value, ensure_ascii=False)[:text_limit + 300]}")

            schema_rows = "".join(
                f"<tr><td>{html.escape(key)}</td><td><code>{html.escape(value)}</code></td></tr>"
                for key, value in schema.items()
            )
            example_html = []
            for example in examples:
                field_html = []
                for key, field in example["fields"].items():
                    value = field["value"]
                    raw_value = rows[example["example_index"] - 1].get(key)
                    image_uri = _image_data_uri(raw_value) if (
                        isinstance(value, dict) and value.get("_type") == "PIL.Image"
                        or isinstance(raw_value, Mapping) and ("bytes" in raw_value or "path" in raw_value)
                    ) else None
                    if image_uri:
                        rendered = f'<img class="sample-image" src="{image_uri}" alt="{html.escape(key)}"/>'
                    else:
                        rendered = f"<pre>{html.escape(json.dumps(value, ensure_ascii=False, indent=2))}</pre>"
                    field_html.append(
                        f"<article><h4>{html.escape(key)} <small>{html.escape(field['runtime_type'])}</small></h4>"
                        f"<p class='muted'>{html.escape(field['structure'])}</p>{rendered}</article>"
                    )
                example_html.append(
                    f"<h3>Example {example['example_index']}</h3><div class='fields'>{''.join(field_html)}</div>"
                )
            sections.append(
                f"<section><h2>Split: {html.escape(split_name)}</h2>"
                f"<p>Rows: {total if total is not None else 'unknown'} · "
                f"Columns: {len(column_names)} · Examples shown: {len(examples)}</p>"
                f"<h3>Schema</h3><table><thead><tr><th>Field</th><th>Feature</th></tr></thead>"
                f"<tbody>{schema_rows}</tbody></table>{''.join(example_html)}</section>"
            )

        json_path = output / "dataset_preview.json"
        txt_path = output / "dataset_preview.txt"
        html_path = output / "dataset_preview.html"
        json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
                             encoding="utf-8")
        txt_path.write_text("\n".join(console) + "\n", encoding="utf-8")
        html_doc = """<!doctype html><html><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<style>
body{font-family:system-ui,sans-serif;max-width:1200px;margin:28px auto;padding:0 20px;color:#202124;background:#fafafa}
section,article{background:#fff;border:1px solid #ddd;border-radius:9px;padding:14px;margin:12px 0}
table{border-collapse:collapse;width:100%}td,th{border:1px solid #ddd;padding:8px;text-align:left}
.fields{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:10px}
pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:420px;overflow:auto}
small,.muted{color:#666}.sample-image{max-width:360px;max-height:360px;object-fit:contain}
</style></head><body>""" + f"<h1>Dataset Preview: {html.escape(handle.dataset_id)}</h1>" + "".join(sections) + "</body></html>"
        html_path.write_text(html_doc, encoding="utf-8")
        report["report_files"] = {
            "html": str(html_path),
            "json": str(json_path),
            "text": str(txt_path),
        }
        # Rewrite JSON after report paths are attached.
        json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
                             encoding="utf-8")
        print("\n".join(console))
        print(f"\nHTML preview: {html_path}")
        print(f"JSON profile: {json_path}")
        print(f"Text preview: {txt_path}")
        return report
