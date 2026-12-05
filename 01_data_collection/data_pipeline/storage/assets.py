from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any


class LocalAssetStore:
    """Stores binary/image assets separately and returns stable relative paths."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def save_bytes(self, data: bytes, *, suffix: str = ".bin") -> str:
        digest = hashlib.sha256(data).hexdigest()
        relative = Path(digest[:2]) / f"{digest}{suffix}"
        destination = self.root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            destination.write_bytes(data)
        return relative.as_posix()

    def save_pillow_image(self, image: Any, *, image_format: str = "PNG") -> str:
        buffer = io.BytesIO()
        image.save(buffer, format=image_format)
        suffix = "." + image_format.lower().replace("jpeg", "jpg")
        return self.save_bytes(buffer.getvalue(), suffix=suffix)
