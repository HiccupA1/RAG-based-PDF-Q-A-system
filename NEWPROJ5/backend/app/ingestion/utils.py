from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Iterable, Tuple


BBox = Tuple[float, float, float, float]


def ensure_directory(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def make_stable_id(*parts: str) -> str:
    digest = hashlib.sha1()
    for value in parts:
        digest.update((value or "").encode("utf-8"))
        digest.update(b"|")
    return digest.hexdigest()[:20]


def normalize_bbox(bbox: BBox | None) -> BBox | None:
    if not bbox:
        return None
    x0, y0, x1, y1 = bbox
    return (max(0.0, float(x0)), max(0.0, float(y0)), max(0.0, float(x1)), max(0.0, float(y1)))


def join_text_lines(lines: Iterable[str]) -> str:
    cleaned = []
    for line in lines:
        value = re.sub(r"\s+", " ", (line or "").strip())
        if value:
            cleaned.append(value)
    return " ".join(cleaned).strip()


def bbox_to_int_tuple(bbox: BBox) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = bbox
    return int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))

