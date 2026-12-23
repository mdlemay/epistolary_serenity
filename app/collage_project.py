"""Versioned project files for reopening an editable collage without rescanning."""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass, fields
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import get_args, get_type_hints

from app.models import ActivityCluster, ClusterSettings, CollageConfig, PhotoItem, PlacedPhoto

PROJECT_VERSION = 2  # Version 1 is the lightweight recovery snapshot.
PROJECT_FILTER = "Collage projects (*.collage.json);;JSON files (*.json)"


def _encode_record(record, *, omit: tuple[str, ...] = (), **references) -> dict:
    result = {}
    for field in fields(record):
        key = field.name
        if key in omit:
            continue
        value = references[key] if key in references else getattr(record, key)
        if isinstance(value, datetime):
            value = value.isoformat()
        elif isinstance(value, Path):
            value = str(value)
        result[key] = value
    return result


@lru_cache
def _record_types(model) -> dict:
    return get_type_hints(model)


def _require_list(value) -> list:
    if not isinstance(value, list):
        raise ValueError("Expected a list in the project file.")
    return value


def _absolute_path(value) -> Path:
    if not isinstance(value, str) or not Path(value).is_absolute():
        raise ValueError("Project paths must be absolute.")
    return Path(value)


def _read_record(model, value, **references):
    schema = _record_types(model)
    if not isinstance(value, dict) or set(value) - schema.keys():
        raise ValueError(f"Invalid {model.__name__} record.")

    values = {}
    for key, raw in value.items():
        if key in references:
            continue
        kind = schema[key]
        alternatives = get_args(kind)
        if type(None) in alternatives:
            if raw is None:
                values[key] = None
                continue
            kind = next(t for t in alternatives if t is not type(None))
        if kind is Path:
            raw = _absolute_path(raw)
        elif kind is datetime and isinstance(raw, str):
            raw = datetime.fromisoformat(raw)
            if raw.tzinfo is not None:
                raise ValueError("Expected a local photo date without a time zone.")
        elif kind is float and type(raw) in (int, float) and math.isfinite(raw):
            raw = float(raw)
        elif kind not in (str, bool, int) or type(raw) is not kind:
            raise ValueError(f"Invalid {model.__name__}.{key}.")
        values[key] = raw
    return model(**values, **references)


@dataclass
class CollageProject:
    folders: list[Path]
    year: int | None
    photos: list[PhotoItem]
    clusters: list[ActivityCluster]
    cluster_settings: ClusterSettings
    config: CollageConfig
    layout: list[PlacedPhoto]

    def to_payload(self) -> dict:
        return {
            "version": PROJECT_VERSION,
            "source_folders": [str(folder) for folder in self.folders],
            "year": self.year,
            "photos": [_encode_record(photo) for photo in self.photos],
            "activities": [
                _encode_record(cluster, photos=[photo.id for photo in cluster.photos])
                for cluster in self.clusters
            ],
            "cluster_settings": _encode_record(self.cluster_settings),
            "collage_config": _encode_record(self.config),
            # Captions live on photos/activities. Overlay styling is derived from the image and text at export.
            "layout": [
                _encode_record(p, omit=("caption", "caption_box"), photo=p.photo.id)
                for p in self.layout
            ],
        }

    def save(self, path: Path) -> None:
        contents = self.to_payload()
        # Publish only a complete file. QFileDialog handles overwrite confirmation.
        draft = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=path.parent, prefix=".collage-", suffix=".tmp", delete=False
            ) as file:
                draft = Path(file.name)
                json.dump(contents, file, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                file.write("\n")
            os.replace(draft, path)
        finally:
            if draft is not None:
                draft.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: Path) -> CollageProject:
        contents = json.loads(path.read_text(encoding="utf-8"))
        version = contents.get("version") if isinstance(contents, dict) else None
        if version == 1:
            raise ValueError("This is an older selection file, not a collage project.")
        if version != PROJECT_VERSION:
            raise ValueError("This is not a supported collage project file.")
        try:
            return cls._from_payload(contents)
        except (KeyError, TypeError, OverflowError) as exc:
            raise ValueError(f"Invalid collage project: {exc}") from exc

    @classmethod
    def _from_payload(cls, contents: dict) -> CollageProject:
        folders = list(dict.fromkeys(_absolute_path(folder) for folder in _require_list(contents["source_folders"])))
        year = contents["year"]
        if year is not None and (type(year) is not int or not 1 <= year <= 9999):
            raise ValueError("Invalid project year.")

        config = _read_record(CollageConfig, contents["collage_config"])
        if config.orientation not in ("portrait", "landscape") or not 2 <= config.target_total_photos <= 60:
            raise ValueError("Invalid project page orientation or photo target.")
        cluster_settings = _read_record(ClusterSettings, contents["cluster_settings"])

        photos = [_read_record(PhotoItem, data) for data in _require_list(contents["photos"])]
        by_id = {photo.id: photo for photo in photos}
        if len(by_id) != len(photos) or len({photo.path for photo in photos}) != len(photos):
            raise ValueError("The project lists duplicate photos.")
        clusters = []
        cluster_ids = set()
        assigned = set()
        selected = {}
        for data in _require_list(contents["activities"]):
            if not isinstance(data, dict):
                raise ValueError("Invalid activity in the project.")
            members = [by_id[photo_id] for photo_id in _require_list(data["photos"])]
            cluster = _read_record(ActivityCluster, data, photos=members)
            if cluster.cluster_id in cluster_ids:
                raise ValueError("The project lists duplicate activities.")
            cluster_ids.add(cluster.cluster_id)
            for photo in members:
                if photo.id in assigned or (year is not None and photo.taken_at.year != year):
                    raise ValueError("A photo is assigned to an invalid or duplicate activity.")
                assigned.add(photo.id)
                photo.cluster_id = cluster.cluster_id
                if photo.selected:
                    selected[photo.id] = (photo, photo.effective_caption(cluster.default_caption))
            clusters.append(cluster)

        layout = []
        placed = set()
        for data in _require_list(contents["layout"]):
            if not isinstance(data, dict):
                raise ValueError("Invalid photo placement in the project.")
            photo, caption = selected[data["photo"]]
            item = _read_record(PlacedPhoto, data, photo=photo, caption=caption, caption_box=None)
            if (
                photo.id in placed
                or item.slide_index not in (0, 1)
                or min(item.left_in, item.top_in) < 0
                or min(item.width_in, item.height_in) <= 0
                or item.left_in + item.width_in > config.slide_width_in + 1e-6
                or item.top_in + item.height_in > config.slide_height_in + 1e-6
            ):
                raise ValueError("Invalid or duplicate photo placement in the project.")
            placed.add(photo.id)
            layout.append(item)
        return cls(folders, year, photos, clusters, cluster_settings, config, layout)
