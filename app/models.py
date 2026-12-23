"""Core data models for the Year-in-Review Photo Collage application."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

from app.platform_support import default_export_font

PRINT_DPI = 240


@dataclass
class PhotoItem:
    """Represents a single photo discovered in the source folder."""

    id: str
    path: Path
    taken_at: datetime
    date_source: str = "exif"  # "exif" | "mtime"
    lat: Optional[float] = None
    lon: Optional[float] = None
    width: int = 0
    height: int = 0
    selected: bool = False
    # None -> inherit cluster default_caption; "" -> explicitly no caption; str -> custom
    custom_caption: Optional[str] = None
    cluster_id: Optional[int] = None
    ai_score: Optional[float] = None
    ai_reason: str = ""
    ai_caption: Optional[str] = None

    @property
    def has_gps(self) -> bool:
        return self.lat is not None and self.lon is not None

    @property
    def aspect_ratio(self) -> float:
        if self.width > 0 and self.height > 0:
            return self.width / self.height
        return 4.0 / 3.0

    def effective_caption(self, cluster_default: str) -> str:
        if self.custom_caption is not None:
            return self.custom_caption.strip()
        if self.ai_caption:
            return self.ai_caption.strip()
        return cluster_default.strip()


@dataclass
class ActivityCluster:
    """Represents a clustered activity/event for the year."""

    cluster_id: int
    auto_label: str
    default_caption: str
    location_name: str
    start_date: datetime
    end_date: datetime
    centroid_lat: Optional[float] = None
    centroid_lon: Optional[float] = None
    photos: list[PhotoItem] = field(default_factory=list)
    suggested_count: int = 0
    included: bool = True
    is_other_bucket: bool = False
    score: float = 0.0
    ai_name: Optional[str] = None
    ai_importance: Optional[float] = None
    ai_summary: str = ""

    @property
    def selected_photos(self) -> list[PhotoItem]:
        return [p for p in self.photos if p.selected]

    @property
    def selected_count(self) -> int:
        return sum(1 for p in self.photos if p.selected)

    @property
    def date_range_str(self) -> str:
        if self.start_date.date() == self.end_date.date():
            return self.start_date.strftime("%b %d, %Y").replace(" 0", " ")
        if self.start_date.year == self.end_date.year:
            if self.start_date.month == self.end_date.month:
                start_s = self.start_date.strftime("%b %d").replace(" 0", " ")
                return f"{start_s}-{self.end_date.day}, {self.end_date.year}"
            start_s = self.start_date.strftime("%b %d").replace(" 0", " ")
            end_s = self.end_date.strftime("%b %d, %Y").replace(" 0", " ")
            return f"{start_s} - {end_s}"
        start_s = self.start_date.strftime("%b %d, %Y").replace(" 0", " ")
        end_s = self.end_date.strftime("%b %d, %Y").replace(" 0", " ")
        return f"{start_s} - {end_s}"


@dataclass
class CaptionBox:
    """Normalized caption placement and adaptive styling over a photo."""

    rel_x: float
    rel_y: float
    rel_w: float
    rel_h: float
    text_color: tuple[int, int, int]
    bg_color: tuple[int, int, int]
    bg_alpha: float
    clutter_score: float
    mean_luminance: float
    alignment: str = "left"  # "left" | "center" | "right"


@dataclass
class PlacedPhoto:
    """A photo positioned on a specific PPTX slide in inches."""

    photo: PhotoItem
    caption: str
    slide_index: int
    left_in: float
    top_in: float
    width_in: float
    height_in: float
    caption_box: Optional[CaptionBox] = None


@dataclass
class ClusterSettings:
    """Configurable parameters for spatiotemporal activity clustering."""

    eps_hours: float = 36.0
    eps_km: float = 25.0
    min_samples: int = 2
    max_top_activities: int = 12
    include_other_bucket: bool = True
    no_gps_attach_hours: float = 6.0


@dataclass
class OllamaSettings:
    """Configuration for connecting to a local or remote Ollama vision model."""

    host_url: str = "http://localhost:11434"
    model: str = ""
    timeout_sec: float = 120.0
    max_image_px: int = 512
    max_photos_per_cluster: int = 0  # 0 = score all photos that pass the prefilter
    enable_local_prefilter: bool = True


@dataclass
class CollageConfig:
    """Configuration for the double-sided 8.5x11 PPTX collage."""

    target_total_photos: int = 20
    orientation: str = "portrait"  # "portrait" (8.5x11) or "landscape" (11x8.5)
    margin_in: float = 0.35
    gutter_in: float = 0.10
    title: str = ""
    include_title: bool = True
    title_height_in: float = 0.50
    font_name: str = field(default_factory=default_export_font)
    caption_font_pt: float = 10.5
    crop_to_fill: bool = False  # Legacy project field; export always preserves the full photo.

    @property
    def has_title(self) -> bool:
        return self.include_title and bool(self.title.strip())

    @property
    def slide_width_in(self) -> float:
        return 8.5 if self.orientation == "portrait" else 11.0

    @property
    def slide_height_in(self) -> float:
        return 11.0 if self.orientation == "portrait" else 8.5
