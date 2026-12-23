"""Photo folder scanner, EXIF/GPS extractor, and orientation-aware loader."""

from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional, Sequence

from PIL import ExifTags, Image, ImageOps

from app.models import PhotoItem

logger = logging.getLogger(__name__)

# Register HEIC/HEIF support if pillow-heif is installed
try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except Exception:  # pragma: no cover - optional runtime fallback
    logger.debug("pillow-heif not available; HEIC files may not load.")

SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".heic",
    ".heif",
    ".bmp",
    ".tif",
    ".tiff",
}

# Standard EXIF tag IDs
TAG_DATETIME = 306
TAG_ORIENTATION = 274
TAG_DATETIME_ORIGINAL = 36867
TAG_DATETIME_DIGITIZED = 36868
TAG_GPS_IFD = 34853
TAG_EXIF_IFD = 34665

# GPS sub-IFD tag IDs
GPS_LAT_REF = 1
GPS_LAT = 2
GPS_LON_REF = 3
GPS_LON = 4

_EXIF_DATE_FORMATS = (
    "%Y:%m:%d %H:%M:%S",
    "%Y-%m-%d %H:%M:%S",
    "%Y/%m/%d %H:%M:%S",
    "%Y:%m:%d %H:%M",
)


def _to_float(value) -> float:
    """Convert EXIF rational / tuple / numeric values cleanly to float."""
    if isinstance(value, tuple) and len(value) == 2:
        num, den = value
        return float(num) / float(den) if den else 0.0
    return float(value)


def _dms_to_decimal(dms, ref: str) -> Optional[float]:
    """Convert EXIF GPS (deg, min, sec) and hemisphere ref to signed decimal degrees."""
    try:
        if not dms or len(dms) != 3:
            return None
        deg = _to_float(dms[0])
        minute = _to_float(dms[1])
        sec = _to_float(dms[2])
        decimal = deg + (minute / 60.0) + (sec / 3600.0)
        ref_str = ref.decode("ascii", errors="ignore") if isinstance(ref, bytes) else str(ref)
        ref_str = ref_str.strip().upper()
        if ref_str in ("S", "W"):
            decimal = -abs(decimal)
        elif ref_str in ("N", "E"):
            decimal = abs(decimal)
        if not (-180.0 <= decimal <= 180.0):
            return None
        return decimal
    except Exception:
        return None


def _parse_exif_datetime(raw) -> Optional[datetime]:
    if not raw:
        return None
    text = raw.decode("ascii", errors="ignore") if isinstance(raw, bytes) else str(raw)
    text = text.strip().rstrip("\x00")
    # Strip optional subseconds or timezone suffix
    if "." in text:
        text = text.split(".", 1)[0]
    for fmt in _EXIF_DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def _extract_exif_metadata(img: Image.Image) -> tuple[Optional[datetime], Optional[float], Optional[float], int]:
    """Return (taken_at, lat, lon, orientation) from a PIL Image's EXIF data."""
    taken_at: Optional[datetime] = None
    lat: Optional[float] = None
    lon: Optional[float] = None
    orientation = 1

    try:
        exif = img.getexif()
    except Exception:
        exif = None

    if not exif:
        return taken_at, lat, lon, orientation

    orientation = int(exif.get(TAG_ORIENTATION, 1) or 1)

    # Check Exif sub-IFD first for DateTimeOriginal / DateTimeDigitized
    exif_ifd = {}
    try:
        exif_ifd = exif.get_ifd(TAG_EXIF_IFD) or {}
    except Exception:
        exif_ifd = {}

    for candidate in (
        exif_ifd.get(TAG_DATETIME_ORIGINAL),
        exif.get(TAG_DATETIME_ORIGINAL),
        exif_ifd.get(TAG_DATETIME_DIGITIZED),
        exif.get(TAG_DATETIME_DIGITIZED),
        exif.get(TAG_DATETIME),
    ):
        parsed = _parse_exif_datetime(candidate)
        if parsed is not None:
            taken_at = parsed
            break

    # Extract GPS sub-IFD
    gps_ifd = {}
    try:
        gps_ifd = exif.get_ifd(TAG_GPS_IFD) or {}
    except Exception:
        raw_gps = exif.get(TAG_GPS_IFD)
        if isinstance(raw_gps, dict):
            gps_ifd = raw_gps

    if gps_ifd:
        lat_val = gps_ifd.get(GPS_LAT) or gps_ifd.get("GPSLatitude")
        lat_ref = gps_ifd.get(GPS_LAT_REF) or gps_ifd.get("GPSLatitudeRef")
        lon_val = gps_ifd.get(GPS_LON) or gps_ifd.get("GPSLongitude")
        lon_ref = gps_ifd.get(GPS_LON_REF) or gps_ifd.get("GPSLongitudeRef")
        if lat_val is not None and lat_ref is not None and lon_val is not None and lon_ref is not None:
            parsed_lat = _dms_to_decimal(lat_val, lat_ref)
            parsed_lon = _dms_to_decimal(lon_val, lon_ref)
            # Filter out bogus (0.0, 0.0) null-island GPS tags
            if parsed_lat is not None and parsed_lon is not None:
                if abs(parsed_lat) <= 90.0 and not (abs(parsed_lat) < 1e-6 and abs(parsed_lon) < 1e-6):
                    lat, lon = parsed_lat, parsed_lon

    return taken_at, lat, lon, orientation


def read_photo_metadata(path: Path) -> Optional[PhotoItem]:
    """Read metadata for a single photo file without decoding full pixels if possible."""
    try:
        with Image.open(path) as img:
            taken_at, lat, lon, orientation = _extract_exif_metadata(img)
            w, h = img.size
            # Orientation 5, 6, 7, 8 rotate by 90/270 degrees
            if orientation in (5, 6, 7, 8):
                w, h = h, w
    except Exception as exc:
        logger.warning("Skipping unreadable image %s: %s", path, exc)
        return None

    date_source = "exif"
    if taken_at is None:
        try:
            mtime = os.path.getmtime(path)
            taken_at = datetime.fromtimestamp(mtime)
        except OSError:
            taken_at = datetime.now()
        date_source = "mtime"

    norm_id = str(path.resolve())
    return PhotoItem(
        id=norm_id,
        path=path.resolve(),
        taken_at=taken_at,
        date_source=date_source,
        lat=lat,
        lon=lon,
        width=w,
        height=h,
    )


def load_oriented_image(path: Path, max_size: Optional[tuple[int, int]] = None) -> Image.Image:
    """Load an image as RGB with EXIF orientation applied and optional downscaling."""
    with Image.open(path) as img:
        oriented = ImageOps.exif_transpose(img)
        if oriented.mode != "RGB":
            oriented = oriented.convert("RGB")
        if max_size is not None:
            oriented.thumbnail(max_size, Image.Resampling.LANCZOS)
        return oriented.copy()


def scan_photo_folders(
    folders: Sequence[Path | str],
    recursive: bool = True,
    progress_cb: Optional[Callable[[int, int, Path], None]] = None,
    exclude_paths: Optional[set[Path]] = None,
) -> list[PhotoItem]:
    """Scan one or more folders for supported photo files, deduplicating overlapping paths.

    Any resolved path present in ``exclude_paths`` is skipped without opening the file.
    """
    seen_paths: set[Path] = set(exclude_paths) if exclude_paths else set()
    candidate_paths: list[Path] = []

    for folder in folders:
        root = Path(folder)
        if not root.exists() or not root.is_dir():
            continue
        if recursive:
            for dirpath, _dirnames, filenames in os.walk(root):
                for fname in filenames:
                    ext = os.path.splitext(fname)[1].lower()
                    if ext in SUPPORTED_EXTENSIONS:
                        resolved = (Path(dirpath) / fname).resolve()
                        if resolved not in seen_paths:
                            seen_paths.add(resolved)
                            candidate_paths.append(resolved)
        else:
            for entry in root.iterdir():
                if entry.is_file() and entry.suffix.lower() in SUPPORTED_EXTENSIONS:
                    resolved = entry.resolve()
                    if resolved not in seen_paths:
                        seen_paths.add(resolved)
                        candidate_paths.append(resolved)

    candidate_paths.sort()
    total = len(candidate_paths)
    photos: list[PhotoItem] = []

    if total <= 1:
        for idx, p in enumerate(candidate_paths, start=1):
            item = read_photo_metadata(p)
            if item is not None:
                photos.append(item)
            if progress_cb is not None:
                progress_cb(idx, total, p)
    else:
        max_workers = max(1, os.cpu_count() or 4)
        done = 0
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_map = {executor.submit(read_photo_metadata, p): p for p in candidate_paths}
            for fut in as_completed(future_map):
                p = future_map[fut]
                done += 1
                item = fut.result()
                if item is not None:
                    photos.append(item)
                if progress_cb is not None:
                    progress_cb(done, total, p)

    photos.sort(key=lambda item: item.taken_at)
    return photos


def scan_photo_folder(
    folder: Path | str,
    recursive: bool = True,
    progress_cb: Optional[Callable[[int, int, Path], None]] = None,
) -> list[PhotoItem]:
    """Scan a single folder for supported photo files and extract EXIF/GPS metadata."""
    return scan_photo_folders([folder], recursive=recursive, progress_cb=progress_cb)
