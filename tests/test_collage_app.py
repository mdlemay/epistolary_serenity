"""Automated tests for the Year-in-Review Photo Collage application."""

from __future__ import annotations

import os
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw
from pptx import Presentation

from app.caption_placement import find_best_caption_box
from app.clustering import (
    auto_select_suggested_photos,
    cluster_activities,
    compute_uniform_quotas,
    detect_available_years,
    filter_photos_by_year,
)
from app.layout_engine import compute_two_page_layout
from app.models import ClusterSettings, CollageConfig, OllamaSettings, PhotoItem
from app.ollama_ai import analyze_clusters_with_ollama
from app.prefilter import local_prefilter_photos, prefilter_cluster_photos
from app.pptx_exporter import export_collage_pptx
from app.scanner import TAG_DATETIME_ORIGINAL, TAG_GPS_IFD, scan_photo_folder, scan_photo_folders


def _decimal_to_dms(val: float) -> tuple[float, float, float]:
    av = abs(val)
    deg = int(av)
    rem = (av - deg) * 60.0
    minute = int(rem)
    sec = round((rem - minute) * 60.0, 4)
    return (float(deg), float(minute), float(sec))


def _write_jpeg(path: Path, size: tuple[int, int], color: tuple[int, int, int] = (120, 140, 160)) -> None:
    Image.new("RGB", size, color).save(path, format="JPEG")


def _save_jpeg_with_exif(
    path: Path,
    size: tuple[int, int],
    color: tuple[int, int, int],
    dt: datetime,
    gps: tuple[float, float] | None = None,
) -> None:
    img = Image.new("RGB", size, color)
    exif = Image.Exif()
    exif[TAG_DATETIME_ORIGINAL] = dt.strftime("%Y:%m:%d %H:%M:%S")
    if gps is not None:
        lat, lon = gps
        exif[TAG_GPS_IFD] = {
            1: "N" if lat >= 0 else "S",
            2: _decimal_to_dms(lat),
            3: "E" if lon >= 0 else "W",
            4: _decimal_to_dms(lon),
        }
    img.save(path, format="JPEG", exif=exif.tobytes())


def test_scanner_extracts_exif_date_and_gps(tmp_path: Path) -> None:
    dt = datetime(2026, 7, 14, 15, 30, 0)
    p1 = tmp_path / "yosemite.jpg"
    p2 = tmp_path / "no_gps.jpg"
    _save_jpeg_with_exif(p1, (640, 480), (100, 150, 200), dt, gps=(37.8651, -119.5383))
    _save_jpeg_with_exif(p2, (480, 640), (200, 120, 90), dt + timedelta(hours=2), gps=None)

    photos = scan_photo_folder(tmp_path)
    assert len(photos) == 2

    by_name = {p.path.name: p for p in photos}
    assert by_name["yosemite.jpg"].taken_at == dt
    assert by_name["yosemite.jpg"].date_source == "exif"
    assert by_name["yosemite.jpg"].lat is not None
    assert abs(by_name["yosemite.jpg"].lat - 37.8651) < 0.01
    assert abs(by_name["yosemite.jpg"].lon - (-119.5383)) < 0.01
    assert by_name["yosemite.jpg"].width == 640
    assert by_name["yosemite.jpg"].height == 480

    assert not by_name["no_gps.jpg"].has_gps
    assert by_name["no_gps.jpg"].width == 480


def test_scanner_multiple_folders_and_deduplication(tmp_path: Path) -> None:
    folder_a = tmp_path / "camera_roll"
    folder_b = tmp_path / "family_photos"
    nested = folder_a / "trip_sub"
    folder_a.mkdir()
    folder_b.mkdir()
    nested.mkdir()

    dt = datetime(2026, 5, 1, 10, 0, 0)
    _save_jpeg_with_exif(folder_a / "a.jpg", (400, 300), (100, 120, 140), dt)
    _save_jpeg_with_exif(nested / "nested.jpg", (400, 300), (120, 140, 160), dt + timedelta(hours=1))
    _save_jpeg_with_exif(folder_b / "b.jpg", (400, 300), (140, 160, 180), dt + timedelta(hours=2))

    # Passing folder_a, nested (overlap), and folder_b should yield exactly 3 unique photos
    photos = scan_photo_folders([folder_a, nested, folder_b])
    names = [p.path.name for p in photos]
    assert names == ["a.jpg", "nested.jpg", "b.jpg"]

    # Incremental scan with exclude_paths skips already-scanned files without re-reading them
    first_batch = scan_photo_folders([folder_a])
    assert {p.path.name for p in first_batch} == {"a.jpg", "nested.jpg"}
    existing = {p.path for p in first_batch}
    incremental = scan_photo_folders([folder_b, nested], exclude_paths=existing)
    assert [p.path.name for p in incremental] == ["b.jpg"]


def test_spatiotemporal_clustering_and_uniform_quotas(tmp_path: Path) -> None:
    photos: list[PhotoItem] = []

    # Activity 1: San Francisco (6 photos over 2 days in March)
    base_sf = datetime(2026, 3, 10, 10, 0)
    for i in range(6):
        path = tmp_path / f"sf_{i}.jpg"
        _write_jpeg(path, (800, 600), (100, 140, 180))
        photos.append(
            PhotoItem(
                id=f"sf_{i}",
                path=path,
                taken_at=base_sf + timedelta(hours=i * 6),
                lat=37.7749 + i * 0.002,
                lon=-122.4194,
                width=800,
                height=600,
            )
        )

    # Activity 2: New York (10 photos over 3 days in July)
    base_ny = datetime(2026, 7, 2, 9, 0)
    for i in range(10):
        path = tmp_path / f"ny_{i}.jpg"
        _write_jpeg(path, (800, 600), (180, 120, 100))
        photos.append(
            PhotoItem(
                id=f"ny_{i}",
                path=path,
                taken_at=base_ny + timedelta(hours=i * 7),
                lat=40.7128 + i * 0.001,
                lon=-74.0060,
                width=800,
                height=600,
            )
        )

    # Activity 3: Small trip in Seattle (2 photos in October)
    base_sea = datetime(2026, 10, 5, 14, 0)
    for i in range(2):
        path = tmp_path / f"sea_{i}.jpg"
        _write_jpeg(path, (800, 600), (90, 150, 130))
        photos.append(
            PhotoItem(
                id=f"sea_{i}",
                path=path,
                taken_at=base_sea + timedelta(hours=i * 3),
                lat=47.6062,
                lon=-122.3321,
                width=800,
                height=600,
            )
        )

    # Singleton noise photo in December
    solo_path = tmp_path / "solo.jpg"
    _write_jpeg(solo_path, (800, 600), (160, 140, 90))
    photos.append(
        PhotoItem(
            id="solo",
            path=solo_path,
            taken_at=datetime(2026, 12, 20, 12, 0),
            lat=34.0522,
            lon=-118.2437,
            width=800,
            height=600,
        )
    )

    years, top_year = detect_available_years(photos)
    assert years == [2026]
    assert top_year == 2026
    assert len(filter_photos_by_year(photos, 2026)) == len(photos)

    clusters = cluster_activities(photos, ClusterSettings(min_samples=2))
    real_clusters = [c for c in clusters if not c.is_other_bucket]
    other_clusters = [c for c in clusters if c.is_other_bucket]

    assert len(real_clusters) == 3
    assert len(other_clusters) == 1
    assert len(other_clusters[0].photos) == 1

    # Compute uniform quotas for target = 12 across the 3 real clusters (sizes 10, 6, 2)
    # Uniform water-filling: Seattle capped at 2 -> remaining 10 split evenly 5 and 5!
    compute_uniform_quotas(clusters, target_total=12)
    quotas = sorted(c.suggested_count for c in real_clusters)
    assert sum(quotas) == 12
    assert quotas == [2, 5, 5]

    total_picked = auto_select_suggested_photos(clusters)
    assert total_picked == 12
    for c in real_clusters:
        assert c.selected_count == c.suggested_count


def test_background_aware_caption_placement_prefers_smooth_background() -> None:
    # Case 1: Smooth bright blue sky in top 40%, busy high-contrast foreground in bottom 60%
    rng = np.random.default_rng(42)
    arr = np.zeros((300, 400, 3), dtype=np.uint8)
    arr[:120, :, :] = (195, 225, 250)  # smooth bright sky
    # Busy foreground with sharp edges in lower half
    arr[120:, :, 0] = rng.integers(140, 235, size=(180, 400), dtype=np.uint8)
    arr[120:, :, 1] = rng.integers(90, 170, size=(180, 400), dtype=np.uint8)
    arr[120:, :, 2] = rng.integers(60, 130, size=(180, 400), dtype=np.uint8)
    img_sky_top = Image.fromarray(arr, mode="RGB")

    box_top = find_best_caption_box(img_sky_top, "Yosemite Trip")
    assert box_top is not None
    assert box_top.rel_y < 0.35, f"Expected caption in smooth top sky, got rel_y={box_top.rel_y}"
    # Bright sky -> dark text on light pill
    assert box_top.text_color[0] < 60
    assert box_top.bg_color[0] > 200

    # Case 2: Busy top half, smooth dark night water in bottom 40%
    arr2 = np.zeros((300, 400, 3), dtype=np.uint8)
    arr2[:180, :, :] = rng.integers(40, 240, size=(180, 400, 3), dtype=np.uint8)
    arr2[180:, :, :] = (18, 28, 44)  # smooth dark water
    img_dark_bottom = Image.fromarray(arr2, mode="RGB")

    box_bottom = find_best_caption_box(img_dark_bottom, "Evening Harbor")
    assert box_bottom is not None
    assert box_bottom.rel_y > 0.55, f"Expected caption in smooth bottom water, got rel_y={box_bottom.rel_y}"
    # Dark background -> white text on dark pill
    assert box_bottom.text_color == (255, 255, 255)
    assert box_bottom.bg_color[0] < 50


def test_two_page_layout_bounds_and_non_overlap(tmp_path: Path) -> None:
    base = datetime(2026, 1, 15, 10, 0)
    aspects = [(1200, 800), (800, 1200), (1000, 1000), (1400, 900)]
    items = []
    for i in range(20):
        w, h = aspects[i % len(aspects)]
        path = tmp_path / f"p_{i}.jpg"
        _write_jpeg(path, (w, h), (180, 210, 240))
        p = PhotoItem(
            id=f"p_{i}",
            path=path,
            taken_at=base + timedelta(days=i * 15),
            width=w,
            height=h,
        )
        items.append((p, f"Caption {i + 1}"))

    for orientation in ("portrait", "landscape"):
        cfg = CollageConfig(orientation=orientation, title="2026 Year in Review")
        placed = compute_two_page_layout(items, cfg)
        assert len(placed) == 20

        by_slide = {0: [], 1: []}
        for pl in placed:
            by_slide[pl.slide_index].append(pl)
            assert pl.left_in >= cfg.margin_in - 1e-4
            assert pl.top_in >= cfg.margin_in - 1e-4
            assert pl.left_in + pl.width_in <= cfg.slide_width_in - cfg.margin_in + 1e-4
            assert pl.top_in + pl.height_in <= cfg.slide_height_in - cfg.margin_in + 1e-4
            assert pl.width_in > 0.5
            assert pl.height_in > 0.5

        # A dense mosaic can use different counts while still serving both pages.
        assert all(7 <= len(rects) <= 13 for rects in by_slide.values())
        assert max(p.photo.taken_at for p in by_slide[0]) <= min(p.photo.taken_at for p in by_slide[1])

        # Verify pairwise non-overlap on each slide
        for slide_idx, rects in by_slide.items():
            for i in range(len(rects)):
                for j in range(i + 1, len(rects)):
                    a, b = rects[i], rects[j]
                    overlap_x = min(a.left_in + a.width_in, b.left_in + b.width_in) - max(a.left_in, b.left_in)
                    overlap_y = min(a.top_in + a.height_in, b.top_in + b.height_in) - max(a.top_in, b.top_in)
                    assert not (overlap_x > 1e-3 and overlap_y > 1e-3), (
                        f"Overlap on slide {slide_idx} ({orientation})"
                    )


def test_pptx_export_creates_two_editable_85x11_slides(tmp_path: Path) -> None:
    items = []
    base = datetime(2026, 2, 1, 12, 0)
    for i in range(6):
        img_path = tmp_path / f"photo_{i}.jpg"
        img = Image.new("RGB", (800, 600), (180, 210, 240))
        draw = ImageDraw.Draw(img)
        draw.rectangle([100, 300, 700, 580], fill=(80, 40, 20))
        img.save(img_path, format="JPEG")
        photo = PhotoItem(
            id=str(img_path),
            path=img_path,
            taken_at=base + timedelta(days=i * 30),
            width=800,
            height=600,
            selected=True,
        )
        items.append((photo, f"Trip Highlight {i + 1}"))

    out_pptx = tmp_path / "collage_2026.pptx"
    cfg = CollageConfig(orientation="portrait", title="2026 Family Highlights")
    placed = export_collage_pptx(items, out_pptx, config=cfg)

    assert out_pptx.exists()
    assert len(placed) == 6

    prs = Presentation(str(out_pptx))
    assert len(prs.slides) == 2
    assert abs(prs.slide_width.inches - 8.5) < 0.01
    assert abs(prs.slide_height.inches - 11.0) < 0.01

    all_texts = []
    pic_count = 0
    for slide in prs.slides:
        for shape in slide.shapes:
            if shape.shape_type == 13:  # MSO_SHAPE_TYPE.PICTURE
                pic_count += 1
            if shape.has_text_frame:
                all_texts.append(shape.text_frame.text)

    assert pic_count == 6
    assert "2026 Family Highlights" in all_texts
    for i in range(6):
        assert f"Trip Highlight {i + 1}" in all_texts


def test_pyside6_main_window_smoke(tmp_path: Path) -> None:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from app.ui.main_window import MainWindow

    win = MainWindow()
    assert win.windowTitle() == "Year-in-Review Photo Collage (PPTX)"

    # Simulate loaded photos directly to verify UI wiring without waiting on thread timers
    dt = datetime(2026, 6, 10, 10, 0)
    photos = []
    for i in range(4):
        p = tmp_path / f"gui_{i}.jpg"
        _save_jpeg_with_exif(p, (400, 300), (140, 180, 220), dt + timedelta(hours=i * 2), gps=(37.77, -122.42))
        photos.append(
            PhotoItem(
                id=str(p),
                path=p,
                taken_at=dt + timedelta(hours=i * 2),
                lat=37.77,
                lon=-122.42,
                width=400,
                height=300,
            )
        )

    win._on_scan_finished(photos)
    assert win.cluster_list.count() >= 1
    win._auto_pick_all()
    assert len(win._gather_selected_items()) > 0
    win.deleteLater()
    app.processEvents()


def test_local_prefilter_deduplicates_burst_and_keeps_sharpest(tmp_path: Path) -> None:
    dt = datetime(2026, 8, 1, 12, 0, 0)

    # Create 2 near-identical burst photos (one blurry/flat, one sharp) + 1 distinct photo
    blurry = tmp_path / "burst_blurry.jpg"
    sharp = tmp_path / "burst_sharp.jpg"
    distinct = tmp_path / "distinct.jpg"

    Image.new("RGB", (320, 240), (130, 140, 150)).save(blurry, format="JPEG")

    sharp_img = Image.new("RGB", (320, 240), (130, 140, 150))
    draw = ImageDraw.Draw(sharp_img)
    for x in range(10, 310, 16):
        draw.line([(x, 10), (x, 230)], fill=(25, 30, 35), width=2)
    sharp_img.save(sharp, format="JPEG")

    distinct_img = Image.new("RGB", (320, 240), (220, 220, 220))
    draw2 = ImageDraw.Draw(distinct_img)
    draw2.rectangle([0, 120, 320, 240], fill=(20, 30, 40))
    distinct_img.save(distinct, format="JPEG")

    photos = [
        PhotoItem(id="b1", path=blurry, taken_at=dt, width=320, height=240),
        PhotoItem(id="b2", path=sharp, taken_at=dt + timedelta(seconds=3), width=320, height=240),
        PhotoItem(id="d1", path=distinct, taken_at=dt + timedelta(hours=1), width=320, height=240),
    ]

    kept = local_prefilter_photos(photos, max_candidates=2)
    kept_ids = {p.id for p in kept}
    assert "b2" in kept_ids
    assert "d1" in kept_ids
    assert "b1" not in kept_ids


def test_ollama_vision_ranking_and_sorting_pipeline(tmp_path: Path, monkeypatch) -> None:
    dt = datetime(2026, 7, 10, 10, 0, 0)
    c1_photos = []
    c2_photos = []
    for i in range(4):
        p1 = tmp_path / f"trip_{i}.jpg"
        Image.new("RGB", (320, 240), (80 + i * 25, 140, 200)).save(p1, format="JPEG")
        c1_photos.append(
            PhotoItem(id=f"c1_{i}", path=p1, taken_at=dt + timedelta(hours=i), lat=37.86, lon=-119.53, width=320, height=240)
        )
        p2 = tmp_path / f"errand_{i}.jpg"
        Image.new("RGB", (320, 240), (90, 90, 90 + i * 20)).save(p2, format="JPEG")
        c2_photos.append(
            PhotoItem(id=f"c2_{i}", path=p2, taken_at=dt + timedelta(days=20, hours=i), lat=34.05, lon=-118.24, width=320, height=240)
        )

    clusters = cluster_activities(c1_photos + c2_photos, ClusterSettings(min_samples=2))
    assert len(clusters) == 2

    score_map = {
        "trip_0.jpg": (70.0, "Nice trail view"),
        "trip_1.jpg": (82.0, "Scenic hike with smiles"),
        "trip_2.jpg": (96.0, "Warm candid family celebration at overlook"),
        "trip_3.jpg": (60.0, "Trailhead sign"),
    }

    def fake_ollama_score(photo: PhotoItem, settings: OllamaSettings, preencoded_b64=None):
        score, reason = score_map.get(photo.path.name, (25.0, "Ordinary parking lot photo"))
        return score, reason, ""

    def fake_ollama_cluster(cluster, sample_photos, settings, preencoded_map=None):
        if any("trip_" in p.path.name for p in cluster.photos):
            return "Yosemite Family Waterfall Hike", 94.0, "Joyful multi-generational family adventure."
        return "Local Errands", 22.0, "Routine everyday snapshots."

    monkeypatch.setattr("app.ollama_ai.score_photo_for_family_engagement", fake_ollama_score)
    monkeypatch.setattr("app.ollama_ai.name_and_rank_cluster", fake_ollama_cluster)

    settings = OllamaSettings(
        max_photos_per_cluster=4,
        enable_local_prefilter=False,
    )

    ranked = analyze_clusters_with_ollama(clusters, settings)

    # Yosemite trip should be ranked #1 with AI name applied as default caption
    assert ranked[0].ai_name == "Yosemite Family Waterfall Hike"
    assert ranked[0].default_caption == "Yosemite Family Waterfall Hike"

    # Photos inside the cluster should be sorted strictly by AI score descending
    trip_names = [p.path.name for p in ranked[0].photos]
    assert trip_names == ["trip_2.jpg", "trip_1.jpg", "trip_0.jpg", "trip_3.jpg"]
    assert ranked[0].photos[0].ai_score == 96.0

    # Auto-pick should choose the top AI-scored photo
    compute_uniform_quotas(ranked, target_total=2)
    auto_select_suggested_photos(ranked)
    assert ranked[0].photos[0].selected is True


def test_ollama_does_not_replace_rank_with_fallback_for_invalid_responses(tmp_path, monkeypatch) -> None:
    path = tmp_path / "photo.jpg"
    Image.new("RGB", (240, 180)).save(path)
    date = datetime(2026, 4, 1)
    photos = [PhotoItem(str(i), path, date + timedelta(minutes=i)) for i in range(3)]
    clusters = cluster_activities(photos, ClusterSettings())
    cluster = clusters[0]
    original_score = cluster.score
    settings = OllamaSettings(enable_local_prefilter=False, max_photos_per_cluster=1)
    assert prefilter_cluster_photos(photos, settings) == [photos[1]]

    calls = []

    def invalid_response(url, payload, timeout_sec):
        calls.append(url)
        return {"message": {"content": '{"unexpected": "field"}'}}

    monkeypatch.setattr("app.ollama_ai._http_json", invalid_response)
    with pytest.raises(RuntimeError, match="Ollama analysis returned no results"):
        analyze_clusters_with_ollama(clusters, settings)

    assert len(calls) == 2  # one sampled photo and one activity request
    assert cluster.score == original_score
    assert cluster.ai_name is None and cluster.ai_importance is None
    assert all(photo.ai_caption is None and photo.ai_score is None for photo in photos)


def test_cpu_prefilter_pipelines_concurrently_with_ollama(tmp_path: Path, monkeypatch) -> None:
    import threading
    import time

    dt = datetime(2026, 4, 1, 10, 0, 0)
    photos = []
    for c_idx in range(3):
        for i in range(2):
            p = tmp_path / f"c{c_idx}_{i}.jpg"
            Image.new("RGB", (240, 180), (100 + c_idx * 40, 120 + i * 30, 180)).save(p, format="JPEG")
            photos.append(
                PhotoItem(
                    id=f"c{c_idx}_{i}",
                    path=p,
                    taken_at=dt + timedelta(days=c_idx * 30, hours=i),
                    lat=37.0 + c_idx * 2.0,
                    lon=-122.0,
                    width=240,
                    height=180,
                )
            )

    clusters = cluster_activities(photos, ClusterSettings(min_samples=2))
    assert len(clusters) == 3

    ollama_started_first = threading.Event()
    cpu_ran_during_ollama = threading.Event()

    orig_prefilter = prefilter_cluster_photos

    def tracked_prefilter(c_photos, settings, **kwargs):
        if ollama_started_first.is_set():
            cpu_ran_during_ollama.set()
        return orig_prefilter(c_photos, settings, **kwargs)

    def slow_ollama_score(photo, settings, preencoded_b64=None):
        assert preencoded_b64 is not None and len(preencoded_b64) > 20
        ollama_started_first.set()
        time.sleep(0.05)
        return 80.0, "Great shot", "Family outing"

    def fake_ollama_name(cluster, sample_photos, settings, preencoded_map=None):
        assert preencoded_map is not None and len(preencoded_map) > 0
        return f"Named {cluster.cluster_id}", 85.0, "Fun outing"

    monkeypatch.setattr("app.ollama_ai.prefilter_cluster_photos", tracked_prefilter)
    monkeypatch.setattr("app.ollama_ai.score_photo_for_family_engagement", slow_ollama_score)
    monkeypatch.setattr("app.ollama_ai.name_and_rank_cluster", fake_ollama_name)

    settings = OllamaSettings(
        max_photos_per_cluster=2,
        enable_local_prefilter=True,
    )
    scored_events = []
    cluster_events = []
    ranked = analyze_clusters_with_ollama(
        clusters,
        settings,
        on_photo_scored=lambda c, p: scored_events.append((c.cluster_id, p.path.name, p.ai_score)),
        on_cluster_updated=lambda c: cluster_events.append((c.ai_name, c.ai_importance)),
    )
    assert len(ranked) == 3
    assert len(scored_events) == 6
    assert len(cluster_events) == 3
    assert cpu_ran_during_ollama.is_set(), "Expected CPU prefiltering of later clusters to overlap with Ollama inference"


def test_handheld_shifted_burst_dedup_and_no_cap_prefilter(tmp_path: Path) -> None:
    dt = datetime(2026, 9, 1, 15, 0, 0)

    # Simulate a 4-shot handheld burst with slight camera pan/shift each second
    base_scene = Image.new("RGB", (360, 240), (140, 185, 230))
    draw = ImageDraw.Draw(base_scene)
    draw.rectangle([0, 140, 360, 240], fill=(70, 125, 65))
    draw.ellipse([140, 70, 220, 160], fill=(215, 165, 130))

    burst_photos = []
    for i in range(4):
        shift = i * 4  # slight handheld shift across consecutive frames
        frame = base_scene.crop((shift, 0, 320 + shift, 240))
        if i == 2:
            # Make shot #2 the sharpest by adding crisp detail
            d = ImageDraw.Draw(frame)
            for k in range(150, 210, 6):
                d.line([(k, 85), (k, 145)], fill=(50, 35, 30), width=1)
        p = tmp_path / f"burst_{i}.jpg"
        frame.save(p, format="JPEG")
        burst_photos.append(
            PhotoItem(id=f"burst_{i}", path=p, taken_at=dt + timedelta(seconds=i * 2), width=320, height=240)
        )

    # Add 2 distinct later scenes + 1 pitch-black pocket shot
    scene_b = Image.new("RGB", (320, 240), (30, 40, 60))
    ImageDraw.Draw(scene_b).rectangle([40, 40, 280, 200], fill=(220, 150, 50))
    p_b = tmp_path / "scene_b.jpg"
    scene_b.save(p_b, format="JPEG")

    scene_c = Image.new("RGB", (320, 240), (210, 80, 90))
    ImageDraw.Draw(scene_c).ellipse([60, 40, 260, 200], fill=(240, 240, 200))
    p_c = tmp_path / "scene_c.jpg"
    scene_c.save(p_c, format="JPEG")

    pocket = tmp_path / "pocket_black.jpg"
    Image.new("RGB", (320, 240), (4, 4, 4)).save(pocket, format="JPEG")

    all_photos = burst_photos + [
        PhotoItem(id="scene_b", path=p_b, taken_at=dt + timedelta(minutes=2), width=320, height=240),
        PhotoItem(id="scene_c", path=p_c, taken_at=dt + timedelta(minutes=10), width=320, height=240),
        PhotoItem(id="pocket", path=pocket, taken_at=dt + timedelta(minutes=15), width=320, height=240),
    ]

    # max_candidates=0 -> return ALL surviving photos (burst collapsed to sharpest + 2 distinct scenes, pocket dropped)
    kept = local_prefilter_photos(all_photos, max_candidates=0)
    kept_ids = [p.id for p in kept]
    assert kept_ids == ["burst_2", "scene_b", "scene_c"]


def test_subject_visibility_caps_tiny_people_score(tmp_path: Path, monkeypatch) -> None:
    from app.ollama_ai import score_photo_for_family_engagement

    p = tmp_path / "distant.jpg"
    Image.new("RGB", (320, 240), (140, 180, 220)).save(p, format="JPEG")
    photo = PhotoItem(id="d1", path=p, taken_at=datetime(2026, 6, 1, 12, 0), width=320, height=240)

    def fake_chat(settings, prompt, images_b64):
        assert "tiny" in prompt.lower() and "subject visibility" in prompt.lower()
        return {
            "subject_visibility": "tiny_or_distant",
            "score": 88,
            "caption": "Distant mountain ridge hikers",
            "reason": "Nice mountain view but people are tiny specks",
        }

    monkeypatch.setattr("app.ollama_ai._ollama_chat_json", fake_chat)
    score, reason, caption = score_photo_for_family_engagement(photo, OllamaSettings())
    assert score <= 55.0
    assert "tiny" in reason.lower()
    assert caption == "Distant mountain ridge hikers"

    # Verify effective_caption precedence: custom_caption > ai_caption > cluster_default
    photo.ai_caption = caption
    assert photo.effective_caption("Cluster Default") == "Distant mountain ridge hikers"
    photo.custom_caption = "My Custom Caption"
    assert photo.effective_caption("Cluster Default") == "My Custom Caption"
    photo.custom_caption = ""
    assert photo.effective_caption("Cluster Default") == ""
