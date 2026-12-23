from datetime import datetime, timedelta
from io import BytesIO
from math import log2

import pytest
import z3
from PIL import Image, ImageDraw
from pptx import Presentation

from app.layout_engine import compute_two_page_layout, compute_z3_two_page_layout
from app.models import PRINT_DPI, CollageConfig, PhotoItem, PlacedPhoto
from app.mosaic_layout import MosaicPlanner
from app.pptx_exporter import export_collage_pptx


def _items(tmp_path, dimensions, dates):
    items = []
    for i, ((width, height), date) in enumerate(zip(dimensions, dates, strict=True)):
        path = tmp_path / f"photo-{i}.png"
        Image.new("RGB", (width, height), (80, 120, 160)).save(path)
        items.append((PhotoItem(str(i), path, date, width=width, height=height), ""))
    return items


def test_default_layout_splits_at_event_gap(tmp_path):
    date = datetime(2026, 8, 1)
    dates = [date + timedelta(days=0 if i < 5 else 60, minutes=i * 10) for i in range(12)]
    items = _items(tmp_path, [(1500, 1000)] * 12, dates)
    layout = compute_two_page_layout(list(reversed(items)), CollageConfig(title="Year in Review"))

    assert [placement.photo for placement in layout] == [photo for photo, _ in items]
    assert [placement.slide_index for placement in layout] == [0] * 5 + [1] * 7


def test_optimizer_uses_z3_and_splits_at_event_gap(tmp_path, monkeypatch):
    optimized = []
    original_check = z3.Optimize.check

    def check(solver, *args):
        answer = original_check(solver, *args)
        optimized.append(answer)
        return answer

    monkeypatch.setattr(z3.Optimize, "check", check)
    date = datetime(2026, 8, 1)
    dates = [date + timedelta(days=0 if i < 5 else 60, minutes=i * 10) for i in range(12)]
    items = _items(tmp_path, [(1500, 1000)] * 12, dates)
    layout = compute_z3_two_page_layout(list(reversed(items)), CollageConfig(title="Year in Review"))

    assert optimized == [z3.sat]
    assert [placement.photo for placement in layout] == [photo for photo, _ in items]
    assert [placement.slide_index for placement in layout] == [0] * 5 + [1] * 7


@pytest.mark.parametrize("orientation", ["portrait", "landscape"])
def test_dense_packing_preserves_extreme_aspects_and_margins(tmp_path, orientation):
    n = 45
    date = datetime(2026, 1, 1)
    dimensions = [(1500, 1000), (1000, 1500), (4000, 1000), (1000, 4000), (1000, 1000)]
    items = _items(tmp_path, [dimensions[i % len(dimensions)] for i in range(n)], [
        date + timedelta(days=i // 5 * 14, minutes=i * 20) for i in range(n)
    ])
    config = CollageConfig(orientation=orientation, title="Our year")
    layout = compute_two_page_layout(items, config)
    assert len(layout) == n
    assert [p.photo for p in layout] == [photo for photo, _ in items]
    content_width = config.slide_width_in - 2 * config.margin_in
    content_height = config.slide_height_in - 2 * config.margin_in
    title_reserve = config.title_height_in + config.gutter_in
    used_area = sum(p.width_in * p.height_in for p in layout)
    assert used_area / (content_width * (2 * content_height - title_reserve)) > 0.78
    for i, a in enumerate(layout):
        assert a.width_in / a.height_in == pytest.approx(a.photo.aspect_ratio)
        assert a.left_in >= config.margin_in - 1e-8
        assert a.top_in >= config.margin_in + (title_reserve if a.slide_index == 0 else 0) - 1e-8
        assert a.left_in + a.width_in <= config.slide_width_in - config.margin_in + 1e-8
        assert a.top_in + a.height_in <= config.slide_height_in - config.margin_in + 1e-8
        for b in layout[i + 1:]:
            if a.slide_index != b.slide_index:
                continue
            x_gap = max(a.left_in - b.left_in - b.width_in, b.left_in - a.left_in - a.width_in)
            y_gap = max(a.top_in - b.top_in - b.height_in, b.top_in - a.top_in - a.height_in)
            assert max(x_gap, y_gap) >= config.gutter_in - 1e-8


def test_pptx_keeps_edge_pixels_even_in_a_legacy_crop_slot(tmp_path):
    path = tmp_path / "strip.png"
    image = Image.new("RGB", (600, 200), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 59, 199), fill="red")
    draw.rectangle((540, 0, 599, 199), fill="blue")
    image.save(path)
    photo = PhotoItem("strip", path, datetime(2026, 1, 1), width=600, height=200)
    slot = PlacedPhoto(photo, "", 0, 1.0, 1.0, 3.0, 3.0)
    output = tmp_path / "uncropped.pptx"

    export_collage_pptx([(photo, "")], output, config=CollageConfig(crop_to_fill=True), layout=[slot])

    picture = Presentation(str(output)).slides[0].shapes[0]
    assert picture.width.inches == pytest.approx(3.0)
    assert picture.height.inches == pytest.approx(1.0)
    assert picture.top.inches == pytest.approx(2.0)
    assert (picture.crop_left, picture.crop_right, picture.crop_top, picture.crop_bottom) == (0, 0, 0, 0)
    with Image.open(BytesIO(picture.image.blob)) as exported:
        assert exported.size == (600, 200)
        assert exported.getpixel((10, 100))[0] > 220
        assert exported.getpixel((590, 100))[2] > 220


def test_title_opt_out_reclaims_top_margin_and_omits_text(tmp_path):
    source = tmp_path / "wide.png"
    Image.new("RGB", (600, 200), "blue").save(source)
    photo = PhotoItem("wide", source, datetime(2026, 1, 1), width=600, height=200)
    items = [(photo, "")]
    titled = CollageConfig(title="Year in Review")
    title_off = CollageConfig(title="Year in Review", include_title=False)
    titled_top = titled.margin_in + titled.title_height_in + titled.gutter_in
    assert compute_two_page_layout(items, titled)[0].top_in == pytest.approx(titled_top)
    assert compute_two_page_layout(items, title_off)[0].top_in == pytest.approx(title_off.margin_in)
    assert compute_two_page_layout(items, CollageConfig(title="  "))[0].top_in == pytest.approx(title_off.margin_in)

    output = tmp_path / "no-title.pptx"
    export_collage_pptx(items, output, config=title_off)
    shapes = Presentation(str(output)).slides[0].shapes
    assert len(shapes) == 1
    assert shapes[0].top.inches == pytest.approx(title_off.margin_in, abs=1e-6)
    assert shapes[0].shape_type == 13  # picture, not a title box


def test_staggered_mosaic_cuts_resizing_and_whitespace(tmp_path, monkeypatch):
    date = datetime(2026, 1, 1)
    items = _items(
        tmp_path,
        [(740, 2450), (1100, 1200), (1100, 1200)] * 2,
        [date + timedelta(days=(i // 3) * 60, minutes=i * 15) for i in range(6)],
    )
    config = CollageConfig(include_title=False)
    mosaic = compute_z3_two_page_layout(items, config)
    monkeypatch.setattr(MosaicPlanner, "placements", lambda *_args: [])
    rows = compute_z3_two_page_layout(items, config)

    assert [p.slide_index for p in mosaic] == [0, 0, 0, 1, 1, 1]
    tall, upper, lower = mosaic[:3]
    assert tall.top_in == pytest.approx(upper.top_in)
    assert upper.left_in == pytest.approx(lower.left_in)
    assert upper.top_in + upper.height_in < lower.top_in < tall.top_in + tall.height_in
    assert tall.left_in + tall.width_in < lower.left_in

    def area(layout):
        return sum(p.width_in * p.height_in for p in layout)

    def scale_loss(layout):
        return sum(abs(log2(PRINT_DPI * p.width_in / p.photo.width)) for p in layout)

    assert area(mosaic) > area(rows) * 1.3
    assert scale_loss(mosaic) < scale_loss(rows) / 4
