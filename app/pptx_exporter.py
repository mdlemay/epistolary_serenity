"""PPTX exporter generating an editable 2-slide 8.5x11 photo collage with overlaid captions."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Callable, Optional

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml import parse_xml
from pptx.oxml.ns import nsdecls
from pptx.util import Inches, Pt

from app.caption_placement import find_best_caption_box
from app.layout_engine import compute_two_page_layout
from app.models import PRINT_DPI, CaptionBox, CollageConfig, PhotoItem, PlacedPhoto
from app.scanner import load_oriented_image


def _set_shape_fill_alpha(shape, alpha: float) -> None:
    """Apply OOXML transparency (alpha 0..1) to a shape's solidFill."""
    alpha_val = int(round(max(0.0, min(1.0, alpha)) * 100000))
    sp_pr = shape._element.spPr
    solid_fill = sp_pr.find("{http://schemas.openxmlformats.org/drawingml/2006/main}solidFill")
    if solid_fill is None:
        return
    srgb = solid_fill.find("{http://schemas.openxmlformats.org/drawingml/2006/main}srgbClr")
    if srgb is None:
        return
    for existing in list(srgb.findall("{http://schemas.openxmlformats.org/drawingml/2006/main}alpha")):
        srgb.remove(existing)
    alpha_el = parse_xml(f'<a:alpha {nsdecls("a")} val="{alpha_val}"/>')
    srgb.append(alpha_el)


def _prepare_export_image(
    path: Path,
    target_w_in: float,
    target_h_in: float,
    dpi: int = PRINT_DPI,
) -> tuple[Image.Image, float, float, float, float]:
    """Load and fit the entire oriented photo inside the planned rectangle.

    Returns ``(pil_img, offset_x_in, offset_y_in, actual_w_in, actual_h_in)``.
    """
    max_px = max(1200, int(round(max(target_w_in, target_h_in) * dpi)))
    img = load_oriented_image(path, max_size=(max_px, max_px))
    img_ar = img.width / img.height
    slot_ar = target_w_in / target_h_in
    if img_ar >= slot_ar:
        actual_w = target_w_in
        actual_h = target_w_in / img_ar
    else:
        actual_h = target_h_in
        actual_w = target_h_in * img_ar
    off_x = (target_w_in - actual_w) * 0.5
    off_y = (target_h_in - actual_h) * 0.5
    return img, off_x, off_y, actual_w, actual_h


def _add_caption_overlay(
    slide,
    caption: str,
    photo_left: float,
    photo_top: float,
    photo_w: float,
    photo_h: float,
    box: CaptionBox,
    config: CollageConfig,
) -> None:
    """Add an editable rounded-pill caption overlay shape above the photo."""
    cap_left = photo_left + box.rel_x * photo_w
    cap_top = photo_top + box.rel_y * photo_h
    cap_w = max(0.65, box.rel_w * photo_w)
    cap_h = max(0.24, box.rel_h * photo_h)

    # Keep caption strictly inside the photo bounds
    if cap_left + cap_w > photo_left + photo_w - 0.03:
        cap_left = max(photo_left + 0.03, photo_left + photo_w - cap_w - 0.03)
    if cap_top + cap_h > photo_top + photo_h - 0.03:
        cap_top = max(photo_top + 0.03, photo_top + photo_h - cap_h - 0.03)

    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(cap_left),
        Inches(cap_top),
        Inches(cap_w),
        Inches(cap_h),
    )
    # Subtle pill corner rounding
    if shape.adjustments:
        shape.adjustments[0] = 0.22

    shape.fill.solid()
    shape.fill.fore_color.rgb = RGBColor(*box.bg_color)
    _set_shape_fill_alpha(shape, box.bg_alpha)
    shape.line.fill.background()

    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)

    p = tf.paragraphs[0]
    p.text = caption
    if box.alignment == "right":
        p.alignment = PP_ALIGN.RIGHT
    elif box.alignment == "center":
        p.alignment = PP_ALIGN.CENTER
    else:
        p.alignment = PP_ALIGN.LEFT

    # Scale font slightly down for smaller photo slots so text fits cleanly
    font_pt = config.caption_font_pt
    if photo_w < 2.2 or photo_h < 1.8:
        font_pt = max(8.0, font_pt - 1.5)
    elif len(caption) > 42:
        font_pt = max(8.5, font_pt - 1.0)

    run = p.runs[0] if p.runs else p.add_run()
    run.font.name = config.font_name
    run.font.size = Pt(font_pt)
    run.font.bold = True
    run.font.color.rgb = RGBColor(*box.text_color)


def export_collage_pptx(
    selected_items: list[tuple[PhotoItem, str]],
    output_path: Path | str,
    config: Optional[CollageConfig] = None,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    *,
    layout: Optional[list[PlacedPhoto]] = None,
) -> list[PlacedPhoto]:
    """Generate a 2-slide 8.5x11 PPTX collage with background-aware caption overlays."""
    if config is None:
        config = CollageConfig()

    placed_photos = layout if layout is not None else compute_two_page_layout(selected_items, config)

    prs = Presentation()
    prs.slide_width = Inches(config.slide_width_in)
    prs.slide_height = Inches(config.slide_height_in)
    blank_layout = prs.slide_layouts[6]

    slides = [prs.slides.add_slide(blank_layout), prs.slides.add_slide(blank_layout)]

    # Subtle clean white slide background
    for slide in slides:
        bg_fill = slide.background.fill
        bg_fill.solid()
        bg_fill.fore_color.rgb = RGBColor(255, 255, 255)

    # Optional title header on Front (Slide 1)
    if config.has_title:
        title_box = slides[0].shapes.add_textbox(
            Inches(config.margin_in),
            Inches(config.margin_in * 0.75),
            Inches(config.slide_width_in - 2.0 * config.margin_in),
            Inches(config.title_height_in),
        )
        tf = title_box.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.text = config.title.strip()
        p.alignment = PP_ALIGN.CENTER
        run = p.runs[0]
        run.font.name = config.font_name
        run.font.size = Pt(22)
        run.font.bold = True
        run.font.color.rgb = RGBColor(32, 36, 44)

    total = len(placed_photos)
    for idx, placed in enumerate(placed_photos, start=1):
        if progress_cb is not None:
            progress_cb(idx, total, placed.photo.path.name)

        slide = slides[placed.slide_index]
        export_img, off_x, off_y, actual_w, actual_h = _prepare_export_image(
            placed.photo.path,
            placed.width_in,
            placed.height_in,
        )

        img_left = placed.left_in + off_x
        img_top = placed.top_in + off_y

        buf = io.BytesIO()
        export_img.save(buf, format="JPEG", quality=92, optimize=True)
        buf.seek(0)
        slide.shapes.add_picture(
            buf,
            Inches(img_left),
            Inches(img_top),
            Inches(actual_w),
            Inches(actual_h),
        )

        caption_text = placed.caption.strip()
        if caption_text:
            box = find_best_caption_box(
                export_img,
                caption_text,
                box_aspect_override=actual_w / max(actual_h, 1e-4),
            )
            placed.caption_box = box
            if box is not None:
                _add_caption_overlay(
                    slide=slide,
                    caption=caption_text,
                    photo_left=img_left,
                    photo_top=img_top,
                    photo_w=actual_w,
                    photo_h=actual_h,
                    box=box,
                    config=config,
                )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out))
    return placed_photos
