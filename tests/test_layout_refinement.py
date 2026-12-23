import json
import re
from base64 import b64decode
from dataclasses import replace
from datetime import datetime
from http.client import RemoteDisconnected
from io import BytesIO
from threading import Event
from urllib.error import HTTPError

import pytest
from PIL import Image

from app.layout_engine import compute_two_page_layout
from app.layout_refinement import _spread, refine_collage_layout
from app.models import CollageConfig, OllamaSettings, PhotoItem, PlacedPhoto
from app.ollama_ai import OllamaConnectionError, estimate_photo_subject_size, score_photo_for_family_engagement
from app.subject_layout import (
    SUBJECT_SIZE_MAX,
    SUBJECT_SIZE_MIN,
    bounded_subject_size,
    equalize_subject_sizes,
)


@pytest.fixture
def selected(tmp_path):
    results = []
    for i, size in enumerate([(320, 240), (320, 240), (210, 280), (360, 220), (240, 240), (280, 320)]):
        path = tmp_path / f"{i}.jpg"
        Image.new("RGB", size, (80, 120, 160)).save(path)
        results.append((PhotoItem(str(i), path, datetime(2026, 8, i + 1), width=size[0], height=size[1]), "Photo"))
    return results


def test_tiny_groups_and_landmarks_cannot_dominate_and_text_uses_letter_height():
    assert bounded_subject_size("face", 0.001) == bounded_subject_size("object", 0.05) == SUBJECT_SIZE_MIN
    assert bounded_subject_size("face", 0.9) == bounded_subject_size("object", 1.1) == SUBJECT_SIZE_MAX
    assert bounded_subject_size("text", 0.1) == pytest.approx(bounded_subject_size("face", 0.3))
    assert bounded_subject_size("none", 0) == 0.25


def test_refinement_keeps_both_photos_and_can_enlarge_a_smaller_one(selected):
    config = CollageConfig()
    large_face, distant_text = (p for p, _ in selected[:2])
    layout = [
        PlacedPhoto(large_face, "", 0, 0.35, 0.35, 7.8, 5.85),
        PlacedPhoto(distant_text, "", 1, 0.35, 0.35, 7.8, 5.85),
    ]
    sizes = {large_face.id: 0.45, distant_text.id: bounded_subject_size("text", 0.045)}
    outcome = equalize_subject_sizes(layout, config, sizes)
    assert {p.photo.id for p in outcome} == {large_face.id, distant_text.id}
    assert _spread(outcome, sizes) <= _spread(layout, sizes) + 1e-6
    for placed in outcome:
        assert placed.width_in / placed.height_in == pytest.approx(placed.photo.aspect_ratio)

    layout[1] = replace(layout[1], width_in=5, height_in=3.75)
    outcome = equalize_subject_sizes(layout, config, sizes)
    assert outcome[1].width_in > layout[1].width_in


def test_balancing_does_not_modify_photo_files(selected):
    before = {photo.path: (photo.path.stat().st_mtime_ns, photo.path.stat().st_size) for photo, _ in selected}
    baseline = compute_two_page_layout(selected, CollageConfig())
    scores = dict(zip((p.id for p, _ in selected), [.12, .43, .23, .40, .16, .37]))
    equalize_subject_sizes(baseline, CollageConfig(), scores, selected=selected)
    after = {photo.path: (photo.path.stat().st_mtime_ns, photo.path.stat().st_size) for photo, _ in selected}
    assert after == before


@pytest.mark.parametrize("with_title", [True, False])
def test_balancing_preserves_picks_packing_and_aspect_ratio(selected, with_title):
    config = CollageConfig(title="Our year", include_title=with_title)
    baseline = compute_two_page_layout(selected, config)
    scores = dict(zip((p.id for p, _ in selected), [.12, .45, .12, .45, .12, .45]))
    layout = equalize_subject_sizes(baseline, config, scores, selected=selected)
    assert _spread(layout, scores) <= _spread(baseline, scores) + 1e-6
    assert {p.photo.id for p in layout} == {p.id for p, _ in selected}
    for i, p in enumerate(layout):
        assert p.caption == "Photo"
        assert p.width_in / p.height_in == pytest.approx(p.photo.aspect_ratio)
        top = config.margin_in + (config.title_height_in + config.gutter_in if with_title and p.slide_index == 0 else 0)
        assert p.left_in >= config.margin_in - 1e-6 and p.top_in >= top - 1e-6
        assert p.left_in + p.width_in <= config.slide_width_in - config.margin_in + 1e-6
        assert p.top_in + p.height_in <= config.slide_height_in - config.margin_in + 1e-6
        for other in layout[:i]:
            if other.slide_index == p.slide_index:
                assert max(
                    p.left_in - other.left_in - other.width_in, other.left_in - p.left_in - p.width_in,
                    p.top_in - other.top_in - other.height_in, other.top_in - p.top_in - p.height_in,
                ) >= config.gutter_in - 1e-6


def test_refinement_sends_one_photo_per_request_and_reuses_measurements(selected, monkeypatch):
    calls = []

    def fake_http(url, *, payload, timeout_sec):
        message, = payload["messages"]
        encoded, = message["images"]
        with Image.open(BytesIO(b64decode(encoded))) as im:
            assert im.format == "JPEG" and im.size != (927, 1200)
        prompt = message["content"]
        calls.append((url, payload["model"], timeout_sec))
        if "linear size measurement" not in prompt:
            return {"message": {"content": '{"score":75,"caption":"A family moment"}'}}
        assert "median visible head height" in prompt
        assert "typical letter height" in prompt
        assert payload["options"]["temperature"] == 0
        kind, percent = [("face", 48), ("text", 4), ("object", 15)][(len(calls) - 2) % 3]
        return {"message": {"content": json.dumps({"kind": kind, "percent": percent})}}

    monkeypatch.setattr("app.ollama_ai._http_json", fake_http)
    default_host = OllamaSettings().host_url.rstrip("/")
    settings = OllamaSettings(host_url=f"{default_host}/ollama/", timeout_sec=37)
    expected_url = f"{default_host}/ollama/api/chat"
    assert score_photo_for_family_engagement(selected[0][0], settings)[2] == "A family moment"
    cache = {}
    first = refine_collage_layout(selected, CollageConfig(), settings, cache=cache)
    assert first.estimated == 6 and first.after <= first.before + 1e-6
    assert calls == [(expected_url, settings.model, 37)] * 7

    second = refine_collage_layout(selected, CollageConfig(), settings, cache=cache)
    assert second.layout == first.layout
    assert len(calls) == 7
    Image.new("RGB", (640, 480), "orange").save(selected[0][0].path)
    refine_collage_layout(selected, CollageConfig(orientation="landscape"), settings, cache=cache)
    assert len(calls) == 8
    refine_collage_layout(selected, CollageConfig(), replace(settings, model="alternate"), cache=cache)
    assert len(calls) == 14


def test_cancellation_keeps_completed_estimate_but_does_not_apply_partial_layout(selected, monkeypatch):
    event = Event()
    cache = {}

    def estimate(*args):
        event.set()
        return "face", .20

    monkeypatch.setattr("app.layout_refinement.estimate_photo_subject_size", estimate)
    result = refine_collage_layout(selected, CollageConfig(), OllamaSettings(), cancel_event=event, cache=cache)
    assert result.layout is None
    assert len(cache) == 1


@pytest.mark.parametrize("bad_percent", [True, "nan", "inf", 0, -30, None])
def test_invalid_measurement_does_not_get_an_arbitrary_size(selected, monkeypatch, bad_percent):
    monkeypatch.setattr("app.ollama_ai._ollama_chat_json",
                        lambda *args, **kwargs: {"kind": "face", "percent": bad_percent})
    with pytest.raises(ValueError, match="valid subject-size estimate"):
        estimate_photo_subject_size(selected[0][0], OllamaSettings())


def test_ollama_server_error_distinguishes_configured_host_from_runner_detail(selected, monkeypatch):
    settings = OllamaSettings()
    endpoint = f"{settings.host_url.rstrip('/')}/api/chat"

    def fail(request, *, timeout):
        assert request.full_url == endpoint
        body = b'{"error":"model runner closed the connection"}'
        raise HTTPError(request.full_url, 500, "Internal Server Error", None, BytesIO(body))

    monkeypatch.setattr("app.ollama_ai.urllib.request.urlopen", fail)
    with pytest.raises(RuntimeError, match=re.escape(f"Ollama at {endpoint} returned HTTP 500")) as error:
        estimate_photo_subject_size(selected[0][0], settings)
    assert "model runner closed the connection" in str(error.value)


def test_ollama_disconnect_reports_configured_endpoint(selected, monkeypatch):
    settings = OllamaSettings()
    endpoint = f"{settings.host_url.rstrip('/')}/api/chat"

    def disconnect(request, *, timeout):
        raise RemoteDisconnected("Remote end closed connection without response")

    monkeypatch.setattr("app.ollama_ai.urllib.request.urlopen", disconnect)
    with pytest.raises(OllamaConnectionError, match=rf"{re.escape(endpoint)}.*closed connection"):
        estimate_photo_subject_size(selected[0][0], settings)
