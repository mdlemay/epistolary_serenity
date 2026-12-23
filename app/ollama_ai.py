"""Remote/local Ollama vision-model integration for activity naming, ranking, and photo scoring."""

from __future__ import annotations

import base64
import http.client
import io
import json
import logging
import math
import os
import queue
import re
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Optional

from app.models import ActivityCluster, OllamaSettings, PhotoItem
from app.prefilter import prefilter_cluster_photos
from app.scanner import load_oriented_image

logger = logging.getLogger(__name__)


class OllamaConnectionError(RuntimeError):
    """The configured server or model could not accept requests."""


_PHOTO_SCORE_PROMPT = """You are curating a printed 8.5x11 Year-in-Review photo collage for family or friends, where each photo is printed small (2-3 inches wide).
Evaluate this photo for how likely it is to generate high, positive engagement (likes, warm comments, shares) amongst family members or friends on a social network.

CRITICAL — Subject visibility & print scale:
- First judge how clearly visible and recognizable the main subjects (especially people's faces, expressions, or pets) are in the frame.
- STRONGLY REWARD close-ups, medium shots, and clear group portraits where faces and smiles fill a meaningful part of the image and remain immediately recognizable when printed small.
- HEAVILY PENALIZE wide or distant shots where people are tiny, far away, silhouettes, or too small to clearly see their faces/expressions (cap distant tiny-people photos at 55 or below).
- Pure scenic/landscape/food/landmark photos with NO people can score well only if visually striking and iconic (typically 55-75 max compared to 80-100 for great clearly-visible group portraits).
- Penalize blurry/out-of-focus shots, accidental photos, backs of heads, dark/unflattering frames, screenshots, documents, or mundane clutter.

Also write a warm, concise 2-6 word caption describing this specific photo for the collage overlay (no quotes, no emojis).

Respond ONLY with valid JSON:
{"subject_visibility": "<prominent|medium|tiny_or_distant|no_people>", "score": <integer 0-100>, "caption": "<2-6 word photo caption>", "reason": "<concise 6-12 word reason mentioning subject visibility>"}"""

_CLUSTER_NAME_PROMPT = """You are curating a Year-in-Review photo collage for family or friends.
These sample photos belong to one clustered activity.
Metadata:
- Location: {location}
- Dates: {dates}
- Total photos in activity: {count}
- Sample photo notes: {notes}

Tasks:
1. Give this activity a warm, specific, concise title (3 to 7 words, no quotes) suitable as a collage caption (e.g., "Yosemite Group Waterfall Hike" or "Lake Tahoe Summer Boat Day").
2. Rate its Year-in-Review importance & social-engagement appeal for family or friends from 0 to 100 (higher for memorable trips, milestones, group gatherings, and joyful moments; lower for routine errands or mundane everyday snapshots).
3. Provide a brief 1-sentence summary of why this activity is memorable (or routine).

Respond ONLY with valid JSON:
{{"name": "<3-7 word title>", "importance": <integer 0-100>, "summary": "<short 1-sentence summary>"}}"""


def normalize_host_url(host_url: str) -> str:
    url = host_url.strip().rstrip("/")
    if not url:
        return "http://localhost:11434"
    if not url.startswith(("http://", "https://")):
        url = "http://" + url
    return url


def _http_json(
    url: str,
    payload: Optional[dict] = None,
    timeout_sec: float = 30.0,
) -> dict:
    headers = {"Accept": "application/json"}
    data: Optional[bytes] = None
    method = "GET"
    if payload is not None:
        method = "POST"
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        # Ollama may include a loopback address in errors from its own model
        # runner. Keep that detail separate from the endpoint we contacted.
        endpoint = exc.geturl() or url
        error = OllamaConnectionError if exc.code in (401, 403, 404) else RuntimeError
        raise error(f"Ollama at {endpoint} returned HTTP {exc.code}:\n{body[:300]}") from exc
    except urllib.error.URLError as exc:
        raise OllamaConnectionError(f"Could not reach Ollama at {url}: {exc.reason}") from exc
    except TimeoutError as exc:
        raise OllamaConnectionError(f"Ollama request timed out at {url}") from exc
    except (OSError, http.client.HTTPException) as exc:
        raise OllamaConnectionError(f"Ollama connection failed at {url}: {exc}") from exc


def list_ollama_models(host_url: str, timeout_sec: float = 10.0) -> list[str]:
    """Fetch available model names from a local or remote Ollama server."""
    base = normalize_host_url(host_url)
    data = _http_json(f"{base}/api/tags", payload=None, timeout_sec=timeout_sec)
    models = data.get("models", [])
    names = [str(m.get("name", "")).strip() for m in models if m.get("name")]
    return sorted(set(names))


def _encode_image_b64(path: Path, max_px: int = 512) -> str:
    img = load_oriented_image(path, max_size=(max_px, max_px))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=82, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_json_object(text: str) -> dict:
    """Parse JSON from model output, tolerating markdown fences or surrounding text."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return {}


def _ollama_chat_json(
    settings: OllamaSettings,
    prompt: str,
    images_b64: list[str],
    *,
    temperature: float = 0.2,
) -> dict:
    base = normalize_host_url(settings.host_url)
    payload = {
        "model": settings.model,
        "stream": False,
        "format": "json",
        "options": {"temperature": temperature},
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": images_b64,
            }
        ],
    }
    resp = _http_json(f"{base}/api/chat", payload=payload, timeout_sec=settings.timeout_sec)
    content = resp.get("message", {}).get("content", "")
    parsed = _extract_json_object(str(content))
    if not parsed:
        raise ValueError(f"Ollama model '{settings.model}' did not return usable JSON.")
    return parsed


_SUBJECT_SIZE_PROMPT = """Estimate the size of one representative visual detail in this single photo.
This is a linear size measurement, not an aesthetic rating, area percentage, or zoom recommendation.
Use the shorter edge of the whole photo as the ruler. For example, 30 pixels of detail in a
600-by-400 image is 7.5 percent. Do not identify people.

* If people are the main subjects, use the median visible head height among the main people,
  not the biggest head, the whole body, or the group's bounding box. Return kind "face".
* Otherwise pick a distinguishing visual detail of the main subject (e.g. pet head, landmark,
  flower, or food). For a landmark, use its recognizable narrow dimension, not the whole scene.
  Return kind "object". If important visible text is the main detail (e.g. a sign), use the
  typical letter height of that text, not the block of text or the sign. Return kind "text".
* If there is no meaningful detail to measure, return kind "none" and percent 0.

Return only JSON: {"kind":"face|object|text|none","percent":<estimated size as a percent of the
shorter photo edge, without a percent sign>}"""


def estimate_photo_subject_size(photo: PhotoItem, settings: OllamaSettings) -> tuple[str, float]:
    """Return the representative detail kind and its linear size relative to the short edge."""
    image = _encode_image_b64(photo.path, max_px=settings.max_image_px)
    response = _ollama_chat_json(settings, _SUBJECT_SIZE_PROMPT, [image], temperature=0.0)
    kind = str(response.get("kind", "")).strip().lower()
    if kind == "none":
        return kind, 0.0
    percent = response.get("percent")
    try:
        size = float(percent)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Ollama did not return a valid subject-size estimate.") from exc
    if kind not in ("face", "object", "text") or isinstance(percent, bool) or not math.isfinite(size) or size <= 0:
        raise ValueError("Ollama did not return a valid subject-size estimate.")
    return kind, size / 100


def score_photo_for_family_engagement(
    photo: PhotoItem,
    settings: OllamaSettings,
    preencoded_b64: Optional[str] = None,
) -> tuple[float, str, str]:
    """Score a single photo (0-100) for positive family engagement and suggest a short caption."""
    img_b64 = preencoded_b64 if preencoded_b64 is not None else _encode_image_b64(photo.path, max_px=settings.max_image_px)
    parsed = _ollama_chat_json(settings, _PHOTO_SCORE_PROMPT, [img_b64])

    try:
        score = float(parsed["score"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Ollama did not return a valid photo score.") from exc
    score = max(0.0, min(100.0, score))

    # Enforce a hard ceiling if the model itself reports people/subjects are tiny or distant
    visibility = str(parsed.get("subject_visibility", "")).strip().lower()
    if visibility in ("tiny_or_distant", "tiny", "distant"):
        score = min(score, 55.0)

    reason = str(parsed.get("reason") or "").strip()
    if len(reason) > 120:
        reason = reason[:117] + "..."

    caption = str(parsed.get("caption") or "").strip().strip('"').strip("'")
    if len(caption) > 64:
        caption = caption[:61] + "..."
    return score, reason, caption


def name_and_rank_cluster(
    cluster: ActivityCluster,
    sample_photos: list[PhotoItem],
    settings: OllamaSettings,
    preencoded_map: Optional[dict[str, str]] = None,
) -> tuple[str, float, str]:
    """Ask Ollama to name an activity cluster and rate its year-in-review importance (0-100)."""
    images_b64 = [
        (
            preencoded_map[p.id]
            if preencoded_map is not None and p.id in preencoded_map
            else _encode_image_b64(p.path, max_px=settings.max_image_px)
        )
        for p in sample_photos[:4]
    ]
    notes = "; ".join(p.ai_reason for p in sample_photos[:4] if p.ai_reason) or "N/A"
    prompt = _CLUSTER_NAME_PROMPT.format(
        location=cluster.location_name,
        dates=cluster.date_range_str,
        count=len(cluster.photos),
        notes=notes,
    )
    parsed = _ollama_chat_json(settings, prompt, images_b64)

    name = str(parsed.get("name") or "").strip().strip('"').strip("'")
    if not name:
        raise ValueError("Ollama did not return an activity name.")
    if len(name) > 64:
        name = name[:61] + "..."

    try:
        importance = float(parsed["importance"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Ollama did not return a valid activity importance score.") from exc
    importance = max(0.0, min(100.0, importance))

    summary = str(parsed.get("summary") or "").strip()
    if len(summary) > 180:
        summary = summary[:177] + "..."
    return name, importance, summary


def _even_sample(photos: list[PhotoItem], max_count: int) -> list[PhotoItem]:
    if len(photos) <= max_count:
        return list(photos)
    ordered = sorted(photos, key=lambda p: p.taken_at)
    indices = sorted({round(i * (len(ordered) - 1) / (max_count - 1)) for i in range(max_count)})
    return [ordered[i] for i in indices]


def analyze_clusters_with_ollama(
    clusters: list[ActivityCluster],
    settings: OllamaSettings,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    on_photo_scored: Optional[Callable[[ActivityCluster, PhotoItem], None]] = None,
    on_cluster_updated: Optional[Callable[[ActivityCluster], None]] = None,
) -> list[ActivityCluster]:
    """Score photos for family engagement, name clusters, and re-rank clusters using Ollama.

    Pipelines multi-core CPU work (local burst/sharpness prefiltering + JPEG/base64 encoding
    across all CPU cores) with remote Ollama inference using a bounded producer-consumer
    queue so the remote instance stays fed without waiting on local CPU image processing.
    """
    target_clusters = [c for c in clusters if not c.is_other_bucket and c.photos]
    other_clusters = [c for c in clusters if c.is_other_bucket or not c.photos]

    if not target_clusters:
        return clusters

    cpu_workers = max(1, os.cpu_count() or 4)
    # Bounded queue keeps up to 2 upcoming clusters pre-filtered & base64-encoded in memory
    ready_queue: queue.Queue[Optional[tuple[ActivityCluster, list[PhotoItem], dict[str, str]]]] = queue.Queue(
        maxsize=2
    )
    producer_error: list[BaseException] = []
    stop_producer = threading.Event()

    def cancelled() -> bool:
        return cancel_event is not None and cancel_event.is_set()

    # Estimate total steps upfront so the progress bar moves smoothly from cluster 1 onward
    def _planned_count(c: ActivityCluster) -> int:
        if settings.max_photos_per_cluster > 0:
            return min(len(c.photos), settings.max_photos_per_cluster)
        return len(c.photos)

    est_total_steps = sum(_planned_count(c) + 1 for c in target_clusters)
    step_lock = threading.Lock()
    est_total_box = [est_total_steps]

    def _safe_encode(photo: PhotoItem) -> tuple[str, Optional[str]]:
        try:
            return photo.id, _encode_image_b64(photo.path, max_px=settings.max_image_px)
        except Exception as exc:
            logger.warning("Failed to encode photo %s: %s", photo.path, exc)
            return photo.id, None

    def _cpu_producer() -> None:
        try:
            with ThreadPoolExecutor(max_workers=cpu_workers) as cpu_pool:
                for c in target_clusters:
                    if stop_producer.is_set() or cancelled():
                        break
                    candidates = prefilter_cluster_photos(
                        c.photos,
                        settings,
                        cancel_event=cancel_event,
                        executor=cpu_pool,
                    )
                    if stop_producer.is_set() or cancelled():
                        break

                    # Refine total step estimate as burst dedup removes duplicates
                    planned = _planned_count(c)
                    delta = len(candidates) - planned
                    if delta != 0:
                        with step_lock:
                            est_total_box[0] = max(1, est_total_box[0] + delta)

                    # Parallel base64 JPEG encoding across all CPU cores while GPU works on prior cluster
                    encoded_pairs = list(cpu_pool.map(_safe_encode, candidates))
                    b64_map = {pid: b64 for pid, b64 in encoded_pairs if b64 is not None}

                    # Push prepared cluster into the bounded queue (respecting cancellation)
                    while True:
                        if stop_producer.is_set() or cancelled():
                            return
                        try:
                            ready_queue.put((c, candidates, b64_map), timeout=0.2)
                            break
                        except queue.Full:
                            continue
        except BaseException as exc:
            producer_error.append(exc)
        finally:
            # Signal end-of-stream unless the consumer already stopped on a connection error.
            while not stop_producer.is_set():
                try:
                    ready_queue.put(None, timeout=0.2)
                    break
                except queue.Full:
                    if cancelled():
                        try:
                            ready_queue.get_nowait()
                        except queue.Empty:
                            pass

    producer_thread = threading.Thread(target=_cpu_producer, name="collage-cpu-pipeline", daemon=True)
    producer_thread.start()

    done_steps = 0
    first_error: Optional[Exception] = None
    connection_error: Optional[OllamaConnectionError] = None
    produced_results = False
    while True:
        item = ready_queue.get()
        if item is None:
            break

        cluster, sampled, b64_map = item
        if cancelled():
            break

        scored_cluster_photo = False
        for photo in sampled:
            if cancelled():
                break
            done_steps += 1
            with step_lock:
                cur_total = max(done_steps, est_total_box[0])
            if progress_cb is not None:
                progress_cb(done_steps, cur_total, f"Scoring {photo.path.name} ({cluster.auto_label})")
            try:
                score, reason, ai_cap = score_photo_for_family_engagement(
                    photo, settings, preencoded_b64=b64_map.get(photo.id)
                )
                photo.ai_score = score
                photo.ai_reason = reason
                if ai_cap:
                    photo.ai_caption = ai_cap
            except OllamaConnectionError as exc:
                connection_error = exc
                stop_producer.set()
                break
            except Exception as exc:
                first_error = first_error or exc
                logger.warning("Failed to score photo %s: %s", photo.path, exc)
            else:
                scored_cluster_photo = produced_results = True
                if on_photo_scored is not None:
                    on_photo_scored(cluster, photo)

        if connection_error is not None or cancelled():
            break

        # Publish a reordered list without mutating the list the UI may be reading.
        cluster.photos = sorted(
            cluster.photos,
            key=lambda p: (
                -(p.ai_score if p.ai_score is not None else -1.0),
                p.taken_at,
            )
        )

        # Pick top 4 highest-scoring photos to represent the cluster for naming & importance
        rep_photos = cluster.photos[:4]
        done_steps += 1
        with step_lock:
            cur_total = max(done_steps, est_total_box[0])
        if progress_cb is not None:
            progress_cb(done_steps, cur_total, f"Naming & ranking activity: {cluster.auto_label}")
        named_cluster = False
        try:
            ai_name, ai_imp, ai_summary = name_and_rank_cluster(
                cluster, rep_photos, settings, preencoded_map=b64_map
            )
            if not cluster.default_caption.strip() or cluster.default_caption in (cluster.auto_label, cluster.ai_name):
                cluster.default_caption = ai_name
            cluster.ai_name = ai_name
            cluster.ai_importance = ai_imp
            cluster.ai_summary = ai_summary
            named_cluster = produced_results = True
        except OllamaConnectionError as exc:
            connection_error = exc
            stop_producer.set()
            break
        except Exception as exc:
            first_error = first_error or exc
            logger.warning("Failed to name/rank cluster %s: %s", cluster.auto_label, exc)

        if not (scored_cluster_photo or named_cluster):
            continue
        scored_vals = [p.ai_score for p in cluster.photos if p.ai_score is not None]
        top_avg = (
            sum(sorted(scored_vals, reverse=True)[:4]) / min(4, len(scored_vals))
            if scored_vals
            else 50.0
        )
        imp = cluster.ai_importance if cluster.ai_importance is not None else 50.0
        size_bonus = min(15.0, len(cluster.photos) * 1.2)
        cluster.score = 0.55 * imp + 0.35 * top_avg + size_bonus
        if on_cluster_updated is not None:
            on_cluster_updated(cluster)

    producer_thread.join(timeout=5.0)
    if connection_error is not None and not cancelled():
        raise connection_error
    if producer_error:
        raise producer_error[0]
    if first_error is not None and not produced_results and not cancelled():
        raise RuntimeError(f"Ollama analysis returned no results: {first_error}") from first_error

    # Ensure every cluster's photos are sorted highest-ranked first (even on partial cancel)
    for cluster in target_clusters:
        cluster.photos = sorted(
            cluster.photos,
            key=lambda p: (
                -(p.ai_score if p.ai_score is not None else -1.0),
                p.taken_at,
            )
        )

    # Rank is the list order. Keep cluster IDs stable for the UI's activity/selection mappings.
    target_clusters.sort(key=lambda c: (-c.score, c.start_date))
    return target_clusters + other_clusters
