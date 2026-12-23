"""Spatiotemporal activity clustering, offline reverse geocoding, and uniform quota suggestions."""

from __future__ import annotations

import logging
import math
from collections import Counter, deque
from datetime import datetime
from typing import Optional

from app.models import ActivityCluster, ClusterSettings, PhotoItem

logger = logging.getLogger(__name__)

EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two decimal-degree GPS points in kilometers."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(a)))


def detect_available_years(photos: list[PhotoItem]) -> tuple[list[int], Optional[int]]:
    """Return (sorted_years_desc, most_common_year)."""
    if not photos:
        return [], None
    counts = Counter(p.taken_at.year for p in photos)
    years_desc = sorted(counts.keys(), reverse=True)
    most_common_year = counts.most_common(1)[0][0]
    return years_desc, most_common_year


def filter_photos_by_year(photos: list[PhotoItem], year: Optional[int]) -> list[PhotoItem]:
    """Filter photos to a specific year, or return all photos if year is None."""
    if year is None:
        return list(photos)
    return [p for p in photos if p.taken_at.year == year]


def _run_dbscan_from_neighbors(
    neighbors: list[list[int]],
    min_samples: int,
) -> list[int]:
    """Run DBSCAN given precomputed adjacency lists (including self). Returns cluster labels (-1 = noise)."""
    n = len(neighbors)
    labels = [-1] * n
    visited = [False] * n
    cluster_idx = 0

    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True
        nbrs = neighbors[i]
        if len(nbrs) < min_samples:
            labels[i] = -1
            continue

        labels[i] = cluster_idx
        queue = deque(nbrs)
        while queue:
            j = queue.popleft()
            if not visited[j]:
                visited[j] = True
                j_nbrs = neighbors[j]
                if len(j_nbrs) >= min_samples:
                    for k in j_nbrs:
                        if labels[k] == -1:
                            queue.append(k)
            if labels[j] == -1:
                labels[j] = cluster_idx
        cluster_idx += 1

    return labels


def _cluster_gps_photos(
    gps_photos: list[PhotoItem],
    eps_hours: float,
    eps_km: float,
    min_samples: int,
) -> tuple[list[list[PhotoItem]], list[PhotoItem]]:
    """Cluster GPS-tagged photos using ST-DBSCAN (sliding time window + Haversine distance)."""
    if not gps_photos:
        return [], []

    ordered = sorted(gps_photos, key=lambda p: p.taken_at)
    timestamps = [p.taken_at.timestamp() for p in ordered]
    eps_sec = eps_hours * 3600.0
    n = len(ordered)

    neighbors: list[list[int]] = [[i] for i in range(n)]
    for i in range(n):
        t_i = timestamps[i]
        lat_i = ordered[i].lat
        lon_i = ordered[i].lon
        assert lat_i is not None and lon_i is not None
        j = i + 1
        while j < n and (timestamps[j] - t_i) <= eps_sec:
            lat_j = ordered[j].lat
            lon_j = ordered[j].lon
            assert lat_j is not None and lon_j is not None
            if haversine_km(lat_i, lon_i, lat_j, lon_j) <= eps_km:
                neighbors[i].append(j)
                neighbors[j].append(i)
            j += 1

    labels = _run_dbscan_from_neighbors(neighbors, max(1, min_samples))
    grouped: dict[int, list[PhotoItem]] = {}
    noise: list[PhotoItem] = []
    for photo, lbl in zip(ordered, labels):
        if lbl == -1:
            noise.append(photo)
        else:
            grouped.setdefault(lbl, []).append(photo)

    return list(grouped.values()), noise


def _cluster_time_only_photos(
    photos: list[PhotoItem],
    eps_hours: float,
    min_samples: int,
) -> tuple[list[list[PhotoItem]], list[PhotoItem]]:
    """Cluster photos without GPS strictly by capture time gap."""
    if not photos:
        return [], []

    ordered = sorted(photos, key=lambda p: p.taken_at)
    timestamps = [p.taken_at.timestamp() for p in ordered]
    eps_sec = eps_hours * 3600.0
    n = len(ordered)

    neighbors: list[list[int]] = [[i] for i in range(n)]
    for i in range(n):
        t_i = timestamps[i]
        j = i + 1
        while j < n and (timestamps[j] - t_i) <= eps_sec:
            neighbors[i].append(j)
            neighbors[j].append(i)
            j += 1

    labels = _run_dbscan_from_neighbors(neighbors, max(1, min_samples))
    grouped: dict[int, list[PhotoItem]] = {}
    noise: list[PhotoItem] = []
    for photo, lbl in zip(ordered, labels):
        if lbl == -1:
            noise.append(photo)
        else:
            grouped.setdefault(lbl, []).append(photo)

    return list(grouped.values()), noise


def _reverse_geocode_batch(coords: list[tuple[float, float]]) -> list[str]:
    """Offline reverse geocoding returning human-readable 'City, State/Country' labels."""
    if not coords:
        return []
    try:
        import reverse_geocode

        results = reverse_geocode.search(coords)
        names: list[str] = []
        for item in results:
            city = item.get("city", "").strip()
            state = item.get("state", "").strip()
            country = item.get("country", "").strip()
            cc = item.get("country_code", "").strip().upper()
            if city and state and cc in ("US", "CA", "AU"):
                names.append(f"{city}, {state}")
            elif city and country:
                names.append(f"{city}, {country}")
            elif city:
                names.append(city)
            elif country:
                names.append(country)
            else:
                names.append("Unknown Location")
        return names
    except Exception as exc:
        logger.warning("Offline reverse geocoding failed: %s", exc)
        return [f"{lat:.2f}, {lon:.2f}" for lat, lon in coords]


def _median(values: list[float]) -> float:
    s = sorted(values)
    mid = len(s) // 2
    if len(s) % 2 == 1:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def _short_date_span(start: datetime, end: datetime) -> str:
    if start.date() == end.date():
        return start.strftime("%b %d").replace(" 0", " ")
    if start.year == end.year and start.month == end.month:
        return f"{start.strftime('%b %d').replace(' 0', ' ')}-{end.day}"
    s1 = start.strftime("%b %d").replace(" 0", " ")
    s2 = end.strftime("%b %d").replace(" 0", " ")
    return f"{s1} - {s2}"


def _score_cluster(photos: list[PhotoItem]) -> float:
    """Rank activities by photo count and multi-day span."""
    if not photos:
        return 0.0
    distinct_days = len({p.taken_at.date() for p in photos})
    return float(len(photos)) * (1.0 + 0.35 * (distinct_days - 1))


def cluster_activities(
    photos: list[PhotoItem],
    settings: Optional[ClusterSettings] = None,
) -> list[ActivityCluster]:
    """Identify top activities by clustering photos on geolocation and date taken."""
    if settings is None:
        settings = ClusterSettings()

    if not photos:
        return []

    gps_photos = [p for p in photos if p.has_gps]
    no_gps_photos = [p for p in photos if not p.has_gps]

    gps_groups, gps_noise = _cluster_gps_photos(
        gps_photos,
        eps_hours=settings.eps_hours,
        eps_km=settings.eps_km,
        min_samples=settings.min_samples,
    )

    # Attach no-GPS photos to a uniquely matching active GPS cluster if close in time
    attach_sec = settings.no_gps_attach_hours * 3600.0
    gps_spans = [
        (
            min(p.taken_at.timestamp() for p in grp),
            max(p.taken_at.timestamp() for p in grp),
        )
        for grp in gps_groups
    ]
    unattached_no_gps: list[PhotoItem] = []
    for photo in no_gps_photos:
        t = photo.taken_at.timestamp()
        matches = [
            idx
            for idx, (t_min, t_max) in enumerate(gps_spans)
            if (t_min - attach_sec) <= t <= (t_max + attach_sec)
        ]
        if len(matches) == 1:
            gps_groups[matches[0]].append(photo)
        else:
            unattached_no_gps.append(photo)

    time_groups, time_noise = _cluster_time_only_photos(
        unattached_no_gps,
        eps_hours=settings.eps_hours,
        min_samples=settings.min_samples,
    )

    all_groups = gps_groups + time_groups
    noise_all = gps_noise + time_noise

    # Compute centroids and batch reverse-geocode for groups that have GPS coordinates
    centroids: list[Optional[tuple[float, float]]] = []
    coords_to_lookup: list[tuple[float, float]] = []
    coord_group_indices: list[int] = []

    for idx, grp in enumerate(all_groups):
        lats = [p.lat for p in grp if p.lat is not None]
        lons = [p.lon for p in grp if p.lon is not None]
        if lats and lons:
            c = (_median(lats), _median(lons))
            centroids.append(c)
            coords_to_lookup.append(c)
            coord_group_indices.append(idx)
        else:
            centroids.append(None)

    geocoded_names = _reverse_geocode_batch(coords_to_lookup)
    group_loc_names: dict[int, str] = {
        grp_idx: name for grp_idx, name in zip(coord_group_indices, geocoded_names)
    }

    clusters: list[ActivityCluster] = []
    for idx, grp in enumerate(all_groups):
        grp.sort(key=lambda p: p.taken_at)
        start_dt = grp[0].taken_at
        end_dt = grp[-1].taken_at
        loc_name = group_loc_names.get(idx, "")
        span_str = _short_date_span(start_dt, end_dt)
        if loc_name:
            auto_label = f"{loc_name} ({span_str})"
        else:
            auto_label = f"Activity ({span_str})"

        centroid = centroids[idx]
        clusters.append(
            ActivityCluster(
                cluster_id=idx + 1,
                auto_label=auto_label,
                default_caption=auto_label,
                location_name=loc_name or "No GPS Location",
                start_date=start_dt,
                end_date=end_dt,
                centroid_lat=centroid[0] if centroid else None,
                centroid_lon=centroid[1] if centroid else None,
                photos=grp,
                score=_score_cluster(grp),
            )
        )

    # Sort clusters by activity score descending (top activities first), tie-break chronologically
    clusters.sort(key=lambda c: (-c.score, c.start_date))

    # Re-assign clean sequential IDs and mark top N as included by default
    for rank, cluster in enumerate(clusters, start=1):
        cluster.cluster_id = rank
        cluster.included = rank <= settings.max_top_activities
        for p in cluster.photos:
            p.cluster_id = cluster.cluster_id

    # Optional bucket for singletons / unclustered moments
    if settings.include_other_bucket and noise_all:
        noise_all.sort(key=lambda p: p.taken_at)
        other_id = len(clusters) + 1
        for p in noise_all:
            p.cluster_id = other_id
        clusters.append(
            ActivityCluster(
                cluster_id=other_id,
                auto_label="Other Moments",
                default_caption="Other Moments",
                location_name="Various",
                start_date=noise_all[0].taken_at,
                end_date=noise_all[-1].taken_at,
                photos=noise_all,
                included=(len(clusters) == 0),
                is_other_bucket=True,
                score=0.0,
            )
        )

    return clusters


def compute_uniform_quotas(
    clusters: list[ActivityCluster],
    target_total: int,
) -> dict[int, int]:
    """Compute uniform-representation photo counts per included activity cluster.

    Uses water-filling redistribution so small clusters are capped at their available
    photo count and remaining slots are spread evenly across remaining clusters.
    Updates ``cluster.suggested_count`` in place and returns ``{cluster_id: quota}``.
    """
    for c in clusters:
        c.suggested_count = 0

    active = [c for c in clusters if c.included and len(c.photos) > 0]
    if not active or target_total <= 0:
        return {c.cluster_id: 0 for c in clusters}

    total_available = sum(len(c.photos) for c in active)
    remaining = min(target_total, total_available)
    alloc: dict[int, int] = {c.cluster_id: 0 for c in active}

    while remaining > 0:
        eligible = [c for c in active if alloc[c.cluster_id] < len(c.photos)]
        if not eligible:
            break
        share = remaining // len(eligible)
        if share > 0:
            for c in eligible:
                cap_left = len(c.photos) - alloc[c.cluster_id]
                add = min(share, cap_left)
                alloc[c.cluster_id] += add
                remaining -= add
        else:
            # Distribute leftover 1-by-1 to highest-ranked clusters with lowest current allocation
            eligible.sort(key=lambda c: (alloc[c.cluster_id], -c.score, -len(c.photos)))
            for c in eligible[:remaining]:
                alloc[c.cluster_id] += 1
                remaining -= 1

    for c in active:
        c.suggested_count = alloc[c.cluster_id]

    return {c.cluster_id: c.suggested_count for c in clusters}


def auto_select_suggested_photos(clusters: list[ActivityCluster]) -> int:
    """Pre-select top photos from each included cluster up to its suggested quota.

    When AI engagement scores are present, prefers the highest-scoring photos;
    otherwise selects evenly time-spaced photos across the activity timeline.
    """
    total_selected = 0
    for cluster in clusters:
        for p in cluster.photos:
            p.selected = False
        if not cluster.included or cluster.suggested_count <= 0 or not cluster.photos:
            continue

        n = len(cluster.photos)
        k = min(cluster.suggested_count, n)
        has_ai_scores = any(p.ai_score is not None for p in cluster.photos)

        if has_ai_scores:
            ranked = sorted(
                cluster.photos,
                key=lambda p: (
                    -(p.ai_score if p.ai_score is not None else -1.0),
                    p.taken_at,
                ),
            )
            chosen = ranked[:k]
        else:
            ordered = sorted(cluster.photos, key=lambda p: p.taken_at)
            if k == 1:
                indices = [n // 2]
            else:
                indices = sorted({round(i * (n - 1) / (k - 1)) for i in range(k)})
                idx_ptr = 0
                while len(indices) < k and idx_ptr < n:
                    if idx_ptr not in indices:
                        indices.append(idx_ptr)
                    idx_ptr += 1
                indices.sort()
            chosen = [ordered[idx] for idx in indices[:k]]

        for photo in chosen:
            photo.selected = True
            total_selected += 1

    return total_selected
