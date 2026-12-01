"""Statistics, diagnostics, and plotting for tracked domain chronologies.

Plotting functions generally accept ``DomainChron`` objects and statistics from
``compute_domain_statistics``. Scientific conventions that are not yet explicit
in the implementation are marked with ``TODO(doc)`` near the relevant helper.
"""

from .tracker_utils import *
from .tracker_utils import _periodic_delta
from .tracker_mag import detect_chirality_swaps, find_bls
import matplotlib.pyplot as plt
from matplotlib.patheffects import withStroke
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import cv2 as cv
from matplotlib.transforms import blended_transform_factory
from matplotlib.gridspec import GridSpec
from .plot_style import DOMAIN_TYPE_COLORS, PRB_COLORS, style_prb_axes

# ============================================================================
# ANALYSIS UTILITIES
# ============================================================================
# Contribution key → display label mapping (shared by all energy plot functions)
CONTRIBUTION_LABEL_MAP = {
    'E_total': 'Total', 'E_total_dw': 'Total',
    'E_Zeeman': 'Zeeman', 'E_Zeeman_dw': 'Zeeman',
    'E_anis': 'Anisotropy', 'E_anis_dw': 'Anisotropy',
    'E_demag': 'Demagnetizing', 'E_demag_dw': 'Demagnetizing',
    'E_exch': 'Exchange', 'E_exch_dw': 'Exchange',
}

# Domain transition type → plot color (shared by energy representative plot functions)
TYPE_COLOR_MAP = {
    **DOMAIN_TYPE_COLORS,
}

COLOR_II = DOMAIN_TYPE_COLORS['II']
COLOR_II_III_II = DOMAIN_TYPE_COLORS['II→III→II']
COLOR_I_CW = DOMAIN_TYPE_COLORS['II→III→I (CW)']
COLOR_I_CCW = DOMAIN_TYPE_COLORS['II→III→I (CCW)']

def _build_time_axis(min_time, max_time, target_ticks=5):
    """Snap axis bounds/ticks to values ending in 0 or 5."""
    axis_min = 5.0 * np.floor(min_time / 5.0)
    axis_max = 5.0 * np.ceil(max_time / 5.0)
    if np.isclose(axis_min, axis_max):
        axis_max = axis_min + 5.0

    span = axis_max - axis_min
    rough_step = span / max(target_ticks - 1, 1)
    step = max(5.0, 5.0 * np.round(rough_step / 5.0))

    ticks = np.arange(axis_min, axis_max + 0.5 * step, step)
    while len(ticks) > 7:
        step += 5.0
        ticks = np.arange(axis_min, axis_max + 0.5 * step, step)

    return axis_min, axis_max, ticks

def avg_std(arr_list, scale=1):
    """Return the elementwise mean and standard deviation of scaled arrays."""

    if len(arr_list) == 0:
        return None, None
    arr_list = [x*scale for x in arr_list]
    stacked = np.vstack(arr_list)
    return np.mean(stacked, axis=0), np.std(stacked, axis=0)

# ============================================================================
# STATISTICS & DATA GENERATION
# ============================================================================

def _normal_frame_indices(domain):
    """Return chronology indices whose domain type is not partial-depth."""

    if hasattr(domain, 'normal_frame_indices') and domain.normal_frame_indices:
        return list(domain.normal_frame_indices)
    return [i for i, t in enumerate(getattr(domain, 'type', [])) if t != 0]

def _final_normal_index(domain):
    """Return the last non-partial-depth chronology index, if one exists."""

    if hasattr(domain, 'final_normal_index') and domain.final_normal_index is not None:
        return domain.final_normal_index
    indices = _normal_frame_indices(domain)
    return indices[-1] if indices else None


def harvest_bloch_line_orientations(domains_chron, recategorize=False):
    """Add per-type Bloch-line polar orientations to chronology objects.

    This is useful for older HDF5/pickle chronology objects that have ``bls``
    and ``properties['center']`` but were saved before the per-type BL
    orientation fields existed. The function mutates ``domains_chron`` in
    place and also returns it for notebook convenience.
    """

    for domain in domains_chron.values():
        assign_bloch_line_orientations(domain)
        if recategorize and hasattr(domain, "categorize"):
            domain.categorize()
    return domains_chron


def _unpack_domain_mask_frame(domain, frame_index, dw=False):
    """Unpack one core or domain-wall mask from a chronology-like object."""

    masks = domain.dw if dw else domain.core
    mask = np.asarray(masks[frame_index])
    shape = tuple(int(v) for v in domain.shape)
    if mask.shape == shape:
        return mask.astype(bool)
    return unpack_mask(mask, shape)


def _contour_from_mask_layer(mask_layer, target_length, max_length_mismatch=0):
    """Select a mask contour whose length is compatible with a target series.

    TODO(doc): Explain why the longest compatible contour is physically valid
    when a mask layer contains multiple disconnected contours.
    """

    binary = (255 * np.asarray(mask_layer, dtype=bool).T).astype(np.uint8)
    contours, _ = cv.findContours(binary, cv.RETR_TREE, cv.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = min(contours, key=lambda c: abs(len(c) - int(target_length)))
    if max_length_mismatch is not None and abs(len(contour) - int(target_length)) > int(max_length_mismatch):
        return None
    return contour


def _representative_bls_by_type(bls):
    """Choose one representative Bloch line for each supported BL type.

    TODO(doc): Confirm that largest z-extent is the intended selection rule.
    """

    representatives = {}
    entries = bls.values() if isinstance(bls, dict) else []
    for bl in entries:
        bl_type = bl.get("type")
        if bl_type not in ("in", "out"):
            continue
        z_extent = bl.get("z_extent", (0, 0))
        z_span = float(z_extent[1]) - float(z_extent[0]) if len(z_extent) >= 2 else 0.0
        if bl_type not in representatives or z_span >= representatives[bl_type][0]:
            representatives[bl_type] = (z_span, bl)
    return {key: value for key, (_, value) in representatives.items()}


def _bl_angle_delta_degrees(in_position, out_position, center, shape):
    """Return the signed angular separation of two BLs about a domain center."""

    in_position = np.asarray(in_position, dtype=float)
    out_position = np.asarray(out_position, dtype=float)
    center = np.asarray(center, dtype=float)
    in_angle = np.arctan2(
        _periodic_delta(in_position[1] - center[1], shape[1]),
        _periodic_delta(in_position[0] - center[0], shape[0]),
    )
    out_angle = np.arctan2(
        _periodic_delta(out_position[1] - center[1], shape[1]),
        _periodic_delta(out_position[0] - center[0], shape[0]),
    )
    return abs(np.rad2deg(np.arctan2(np.sin(out_angle - in_angle), np.cos(out_angle - in_angle))))


def _bl_xy_distance(pos_a, pos_b, shape):
    """Return periodic in-plane distance between two Bloch-line positions."""

    pos_a = np.asarray(pos_a, dtype=float)
    pos_b = np.asarray(pos_b, dtype=float)
    dx = _periodic_delta(pos_a[0] - pos_b[0], shape[0])
    dy = _periodic_delta(pos_a[1] - pos_b[1], shape[1])
    return float(np.hypot(dx, dy))


def _candidate_neighbor_score(candidate, neighbor_bls, shape, z_weight):
    """Score a candidate BL pairing against neighboring chronology frames.

    TODO(doc): Document the scale and physical interpretation of ``z_weight``.
    """

    scores = []
    for bl in neighbor_bls:
        z_extent = bl.get("z_extent", (candidate["z"], candidate["z"]))
        z_center = float(np.mean(z_extent))
        scores.append(
            _bl_xy_distance(candidate["position"], bl.get("position", candidate["position"]), shape)
            + float(z_weight) * abs(float(candidate["z"]) - z_center)
        )
    return min(scores) if scores else 0.0


def _frame_local_swap_candidates(domain, frame_index, angle_threshold=np.pi / 3, max_length_mismatch=0):
    """Build possible BL repairs from chirality swaps in one frame.

    TODO(doc): State the angular sign convention and contour-coordinate order.
    """

    shape = tuple(int(v) for v in domain.shape)
    core = _unpack_domain_mask_frame(domain, frame_index, dw=False)
    gamma_layers = domain.gamma[frame_index]
    candidates = []

    for layer, gammas in enumerate(gamma_layers):
        gammas = np.asarray(gammas, dtype=float)
        if gammas.size < 2 or not np.all(np.isfinite(gammas)):
            continue
        contour = _contour_from_mask_layer(
            core[:, :, layer],
            len(gammas),
            max_length_mismatch=max_length_mismatch,
        )
        if contour is None:
            continue
        for swap_index, width, chirality_type in detect_chirality_swaps(
            gammas,
            angle_threshold=angle_threshold,
        ):
            if int(swap_index) >= len(contour):
                continue
            raw_xy = contour[int(swap_index), 0, :]
            # The stored contour convention is (x, y), while contours recovered
            # from the transposed mask return the coordinate order flipped.
            xy = np.array([raw_xy[1] % shape[0], raw_xy[0] % shape[1]], dtype=float)
            candidates.append({
                "bp": ((int(xy[0]), int(xy[1]), int(layer)), int(width), str(chirality_type)),
                "position": xy,
                "z": int(layer),
                "type": str(chirality_type),
                "swap_index": int(swap_index),
                "width": int(width),
            })
    return candidates


def _internal_nan_gap_indices(values):
    """Return indices in NaN runs bracketed by finite values."""

    values = np.asarray(values, dtype=float)
    finite_indices = np.flatnonzero(np.isfinite(values))
    if finite_indices.size < 2:
        return []
    gap_indices = []
    for left, right in zip(finite_indices[:-1], finite_indices[1:]):
        if right > left + 1:
            gap_indices.extend(range(int(left) + 1, int(right)))
    return gap_indices


def _bloch_line_orientation_gap_indices(domain, orientation_types=("in", "out"), type_filter=None):
    """Return chronology indices with internal gaps in BL orientation series."""

    assign_bloch_line_orientations(domain)
    if type_filter is not None:
        type_filter = {int(type_filter)} if np.isscalar(type_filter) else {int(value) for value in type_filter}
    frames = getattr(domain, "frames", [])
    n_frames = len(frames)
    if n_frames == 0:
        return []

    series_by_type = _bloch_orientation_series_by_type(domain, orientation_types=orientation_types)
    gap_indices = set()
    for values in series_by_type.values():
        values = np.asarray(values, dtype=float)
        if values.size == 0:
            continue
        for index in _internal_nan_gap_indices(values[:n_frames]):
            if type_filter is None:
                gap_indices.add(int(index))
            elif index < len(getattr(domain, "type", [])) and domain.type[index] in type_filter:
                gap_indices.add(int(index))
    return sorted(gap_indices)


# TODO(refactor): Separate candidate generation, neighbor scoring, and mutation
# so each stage can be tested independently.
def repair_bloch_lines_from_local_swaps(
    domains_chron,
    domain_id=None,
    *,
    frame_index=None,
    absolute_frame=None,
    orientation_types=("in", "out"),
    type_filter=None,
    raise_on_error=False,
    only_if_missing=True,
    angle_threshold=np.pi / 3,
    max_length_mismatch=0,
    distance_threshold=-1,
    z_weight=4.0,
    delta_weight=1.0,
    min_pair_separation=8.0,
    separation_penalty=8.0,
    verbose=True,
):
    """Repair missing BL frames using local gamma swaps and neighbors.

    When ``domain_id`` and an explicit frame are provided, this repairs that
    single chronology frame. When ``domain_id`` is omitted for a chronology
    dictionary, all domains are scanned for internal NaN gaps in the requested
    BL orientation series and each gap frame is repaired in place.

    This is intended for narrow, provenance-visible repairs of isolated holes
    in older chronologies. It bypasses the net-winding ``dg`` gate used during
    original BP detection, reconstructs layer contours from the stored core
    mask, then chooses one inward and one outward BP candidate whose angular
    separation best matches the adjacent valid BL frames.
    """

    if domain_id is None and isinstance(domains_chron, dict):
        if frame_index is not None or absolute_frame is not None:
            raise ValueError("domain_id is required when repairing a specific frame from a chronology dictionary")
        reports = []
        failures = []
        scanned_domains = 0
        gap_frames = 0
        for candidate_domain_id, domain in domains_chron.items():
            try:
                gaps = _bloch_line_orientation_gap_indices(
                    domain,
                    orientation_types=orientation_types,
                    type_filter=type_filter,
                )
            except Exception as exc:
                failure = {
                    "domain_id": candidate_domain_id,
                    "frame_index": None,
                    "absolute_frame": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }
                failures.append(failure)
                if raise_on_error:
                    raise
                continue
            if not gaps:
                continue
            scanned_domains += 1
            gap_frames += len(gaps)
            for gap_index in gaps:
                try:
                    reports.append(
                        repair_bloch_lines_from_local_swaps(
                            domains_chron,
                            candidate_domain_id,
                            frame_index=gap_index,
                            orientation_types=orientation_types,
                            type_filter=type_filter,
                            raise_on_error=raise_on_error,
                            only_if_missing=only_if_missing,
                            angle_threshold=angle_threshold,
                            max_length_mismatch=max_length_mismatch,
                            distance_threshold=distance_threshold,
                            z_weight=z_weight,
                            delta_weight=delta_weight,
                            min_pair_separation=min_pair_separation,
                            separation_penalty=separation_penalty,
                            verbose=verbose,
                        )
                    )
                except Exception as exc:
                    frames = getattr(domain, "frames", [])
                    failure = {
                        "domain_id": candidate_domain_id,
                        "frame_index": int(gap_index),
                        "absolute_frame": int(frames[gap_index]) if gap_index < len(frames) else None,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                    failures.append(failure)
                    if raise_on_error:
                        raise

        for domain in domains_chron.values():
            assign_bloch_line_orientations(domain)
        repaired_count = sum(1 for report in reports if report.get("repaired"))
        if verbose:
            print(
                "[repair_bloch_lines] batch complete: "
                f"{repaired_count}/{gap_frames} orientation-gap frames repaired "
                f"across {scanned_domains} domains; {len(failures)} failures"
            )
        return {
            "batch": True,
            "n_domains_with_gaps": scanned_domains,
            "n_gap_frames": gap_frames,
            "n_repaired": repaired_count,
            "reports": reports,
            "failures": failures,
        }

    if domain_id is None:
        domain = domains_chron
        domain_id = getattr(domain, "global_id", getattr(domain, "id", "domain"))
    else:
        domain = domains_chron[domain_id] if isinstance(domains_chron, dict) else domains_chron
    frames = list(getattr(domain, "frames", []))
    if absolute_frame is not None:
        matches = [i for i, frame in enumerate(frames) if int(frame) == int(absolute_frame)]
        if not matches:
            raise ValueError(f"absolute_frame={absolute_frame} is not present in domain {domain_id}")
        frame_index = matches[0]
    if frame_index is None:
        raise ValueError("Pass either frame_index or absolute_frame")
    frame_index = int(frame_index)

    existing = domain.bls[frame_index] if frame_index < len(getattr(domain, "bls", [])) else {}
    existing_reps = _representative_bls_by_type(existing)
    if only_if_missing and "in" in existing_reps and "out" in existing_reps:
        if verbose:
            print(f"[repair_bloch_lines] domain {domain_id} frame index {frame_index}: complete existing BLs kept")
        return {"repaired": False, "reason": "complete_existing_bls", "frame_index": frame_index}

    def complete_neighbors(indices):
        """Return the first neighboring frame containing both BL types."""

        for idx in indices:
            reps = _representative_bls_by_type(domain.bls[idx])
            if "in" in reps and "out" in reps:
                return idx, reps
        return None, {}

    prev_index, prev_reps = complete_neighbors(range(frame_index - 1, -1, -1))
    next_index, next_reps = complete_neighbors(range(frame_index + 1, len(domain.bls)))
    neighbor_bls = []
    expected_deltas = []
    for idx, reps in ((prev_index, prev_reps), (next_index, next_reps)):
        if idx is None:
            continue
        neighbor_bls.extend(reps.values())
        center = np.asarray(domain.properties["center"][idx], dtype=float)
        expected_deltas.append(
            _bl_angle_delta_degrees(
                reps["in"]["position"],
                reps["out"]["position"],
                center,
                domain.shape,
            )
        )
    expected_delta = float(np.mean(expected_deltas)) if expected_deltas else None

    candidates = _frame_local_swap_candidates(
        domain,
        frame_index,
        angle_threshold=angle_threshold,
        max_length_mismatch=max_length_mismatch,
    )
    in_candidates = [candidate for candidate in candidates if candidate["type"] == "in"]
    out_candidates = [candidate for candidate in candidates if candidate["type"] == "out"]
    if not in_candidates or not out_candidates:
        raise ValueError(
            f"Could not repair domain {domain_id} frame index {frame_index}: "
            f"found {len(in_candidates)} inward and {len(out_candidates)} outward local swaps"
        )

    center = np.asarray(domain.properties["center"][frame_index], dtype=float)
    best = None
    for in_candidate in in_candidates:
        in_neighbor_score = _candidate_neighbor_score(in_candidate, neighbor_bls, domain.shape, z_weight)
        for out_candidate in out_candidates:
            out_neighbor_score = _candidate_neighbor_score(out_candidate, neighbor_bls, domain.shape, z_weight)
            pair_delta = _bl_angle_delta_degrees(
                in_candidate["position"],
                out_candidate["position"],
                center,
                domain.shape,
            )
            pair_separation = _bl_xy_distance(in_candidate["position"], out_candidate["position"], domain.shape)
            score = in_neighbor_score + out_neighbor_score
            if expected_delta is not None:
                score += float(delta_weight) * abs(pair_delta - expected_delta)
            if pair_separation < float(min_pair_separation):
                score += float(separation_penalty) * (float(min_pair_separation) - pair_separation)
            if best is None or score < best["score"]:
                best = {
                    "score": float(score),
                    "in": in_candidate,
                    "out": out_candidate,
                    "pair_delta_degrees": float(pair_delta),
                    "pair_separation_pixels": float(pair_separation),
                }

    repaired_bps = [best["in"]["bp"], best["out"]["bp"]]
    repaired_bls = find_bls(repaired_bps, distance_threshold=distance_threshold)
    domain.bps[frame_index] = repaired_bps
    domain.bls[frame_index] = repaired_bls
    assign_bloch_line_orientations(domain)

    report = {
        "repaired": True,
        "domain_id": domain_id,
        "frame_index": frame_index,
        "absolute_frame": int(frames[frame_index]) if frames else None,
        "n_candidates": len(candidates),
        "n_in_candidates": len(in_candidates),
        "n_out_candidates": len(out_candidates),
        "expected_delta_degrees": expected_delta,
        "selected_delta_degrees": best["pair_delta_degrees"],
        "selected_separation_pixels": best["pair_separation_pixels"],
        "bps": repaired_bps,
        "bls": repaired_bls,
    }
    if verbose:
        print(
            "[repair_bloch_lines] "
            f"domain {domain_id}, frame index {frame_index}, absolute frame {report['absolute_frame']}: "
            f"{len(candidates)} local swaps -> {len(repaired_bls)} BLs; "
            f"delta={best['pair_delta_degrees']:.1f} deg"
        )
    return report


def _bloch_orientation_series_by_type(domain, orientation_types=("in", "out")):
    """Return available Bloch-line orientation series keyed by BL type."""

    by_type = getattr(domain, "bl_orientations_by_type", None)
    if isinstance(by_type, dict) and any(len(by_type.get(key, [])) for key in ("in", "out")):
        return {
            key: list(by_type.get(key, []))
            for key in orientation_types
            if key in ("in", "out")
        }

    series = {}
    attr_map = {"in": "bl_orientation_in", "out": "bl_orientation_out"}
    for key in orientation_types:
        attr = attr_map.get(key)
        values = getattr(domain, attr, None) if attr is not None else None
        if values is not None and len(values):
            series[key] = list(values)
    if series:
        return series

    if getattr(domain, "bls", None) and getattr(domain, "properties", {}).get("center", None) is not None:
        assign_bloch_line_orientations(domain)
        by_type = getattr(domain, "bl_orientations_by_type", None)
        if isinstance(by_type, dict) and any(len(by_type.get(key, [])) for key in ("in", "out")):
            return {
                key: list(by_type.get(key, []))
                for key in orientation_types
                if key in ("in", "out")
            }

    legacy = getattr(domain, "bl_orientations", [])
    return {"legacy": list(legacy)} if len(legacy) else {}


def _unwrap_contiguous_finite_segments(angles):
    """Unwrap finite angle runs without stitching across missing BL frames."""

    angles = np.asarray(angles, dtype=float)
    unwrapped = np.full_like(angles, np.nan)
    finite_indices = np.flatnonzero(np.isfinite(angles))
    if finite_indices.size == 0:
        return unwrapped

    split_points = np.flatnonzero(np.diff(finite_indices) > 1) + 1
    for segment_indices in np.split(finite_indices, split_points):
        if segment_indices.size == 0:
            continue
        segment = np.unwrap(angles[segment_indices])
        # Keep each visible branch near the canonical [-pi, pi] range. This
        # preserves local continuity without turning a reappearing BL into a
        # fake 200-300 degree excursion.
        offset = 2 * np.pi * np.round(np.nanmedian(segment) / (2 * np.pi))
        unwrapped[segment_indices] = segment - offset
    return unwrapped


def _normal_types(domain):
    """Return the domain types at non-partial-depth chronology indices."""

    return [domain.type[i] for i in _normal_frame_indices(domain)]

# TODO(refactor): Split frame accumulation, transition classification, and
# result assembly into focused helpers.
def compute_domain_statistics(domains_chron, n_frames=None):
    """
    Compute domain type counts, volumes, and transition statistics.
    
    Parameters
    ----------
    domains_chron : dict
        Domain chronology dictionary
    n_frames : int or None
        Number of frames. If None, calculated from max frame in domains_chron
    
    Returns: Dict with arrays for counts, volumes, and transition events
    """
    # Calculate n_frames from data if not provided
    if n_frames is None:
        max_frame = max((domain.frames[-1] for domain in domains_chron.values()), default=0)
        n_frames = int(max_frame) + 1
    
    # Initialize count arrays
    n_typeI_stripe = np.zeros(n_frames)
    n_typeII_stripe = np.zeros(n_frames)
    n_typeIII_stripe = np.zeros(n_frames)
    n_typeI = np.zeros(n_frames)
    n_typeII = np.zeros(n_frames)
    n_typeIII = np.zeros(n_frames)
    n_partial_depth = np.zeros(n_frames)
    
    # Volume arrays
    v_typeI_stripe = np.zeros(n_frames)
    v_typeII_stripe = np.zeros(n_frames)
    v_typeIII_stripe = np.zeros(n_frames)
    v_typeI = np.zeros(n_frames)
    v_typeII = np.zeros(n_frames)
    v_typeIII = np.zeros(n_frames)
    v_partial_depth = np.zeros(n_frames)
    
    total_vol = domains_chron[0].shape[0] * domains_chron[0].shape[1] * domains_chron[0].shape[2] * np.prod(domains_chron[0].voxel)
    bg_vol = total_vol * np.ones(n_frames)
    
    # Transition arrays
    tr_stripe_I = np.zeros(n_frames)
    tr_stripe_II = np.zeros(n_frames)
    tr_stripe_III = np.zeros(n_frames)
    tr_I_II = np.zeros(n_frames)
    tr_I_III = np.zeros(n_frames)
    tr_II_I = np.zeros(n_frames)
    tr_II_III = np.zeros(n_frames)
    tr_III_II = np.zeros(n_frames)
    tr_III_I = np.zeros(n_frames)
    tr_III_II_rot = np.zeros(n_frames)
    tr_III_I_rot = np.zeros(n_frames)
    tr_III_II_norot = np.zeros(n_frames)
    tr_III_I_norot = np.zeros(n_frames)
    rotations = np.zeros(n_frames)
    
    # Compute statistics
    for domain_idx, domain in domains_chron.items():
        no_rot = True
        if hasattr(domain, 'bl_orientations') or hasattr(domain, 'bl_orientations_by_type'):
            _, crossing_index = bloch_orientation_rotation_crossing(domain)
            if crossing_index is not None:
                if 3 not in domain.type:
                    if crossing_index < len(domain.frames):
                        rot_frame = domain.frames[crossing_index]
                        if rot_frame < n_frames:
                            rotations[rot_frame] += 1
                else:
                    no_rot = False
        
        for i, frame in enumerate(domain.frames):
            if frame >= n_frames:
                continue
            volume = domain.properties.get('volume', [0]*len(domain.frames))[i] if 'volume' in domain.properties else 0
            bg_vol[frame] -= volume
            
            # Count by type and stripe status
            if domain.is_stripe[i]:
                if domain.type[i] == 1:
                    n_typeI_stripe[frame] += 1
                    v_typeI_stripe[frame] += volume
                elif domain.type[i] == 2:
                    n_typeII_stripe[frame] += 1
                    v_typeII_stripe[frame] += volume
                elif domain.type[i] == 3:
                    n_typeIII_stripe[frame] += 1
                    v_typeIII_stripe[frame] += volume
            else:
                if domain.type[i] == 1:
                    n_typeI[frame] += 1
                    v_typeI[frame] += volume
                elif domain.type[i] == 2:
                    n_typeII[frame] += 1
                    v_typeII[frame] += volume
                elif domain.type[i] == 3:
                    n_typeIII[frame] += 1
                    v_typeIII[frame] += volume
                elif domain.type[i] == 0:
                    n_partial_depth[frame] += 1
                    v_partial_depth[frame] += volume
            
            # Transitions
            if i == 0:
                if frame != 0:
                    if domain.type[i] == 1:
                        tr_stripe_I[frame] += 1
                    elif domain.type[i] == 2:
                        tr_stripe_II[frame] += 1
                    elif domain.type[i] == 3:
                        tr_stripe_III[frame] += 1
            else:
                if domain.is_stripe[i-1] and not domain.is_stripe[i]:
                    if domain.type[i] == 1:
                        tr_stripe_I[frame] += 1
                    elif domain.type[i] == 2:
                        tr_stripe_II[frame] += 1
                    elif domain.type[i] == 3:
                        tr_stripe_III[frame] += 1
                
                if domain.type[i] != domain.type[i-1]:
                    if domain.type[i-1] == 1:
                        if domain.type[i] == 2:
                            tr_I_II[frame] += 1
                        elif domain.type[i] == 3:
                            tr_I_III[frame] += 1
                    elif domain.type[i-1] == 2:
                        if domain.type[i] == 1:
                            tr_II_I[frame] += 1
                        elif domain.type[i] == 3:
                            tr_II_III[frame] += 1
                    elif domain.type[i-1] == 3:
                        if domain.type[i] == 1:
                            tr_III_I[frame] += 1
                            if no_rot:
                                tr_III_I_norot[frame] += 1
                            else:
                                tr_III_I_rot[frame] += 1
                        elif domain.type[i] == 2:
                            tr_III_II[frame] += 1
                            if no_rot:
                                tr_III_II_norot[frame] += 1
                            else:
                                tr_III_II_rot[frame] += 1
    
    # Transition tracking: categorize domains by their transition path
    idx_I = []
    idx_II = []
    idx_II_III_I_CW = []
    idx_II_III_I_CCW = []
    idx_II_III_II = []
    idx_partial_depth = []
    idx_partial_depth_artifact = []
    transition_dict = {}
    
    for domain_idx, domain in domains_chron.items():
        transition_dict[domain_idx] = {}
        types = _normal_types(domain)
        normal_indices = _normal_frame_indices(domain)

        if 'partial_depth' in getattr(domain, 'tags', []):
            idx_partial_depth.append(domain_idx)
            if 'partial_depth_artifact' in getattr(domain, 'tags', []):
                idx_partial_depth_artifact.append(domain_idx)
                transition_dict[domain_idx]['t1'] = None
                transition_dict[domain_idx]['t2'] = None
                continue

        if not types:
            transition_dict[domain_idx]['t1'] = None
            transition_dict[domain_idx]['t2'] = None
            continue
        
        if types[0] == 1:
            idx_I.append(domain_idx)
            first_idx = normal_indices[0]
            last_idx = normal_indices[-1]
        elif types[0] == 2:
            if all(x == 2 for x in types) and 'rotates' not in domain.tags:
                continue
            if all(x == 2 for x in types) and 'rotates' in domain.tags:
                idx_II.append(domain_idx)
                first_idx = normal_indices[0]
                last_idx = normal_indices[-1]
            elif all(x in (2, 3) for x in types):
                idx_II_III_II.append(domain_idx)
                first_idx = next((normal_indices[i] for i in range(len(types)-1) if types[i] == 2 and types[i+1] == 3), None)
                last_idx = max((normal_indices[i + 1] for i in range(len(types)-1) if types[i] == 3 and types[i+1] == 2), default=None)
            elif types[-1] == 1:
                try:
                    final_idx = normal_indices[-1]
                    gammas = [np.mean(z) for z in domain.gamma[final_idx] if z is not None and np.asarray(z).size > 0]
                    if np.mean(gammas) < 0:
                        idx_II_III_I_CW.append(domain_idx)
                    else:
                        idx_II_III_I_CCW.append(domain_idx)
                except (TypeError, AttributeError):
                    idx_II_III_I_CCW.append(domain_idx)
                
                first_idx = next((normal_indices[i] for i in range(len(types)-1) if types[i] == 2 and types[i+1] == 3), None)
                last_idx = max((normal_indices[i + 1] for i in range(len(types)-1) if types[i] == 3 and types[i+1] == 1), default=None)
            else:
                first_idx = None
                last_idx = None
        else:
            first_idx = None
            last_idx = None
        
        transition_dict[domain_idx]['t1'] = first_idx
        transition_dict[domain_idx]['t2'] = last_idx
    
    return {
        'n_frames': n_frames,
        'n_typeI_stripe': n_typeI_stripe, 'n_typeII_stripe': n_typeII_stripe, 'n_typeIII_stripe': n_typeIII_stripe,
        'n_typeI': n_typeI, 'n_typeII': n_typeII, 'n_typeIII': n_typeIII,
        'n_partial_depth': n_partial_depth,
        'v_typeI_stripe': v_typeI_stripe, 'v_typeII_stripe': v_typeII_stripe, 'v_typeIII_stripe': v_typeIII_stripe,
        'v_typeI': v_typeI, 'v_typeII': v_typeII, 'v_typeIII': v_typeIII,
        'v_partial_depth': v_partial_depth,
        'bg_vol': bg_vol, 'total_vol': total_vol,
        'tr_stripe_I': tr_stripe_I, 'tr_stripe_II': tr_stripe_II, 'tr_stripe_III': tr_stripe_III,
        'tr_I_II': tr_I_II, 'tr_I_III': tr_I_III,
        'tr_II_I': tr_II_I, 'tr_II_III': tr_II_III,
        'tr_III_I': tr_III_I, 'tr_III_II': tr_III_II,
        'tr_III_I_norot': tr_III_I_norot, 'tr_III_I_rot': tr_III_I_rot,
        'tr_III_II_norot': tr_III_II_norot, 'tr_III_II_rot': tr_III_II_rot,
        'rotations': rotations,
        'transition_dict': transition_dict,
        'idx_I': idx_I, 'idx_II': idx_II, 'idx_II_III_I_CW': idx_II_III_I_CW, 
        'idx_II_III_I_CCW': idx_II_III_I_CCW, 'idx_II_III_II': idx_II_III_II,
        'idx_partial_depth': idx_partial_depth, 'idx_partial_depth_artifact': idx_partial_depth_artifact,
    }


# ============================================================================
# DEBUGGING PLOTS
# ============================================================================

def plot_domains_z(domains_z, image_shape, color='lime', properties=True, size=0.5, figsize=(6,6)):
    """
    Diagnostic plot of contours found in a z-slice of magnetization.
    """
    
    fig, ax = plt.subplots(1,1,figsize=figsize)
    ax.imshow(np.zeros(image_shape), cmap='gray')  # blank canvas
    for key in domains_z.keys():
        """
        print(f"Domain {key}")
        print(f"Center: {domains_z[key]['properties']['center']}")
        print(f"Area: {domains_z[key]['properties']['area']:.2f}")
        print(f"Perimeter: {domains_z[key]['properties']['perimeter']:.2f}")
        print(f"Aspect Ratio: {domains_z[key]['properties']['aspect_ratio']:.2f}")
        print(f"Orientation: {np.rad2deg(domains_z[key]['properties']['orientation']):.2f}°")
        """
        contour = domains_z[key]['contours']
        contour = contour.squeeze()
        if contour.ndim == 2:  # safeguard for contours with more than one point
            ax.scatter(contour[:, 0]%image_shape[0], contour[:, 1]%image_shape[1], 
                        color=color, marker="s", s=size)
        if properties:
            ax.text(domains_z[key]['properties']['center'][0]%image_shape[0],domains_z[key]['properties']['center'][1]%image_shape[1], f"{key}", fontsize=12, color='white', ha='center', va='center')
    ax.invert_yaxis()  # OpenCV uses (0,0) top-left; Matplotlib uses bottom-left
    ax.set_title("Contours")
    style_prb_axes(ax)
    return fig, ax


# ============================================================================
# BL BEHAVIOR PLOTS
# ============================================================================

def _highlighted_line_style(
    domain_id,
    highlight_domain_ids,
    lw,
    alpha,
    *,
    background_lw_scale=0.7,
    background_alpha_scale=0.3,
    highlight_lw_scale=1.8,
    highlight_alpha=None,
    highlight_min_alpha=0.95,
):
    """Return line styling that keeps one trajectory legible in an ensemble."""

    if highlight_domain_ids is None:
        return lw, alpha, 2, []
    highlighted = {highlight_domain_ids} if np.isscalar(highlight_domain_ids) else set(highlight_domain_ids)
    if domain_id in highlighted:
        line_width = float(highlight_lw_scale) * lw
        line_alpha = max(alpha, float(highlight_min_alpha)) if highlight_alpha is None else float(highlight_alpha)
        return line_width, line_alpha, 8, [withStroke(linewidth=line_width + 1.5, foreground="white")]
    return float(background_lw_scale) * lw, float(background_alpha_scale) * alpha, 1, []


# TODO(refactor): Share chronology filtering, time-axis construction, and line
# styling with the other Bloch-line time-series plotters below.
def plot_bl_height_over_time(ax, domains, absolute_time=False, frame_to_time=0.25, cell_size_nm=3.2,
                             lw=1.8, lw2=1.8, a=0.25, a2=0.1, a3=0.1, s=2, legend=False,
                             highlight_domain_ids=None, background_lw_scale=0.7,
                             background_alpha_scale=0.3, highlight_lw_scale=1.8,
                             highlight_alpha=None, highlight_min_alpha=0.95,
                             highlight_zorder=None, fill_alpha=None,
                             background_fill_alpha=None, highlight_fill_alpha=None,
                             background_fill_alpha_scale=0.3,
                             highlight_fill_alpha_scale=1.5, legend_loc="best"):
    """
    Plot the average BL height (z_extent[1] - z_extent[0]) vs. time for all domains
    while they are Type III (type == 3). 
    Uses:
      - x = domain.frames[i] * frame_to_time
      - y = average BL height across all BLs in that frame
    Colors encode final domain type:
      green → final type 2
      blue  → final type 1
    Formatted for PRB figure style.
    """

    # PRB-style figure
    if ax is None:
        fig, ax = plt.subplots(figsize=(3.3, 2.5), dpi=600)  # PRB column width ~3.25 in, row ~4-5 in

    plotted_orientation_types = set()
    for domain_id, domain in domains.items():
        if domain.frames[0] == 0:
            continue  # skip domains starting at frame 0
        final_idx = _final_normal_index(domain)
        if final_idx is None:
            continue
        final_type = domain.type[final_idx]

        times = []
        bl_heights_0 = []
        bl_heights_1 = []
        use_label = False

        # Categorize based on final type and helicity
        if final_type == 2 and 3 in domain.type:
            color = COLOR_II_III_II
        elif final_type == 1:
            # Average gamma over z-slices in final frame
            gammas = [np.mean(z) for z in domain.gamma[final_idx] if z is not None and np.asarray(z).size > 0]
            # check skyrmion chirality
            if np.mean(gammas) < 0:
                color = COLOR_I_CW
            else:
                color = COLOR_I_CCW
        else:
            continue  # only plot domains that were ever type III

        for i, bls in enumerate(domain.bls):
            # collect all BL z_extent heights
            heights_0 = [
                bl['z_extent'][0]
                for bl in bls.values()
                if 'z_extent' in bl
            ]
            heights_1 = [
                bl['z_extent'][1]
                for bl in bls.values()
                if 'z_extent' in bl
            ]
            if not heights_0 and not heights_1:
                continue

            avg_height_0 = np.mean(heights_0)*cell_size_nm # convert to nm
            avg_height_1 = np.mean(heights_1)*cell_size_nm # convert to nm
            bl_heights_0.append(avg_height_0)
            bl_heights_1.append(avg_height_1)

            if absolute_time:
                t = domain.frames[i] * frame_to_time
            else:
                t = (domain.frames[i]-domain.frames[0]) * frame_to_time
            times.append(t)

        if times:
            line_lw, line_alpha, zorder, path_effects = _highlighted_line_style(
                domain_id, highlight_domain_ids, lw, a,
                background_lw_scale=background_lw_scale,
                background_alpha_scale=background_alpha_scale,
                highlight_lw_scale=highlight_lw_scale,
                highlight_alpha=highlight_alpha,
                highlight_min_alpha=highlight_min_alpha,
            )
            is_highlighted = highlight_domain_ids is not None and (
                domain_id == highlight_domain_ids if np.isscalar(highlight_domain_ids)
                else domain_id in highlight_domain_ids
            )
            if is_highlighted and highlight_zorder is not None:
                zorder = float(highlight_zorder)
            marker_zorder = zorder + (0.2 if is_highlighted and highlight_zorder is not None else 2)
            connector_zorder = zorder + (0.1 if is_highlighted and highlight_zorder is not None else 1)
            base_fill_alpha = float(a2 if fill_alpha is None else fill_alpha)
            if is_highlighted:
                current_fill_alpha = (
                    base_fill_alpha * float(highlight_fill_alpha_scale)
                    if highlight_fill_alpha is None
                    else float(highlight_fill_alpha)
                )
            elif highlight_domain_ids is None:
                current_fill_alpha = base_fill_alpha
            else:
                current_fill_alpha = (
                    base_fill_alpha * float(background_fill_alpha_scale)
                    if background_fill_alpha is None
                    else float(background_fill_alpha)
                )
            current_fill_alpha = float(np.clip(current_fill_alpha, 0.0, 1.0))
            ax.plot(times, bl_heights_0, color=color, ls='-', lw=line_lw, alpha=line_alpha,
                    zorder=zorder, path_effects=path_effects)
            ax.plot(times, bl_heights_1, color=color, lw=line_lw, ls='-', alpha=line_alpha,
                    zorder=zorder, path_effects=path_effects)
            lower_surface = np.zeros(len(times), dtype=float)
            upper_surface = np.full(
                len(times),
                (int(domain.shape[2]) - 1) * cell_size_nm,
                dtype=float,
            )
            ax.fill_between(
                times, lower_surface, bl_heights_0,
                color=color, alpha=current_fill_alpha, zorder=zorder - 1,
            )
            ax.fill_between(
                times, bl_heights_1, upper_surface,
                color=color, alpha=current_fill_alpha, zorder=zorder - 1,
            )
            if bl_heights_0[-1] == bl_heights_1[-1]:
                ax.scatter(times[-1], bl_heights_0[-1], marker="o", color=color, s=s, alpha=a3, zorder=marker_zorder)
            else:
                ax.scatter(times[-1], bl_heights_0[-1], marker="^", color=color, s=s, alpha=a3, zorder=marker_zorder)
                ax.scatter(times[-1], bl_heights_1[-1], marker="v", color=color, s=s, alpha=a3, zorder=marker_zorder)
                ax.vlines(times[-1], ymin=bl_heights_0[-1], ymax=bl_heights_1[-1], color=color,
                          ls=':', lw=lw2, alpha=a3, zorder=connector_zorder)

    labels = ["II→III→II", "II→III→I, CW", "II→III→I, CCW"]
    colors = [COLOR_II_III_II, COLOR_I_CW, COLOR_I_CCW]
    for i in range(3):
        ax.plot([], [], color=colors[i], lw=lw, ls='-', label=labels[i])  # dummy for legend

    # PRB styling
    if absolute_time:
        ax.set_xlabel("Simulation time (ns)")
    else:
        ax.set_xlabel("Time after nucleation (ns)")
    ax.set_ylabel("Bloch line extent (nm)")
    ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)
    ax.minorticks_on()
    if legend:
        ax.legend(loc=legend_loc)
    return ax

def plot_bl_orientation_over_time(ax, domains, absolute_time=False, frame_to_time=0.25, cell_size_nm=3.2,
                                  a=0.2, lw=1.8, legend=True, highlight_domain_ids=None,
                                  connect_gaps=False, max_gap_frames=5, gap_linestyle='--',
                                  minimum_orientation_deg=None, orientation_types=("in", "out"),
                                  orientation_linestyles=None, orientation_labels=None,
                                  orientation_ylim=None, unwrap_orientations=True):
    """
    Plot inwards and outwards Bloch-line polar orientations vs. time.

    Each BL orientation is the polar angle of the representative BL position
    about the domain center, with +x as theta = 0. By default each trace is
    unwrapped through time, so a BL passing through +/-180 degrees does not
    create an artificial jump. No angular threshold filter is applied.

    Uses:
      - x = domain.frames[i] * frame_to_time
      - y = BL polar orientation in degrees
    Colors encode final domain type:
      green → final type 2
      blue  → final type 1
    Formatted for PRB figure style.
    """

    # PRB-style figure
    if ax is None:
        fig, ax = plt.subplots(figsize=(3.3, 2.5), dpi=600)  # PRB column width ~3.25 in, row ~4-5 in

    plotted_orientation_types = set()
    for domain_id, domain in domains.items():
        if domain.frames[0] == 0:
            continue  # skip domains starting at frame 0
        final_idx = _final_normal_index(domain)
        if final_idx is None:
            continue
        final_type = domain.type[final_idx]

        # Categorize based on final type and helicity
        if final_type == 2 and 3 in domain.type:
            color = COLOR_II_III_II
        elif final_type == 1:
            # Average gamma over z-slices in final frame
            gammas = [np.mean(z) for z in domain.gamma[final_idx] if z is not None and np.asarray(z).size > 0]
            # check skyrmion chirality
            if np.mean(gammas) < 0:
                color = COLOR_I_CW
            else:
                color = COLOR_I_CCW
        else:
            continue  # only plot domains that were ever type III

        line_lw, line_alpha, zorder, path_effects = _highlighted_line_style(
            domain_id, highlight_domain_ids, lw, a
        )
        if orientation_linestyles is None:
            orientation_linestyles = {"in": "-", "out": "--", "legacy": "-"}
        if orientation_labels is None:
            orientation_labels = {"in": "Inward BL", "out": "Outward BL", "legacy": "Legacy BL pair"}
        for orientation_type, raw_orientations in _bloch_orientation_series_by_type(
            domain,
            orientation_types=orientation_types,
        ).items():
            times = []
            bl_orientations = []
            below_minimum = []
            for i, bl_orientation in enumerate(raw_orientations):
                if i >= len(domain.frames):
                    continue
                if absolute_time:
                    t = domain.frames[i] * frame_to_time
                else:
                    t = (domain.frames[i]-domain.frames[0]) * frame_to_time
                times.append(t)

                is_below_minimum = (
                    np.isfinite(bl_orientation)
                    and minimum_orientation_deg is not None
                    and np.rad2deg(bl_orientation) < float(minimum_orientation_deg)
                )
                below_minimum.append(bool(is_below_minimum))
                valid_orientation = np.isfinite(bl_orientation) and not is_below_minimum
                bl_orientations.append(float(bl_orientation) if valid_orientation else np.nan)

            if not times:
                continue
            plotted_orientation_types.add(orientation_type)
            orientations = np.asarray(bl_orientations, dtype=float)
            finite_indices = np.flatnonzero(np.isfinite(orientations))
            if unwrap_orientations:
                plotted_angles = _unwrap_contiguous_finite_segments(orientations)
            else:
                plotted_angles = np.arctan2(np.sin(orientations), np.cos(orientations))
            orientation_degrees = np.rad2deg(plotted_angles)
            below_minimum = np.asarray(below_minimum, dtype=bool)
            if minimum_orientation_deg is not None:
                below_unwrapped_minimum = (
                    np.isfinite(orientation_degrees)
                    & (orientation_degrees < float(minimum_orientation_deg))
                )
                below_minimum |= below_unwrapped_minimum
                orientation_degrees[below_unwrapped_minimum] = np.nan
            finite_indices = np.flatnonzero(np.isfinite(orientation_degrees))
            linestyle = orientation_linestyles.get(orientation_type, "-")
            ax.plot(times, orientation_degrees, color=color, lw=line_lw, ls=linestyle,
                    alpha=line_alpha, zorder=zorder, path_effects=path_effects)
            if connect_gaps and finite_indices.size > 1:
                for left, right in zip(finite_indices[:-1], finite_indices[1:]):
                    if right == left + 1:
                        continue
                    missing_frames = int(domain.frames[right]) - int(domain.frames[left]) - 1
                    if max_gap_frames is not None and missing_frames > int(max_gap_frames):
                        continue
                    if any(below_minimum[left + 1:right]):
                        continue
                    ax.plot(
                        [times[left], times[right]],
                        [orientation_degrees[left], orientation_degrees[right]],
                        color=color,
                        lw=0.85 * line_lw,
                        ls=gap_linestyle,
                        alpha=min(line_alpha, 0.75),
                        zorder=zorder,
                        path_effects=path_effects,
                    )

    labels = ["II→III→II", "II→III→I, CW", "II→III→I, CCW"]
    colors = [COLOR_II_III_II, COLOR_I_CW, COLOR_I_CCW]
    for i in range(3):
        ax.plot([], [], color=colors[i], lw=lw, label=labels[i])  # dummy for legend
    plotted_orientation_types = tuple(
        orientation_type
        for orientation_type in ("in", "out", "legacy")
        if orientation_type in plotted_orientation_types
    )
    if orientation_linestyles is None:
        orientation_linestyles = {"in": "-", "out": "--", "legacy": "-"}
    if orientation_labels is None:
        orientation_labels = {"in": "Inward BL", "out": "Outward BL", "legacy": "Legacy BL pair"}
    for orientation_type in plotted_orientation_types:
        if orientation_type not in orientation_labels:
            continue
        ax.plot(
            [],
            [],
            color=PRB_COLORS["black"],
            lw=lw,
            ls=orientation_linestyles.get(orientation_type, "-"),
            label=orientation_labels[orientation_type],
        )

    # PRB styling
    if absolute_time:
        ax.set_xlabel("Simulation time (ns)")
    else:
        ax.set_xlabel("Time after nucleation (ns)")
    if unwrap_orientations:
        ax.set_ylabel(r"Bloch line angular position, $\theta_{\mathrm{BL}}$ (deg.)")
    else:
        ax.set_ylabel(r"Bloch line orientation, $\theta_{\mathrm{BL}}$ (deg.)")
    if orientation_ylim is not None and not unwrap_orientations:
        ax.set_ylim(*orientation_ylim)
        ax.set_yticks([-180, -90, 0, 90, 180])
    ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)
    ax.minorticks_on()
    if legend:
        ax.legend()
    return ax


def plot_bl_angular_delta_over_time(ax, domains, absolute_time=False, frame_to_time=0.25,
                                    a=0.2, lw=1.8, legend=True, highlight_domain_ids=None,
                                    signed=False, delta_ylim=None, background_lw_scale=0.7,
                                    background_alpha_scale=0.3, highlight_lw_scale=1.8,
                                    highlight_alpha=None, highlight_min_alpha=0.95,
                                    legend_loc="best", append_type1_zero_endpoint=False,
                                    type1_zero_endpoint="smaller"):
    """
    Plot angular separation between the representative inward and outward BLs.

    The delta is computed as the shortest circular difference between the
    outward and inward BL polar angles about the domain center. By default the
    absolute separation is shown, so values live between 0 and 180 degrees.
    Set ``signed=True`` to preserve the signed out-minus-in convention in the
    range [-180, 180].  When ``append_type1_zero_endpoint=True``, trajectories
    whose final normal state is Type I receive an additional zero-separation
    point. ``type1_zero_endpoint`` selects its x position: ``"extrapolate"``
    uses the forward linear zero-crossing of the last two finite measurements,
    ``"next_frame"`` uses one simulation frame after the final finite
    measurement, and ``"smaller"`` uses the earlier of the two. If a forward
    intercept cannot be calculated, all modes fall back to ``"next_frame"``.
    """

    if ax is None:
        fig, ax = plt.subplots(figsize=(3.3, 2.5), dpi=600)

    type1_zero_endpoint = str(type1_zero_endpoint).lower()
    valid_endpoint_modes = {"extrapolate", "next_frame", "smaller"}
    if type1_zero_endpoint not in valid_endpoint_modes:
        raise ValueError(
            "type1_zero_endpoint must be one of "
            f"{sorted(valid_endpoint_modes)}, got {type1_zero_endpoint!r}"
        )

    for domain_id, domain in domains.items():
        if domain.frames[0] == 0:
            continue
        final_idx = _final_normal_index(domain)
        if final_idx is None:
            continue
        final_type = domain.type[final_idx]

        if final_type == 2 and 3 in domain.type:
            color = COLOR_II_III_II
        elif final_type == 1:
            gammas = [np.mean(z) for z in domain.gamma[final_idx] if z is not None and np.asarray(z).size > 0]
            color = COLOR_I_CW if np.mean(gammas) < 0 else COLOR_I_CCW
        else:
            continue

        series = _bloch_orientation_series_by_type(domain, orientation_types=("in", "out"))
        in_angles = np.asarray(series.get("in", []), dtype=float)
        out_angles = np.asarray(series.get("out", []), dtype=float)
        n = min(len(domain.frames), in_angles.size, out_angles.size)
        if n == 0:
            continue

        times = []
        deltas = []
        for i in range(n):
            if absolute_time:
                t = domain.frames[i] * frame_to_time
            else:
                t = (domain.frames[i] - domain.frames[0]) * frame_to_time
            times.append(t)

            if np.isfinite(in_angles[i]) and np.isfinite(out_angles[i]):
                delta = np.arctan2(
                    np.sin(out_angles[i] - in_angles[i]),
                    np.cos(out_angles[i] - in_angles[i]),
                )
                if not signed:
                    delta = abs(delta)
                deltas.append(np.rad2deg(delta))
            else:
                deltas.append(np.nan)

        if not np.any(np.isfinite(deltas)):
            continue

        if append_type1_zero_endpoint and final_type == 1:
            # Type-I conversion removes the inward/outward Bloch-line pair.
            # Place the visual endpoint after the final measured separation,
            # rather than at a later partial-depth frame with no BL data.
            # If the final trend reaches zero sooner, use that x-intercept.
            finite_indices = np.flatnonzero(np.isfinite(deltas))
            last_finite_idx = finite_indices[-1]
            last_frame = int(domain.frames[last_finite_idx])
            if absolute_time:
                zero_time = (last_frame + 1) * frame_to_time
            else:
                zero_time = (last_frame + 1 - domain.frames[0]) * frame_to_time
            intercept_time = None
            if finite_indices.size >= 2:
                previous_finite_idx = finite_indices[-2]
                previous_time = float(times[previous_finite_idx])
                last_time = float(times[last_finite_idx])
                previous_delta = float(deltas[previous_finite_idx])
                last_delta = float(deltas[last_finite_idx])
                time_step = last_time - previous_time
                if time_step > 0:
                    slope = (last_delta - previous_delta) / time_step
                    if np.isfinite(slope) and slope != 0:
                        candidate_intercept = last_time - last_delta / slope
                        if np.isfinite(candidate_intercept) and candidate_intercept > last_time:
                            intercept_time = candidate_intercept
            if intercept_time is not None:
                if type1_zero_endpoint == "extrapolate":
                    zero_time = intercept_time
                elif type1_zero_endpoint == "smaller":
                    zero_time = min(zero_time, intercept_time)
            times = times[:last_finite_idx + 1] + [zero_time]
            deltas = deltas[:last_finite_idx + 1] + [0.0]

        line_lw, line_alpha, zorder, path_effects = _highlighted_line_style(
            domain_id, highlight_domain_ids, lw, a,
            background_lw_scale=background_lw_scale,
            background_alpha_scale=background_alpha_scale,
            highlight_lw_scale=highlight_lw_scale,
            highlight_alpha=highlight_alpha,
            highlight_min_alpha=highlight_min_alpha,
        )
        ax.plot(
            times,
            deltas,
            color=color,
            lw=line_lw,
            alpha=line_alpha,
            zorder=zorder,
            path_effects=path_effects,
        )

    labels = ["II→III→II", "II→III→I, CW", "II→III→I, CCW"]
    colors = [COLOR_II_III_II, COLOR_I_CW, COLOR_I_CCW]
    for label, color in zip(labels, colors):
        ax.plot([], [], color=color, lw=lw, label=label)

    if absolute_time:
        ax.set_xlabel("Simulation time (ns)")
    else:
        ax.set_xlabel("Time after nucleation (ns)")
    if signed:
        ax.set_ylabel(r"BL angular offset, $\Delta\theta_{\mathrm{BL}}$ (deg.)")
        if delta_ylim is None:
            delta_ylim = (-180, 180)
        ax.set_yticks([-180, -90, 0, 90, 180])
    else:
        ax.set_ylabel(r"BL angular separation, $|\Delta\theta_{\mathrm{BL}}|$ (deg.)")
        if delta_ylim is None:
            delta_ylim = (0, 180)
        ax.set_yticks([0, 45, 90, 135, 180])
    if delta_ylim is not None:
        ax.set_ylim(*delta_ylim)
    ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)
    ax.minorticks_on()
    if legend:
        ax.legend(loc=legend_loc)
    return ax


# ============================================================================
# DEPTH PLOTS
# ============================================================================

def plot_avg_var_vs_z(ax, domains_chron, stats, var, collapse_method = 'avg',
                      scatter=False, size=1, label=None, title=False, skipII=True,
                      transition=False, frame_offset=0, z_step_nm=3.2, scale=1.0):
    """
    Plot average variable across all domains, grouped by final type:
      - Type-II (green)
      - Type-I CW (blue)
      - Type-I CCW (red)

    Plot is assigned to a specific ax.

    Parameters
    ----------
    domains_chron : dict
        Dictionary of domain objects.
        Each domain.gamma[-1] should be a list or array vs z.
    stats : dict
        Dictionary of statistics.
    var : str
        Variable to plot.
    z_step_nm : float, optional
        z step in nm for labeling the z-axis.
    """

    # Storage for variable profiles
    var_II_always = []
    var_II = []
    var_I_CW = []
    var_I_CCW = []

    for idx, domain in domains_chron.items():
        if filter_domains(domain, min_frames=3, skipII=skipII):
            continue  # skip domains that don't meet criteria

        Nz = domain.shape[2]
        vars_z = np.zeros(Nz)

        # find frame of transition from dictionary
        if transition == 1:
            frame_offset = stats['transition_dict'][idx]['t1']+frame_offset if stats['transition_dict'][idx]['t1'] is not None else frame_offset
        if transition == 2:
            frame_offset = stats['transition_dict'][idx]['t2']+frame_offset if stats['transition_dict'][idx]['t2'] is not None else frame_offset

        # check for requested variable
        var_list = getattr(domain, var)[0+frame_offset]
        if not var_list:
            var_list = domain.properties[var][0+frame_offset]
        if len(var_list) != Nz:
            continue

        # collapse variable for each z slice
        for z,var_z in enumerate(var_list):
            if collapse_method == 'avg' or collapse_method == 'mean':
                vars_z[z] = np.mean(var_z)
            if collapse_method == 'min':
                vars_z[z] = min(var_z)
            if collapse_method == 'max':
                vars_z[z] = max(var_z)
            if collapse_method == 'abs':
                vars_z[z] = max(var_z, key=abs)
            if collapse_method == 'sum':
                vars_z[z] = np.sum(var_z)

        # assign value to appropriate category based on final type
        if idx in stats['idx_II']:
            var_II_always.append(vars_z)
        elif idx in stats['idx_II_III_II']:
            var_II.append(vars_z)
        elif idx in stats['idx_II_III_I_CW']:
            var_I_CW.append(vars_z)
        elif idx in stats['idx_II_III_I_CCW']:
            var_I_CCW.append(vars_z)

    avg_II, std_II = avg_std(var_II)
    avg_II_always, std_II_always = avg_std(var_II_always)
    avg_CW, std_CW = avg_std(var_I_CW)
    avg_CCW, std_CCW = avg_std(var_I_CCW)

    z = np.arange(Nz) * z_step_nm #type: ignore

    if avg_II is not None:
        if scatter:
            for var in var_II:
                ax.scatter(z, var, color=COLOR_II_III_II, s=size, alpha=0.2)
        else:
            ax.plot(z, avg_II, color=COLOR_II_III_II, lw=1.8, label='II→III→II')
            ax.fill_between(z, avg_II - std_II, avg_II + std_II, color=COLOR_II_III_II, alpha=0.2)
    if avg_II_always is not None:
        if scatter:
            for var in var_II_always:
                ax.scatter(z, var, color=COLOR_II, s=size, alpha=0.2)
        else:
            ax.plot(z, avg_II_always, color=COLOR_II, lw=1.8, label='II')
            ax.fill_between(z, avg_II_always - std_II_always, avg_II_always + std_II_always, color=COLOR_II, alpha=0.2)
    if avg_CW is not None:
        if scatter:
            for var in var_I_CW:
                ax.scatter(z, var, color=COLOR_I_CW, s=size, alpha=0.2)
        else:
            ax.plot(z, avg_CW, color=COLOR_I_CW, lw=1.8, label='II→III→I, CW')
            ax.fill_between(z, avg_CW - std_CW, avg_CW + std_CW, color=COLOR_I_CW, alpha=0.2)
    if avg_CCW is not None:
        if scatter:
            for var in var_I_CCW:
                ax.scatter(z, var, color=COLOR_I_CCW, s=size, alpha=0.2)
        else:
            ax.plot(z, avg_CCW, color=COLOR_I_CCW, lw=1.8, label='II→III→I, CCW')
            ax.fill_between(z, avg_CCW - std_CCW, avg_CCW + std_CCW, color=COLOR_I_CCW, alpha=0.2)

    if title:
        ax.set_title(f"Average {label} vs z", pad=3)
    ax.set_xlabel("z (nm)")
    ax.set_ylabel(f"Average {label}")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.6)

    return
    
def plot_energy_ratio_vs_z(ax, domains_chron, stats, Enum='Zeeman', Edenom='demag',
                           transition=False, frame_offset=0, skip_list=[],
                           skipII=True, allcolors=False, avg_std=False, z_step_nm=3.2,
                           sII=5, sIII=1, aII = 0.5, aIII = 0.1, legend=False,
                           y_scale=None, y_unit_label=None, lwII=1.2, lwIII=1.2):
    """
    Plot the relative strength of Enum to Edenom energy vs z, categorized by final domain type.

    The ratio is computed as:
        ratio(z) = E_{Enum}_z[0][z] / E_{Enum}_z[0][z]

    Categories:
    1) Ends as Type-II (green)
    2) Ends as Type-I, γ < 0 (blue)
    3) Ends as Type-I, γ > 0 (red)

    ``lwII`` and ``lwIII`` control line widths in points for Type-II-only
    domains and domains that pass through Type III, including mean curves.
    """

    ratios_II = []
    ratios_II_always = []
    ratios_III_ever = []
    ratios_I_CW = []
    ratios_I_CCW = []

    for idx, domain in domains_chron.items():
        if (filter_domains(domain, min_frames=3, skipII=skipII) or (idx in skip_list)):
            continue  # skip domains that don't meet criteria

        # Check energy data availability
        if ((Enum and f'E_{Enum}_z' not in domain.energy) or (Edenom and f'E_{Edenom}_z' not in domain.energy)):
            continue

        # find frame of transition from dictionary
        if transition:
            frame_offset = stats['transition_dict'][idx]['t1']+frame_offset if stats['transition_dict'][idx]['t1'] is not None else frame_offset

        nom = np.array(domain.energy['E_'+Enum+'_z'][0+frame_offset])
        ratio = np.zeros_like(nom)
        if Edenom is not None:
            denom  = np.array(domain.energy['E_'+Edenom+'_z'][0+frame_offset])
            valid = denom != 0
            ratio[valid] = nom[valid] / denom[valid]
        else:
            ratio = nom
        Nz = len(nom)
        if Nz != 25:
            continue  # skip domains with unexpected z-length

        # Categorize based on final type and helicity
        if idx in stats['idx_II_III_II'] or idx in stats['idx_II_III_I_CW'] or idx in stats['idx_II_III_I_CCW']:
            ratios_III_ever.append(ratio)
        if idx in stats['idx_II']:
            ratios_II_always.append(ratio)
        elif idx in stats['idx_II_III_II']:
            ratios_II.append(ratio)
        elif idx in stats['idx_II_III_I_CW']:
            ratios_I_CW.append(ratio)
        elif idx in stats['idx_II_III_I_CCW']:
            ratios_I_CCW.append(ratio)

    Nz = domain.shape[2] #type: ignore

    scale_exponent = None
    resolved_y_scale = 1.0
    if y_scale == "auto":
        all_values = [
            np.asarray(ratio, dtype=float).ravel()
            for group in (ratios_II, ratios_II_always, ratios_III_ever, ratios_I_CW, ratios_I_CCW)
            for ratio in group
        ]
        finite_values = np.concatenate([values[np.isfinite(values)] for values in all_values]) if all_values else np.array([])
        if finite_values.size:
            max_abs = float(np.nanmax(np.abs(finite_values)))
            if max_abs > 0:
                scale_exponent = int(np.floor(np.log10(max_abs)))
                resolved_y_scale = float(10.0 ** scale_exponent)
    elif y_scale not in (None, 1, 1.0):
        resolved_y_scale = float(y_scale)
        if resolved_y_scale <= 0:
            raise ValueError("y_scale must be positive, None, or 'auto'")
        scale_exponent = int(np.round(np.log10(resolved_y_scale)))

    if not np.isclose(resolved_y_scale, 1.0):
        ratios_II = [ratio / resolved_y_scale for ratio in ratios_II]
        ratios_II_always = [ratio / resolved_y_scale for ratio in ratios_II_always]
        ratios_III_ever = [ratio / resolved_y_scale for ratio in ratios_III_ever]
        ratios_I_CW = [ratio / resolved_y_scale for ratio in ratios_I_CW]
        ratios_I_CCW = [ratio / resolved_y_scale for ratio in ratios_I_CCW]

    mean_II, std_II = safe_mean_std(ratios_II)
    mean_II_always, std_II_always = safe_mean_std(ratios_II_always)
    mean_I_CW, std_I_CW = safe_mean_std(ratios_I_CW)
    mean_I_CCW, std_I_CCW = safe_mean_std(ratios_I_CCW)

    # Plot (PRB style)
    if avg_std:
        if mean_II_always is not None:
            ax.plot(z_step_nm*np.arange(Nz), mean_II_always, color=COLOR_II, lw=lwII, label='II')
            ax.fill_between(z_step_nm*np.arange(Nz), mean_II_always - std_II_always, mean_II_always + std_II_always, color=COLOR_II, alpha=0.2)
        if mean_II is not None:
            ax.plot(z_step_nm*np.arange(Nz), mean_II, color=COLOR_II_III_II, lw=lwIII, label='II→III→II')
            ax.fill_between(z_step_nm*np.arange(Nz), mean_II - std_II, mean_II + std_II, color=COLOR_II_III_II, alpha=0.2)
        if mean_I_CW is not None:
            ax.plot(z_step_nm*np.arange(Nz), mean_I_CW, color=COLOR_I_CW, lw=lwIII, label='II→III→I, CW')
            ax.fill_between(z_step_nm*np.arange(Nz), mean_I_CW - std_I_CW, mean_I_CW + std_I_CW, color=COLOR_I_CW, alpha=0.2)
        if mean_I_CCW is not None:
            ax.plot(z_step_nm*np.arange(Nz), mean_I_CCW, color=COLOR_I_CCW, lw=lwIII, label='II→III→I, CCW')
            ax.fill_between(z_step_nm*np.arange(Nz), mean_I_CCW - std_I_CCW, mean_I_CCW + std_I_CCW, color=COLOR_I_CCW, alpha=0.2)
    else:
        ax.scatter([], [], color=COLOR_II, s=sII, marker='s', label='II', alpha=1)
        ax.scatter([], [], color=COLOR_II_III_II, s=sIII, label='II→III→II', alpha=1)
        for ratio in ratios_II_always:
            ax.plot(z_step_nm*np.arange(Nz), ratio, color=COLOR_II, lw=lwII, alpha=aII, zorder=98)
            ax.scatter(z_step_nm*np.arange(Nz), ratio, color=COLOR_II, s=sII, marker='s', alpha=aII, zorder=99)
        if allcolors:
            ax.scatter([], [], color=COLOR_I_CW, s=sIII, label='II→III→I, CW', alpha=1)
            ax.scatter([], [], color=COLOR_I_CCW, s=sIII, label='II→III→I, CCW', alpha=1)
            for ratio in ratios_II:
                ax.plot(z_step_nm*np.arange(Nz), ratio, color=COLOR_II_III_II, lw=lwIII, alpha=aIII)
                ax.scatter(z_step_nm*np.arange(Nz), ratio, color=COLOR_II_III_II, s=sIII, alpha=aIII)
            for ratio in ratios_I_CW:
                ax.plot(z_step_nm*np.arange(Nz), ratio, color=COLOR_I_CW, lw=lwIII, alpha=aIII)
                ax.scatter(z_step_nm*np.arange(Nz), ratio, color=COLOR_I_CW, s=sIII, alpha=aIII)
            for ratio in ratios_I_CCW:
                ax.plot(z_step_nm*np.arange(Nz), ratio, color=COLOR_I_CCW, lw=lwIII, alpha=aIII)
                ax.scatter(z_step_nm*np.arange(Nz), ratio, color=COLOR_I_CCW, s=sIII, alpha=aIII)
        else:
            for ratio in ratios_III_ever:
                ax.plot(z_step_nm*np.arange(Nz), ratio, color=COLOR_II_III_II, lw=lwIII, alpha=aIII)
                ax.scatter(z_step_nm*np.arange(Nz), ratio, color=COLOR_II_III_II, s=sIII, alpha=aIII)

    ax.set_xlabel("z (nm)", fontsize=8)
    if Enum.endswith('_dw'):
        Enum_label = Enum[:-3]
        Enum_region = 'dw'
    else:
        Enum_label = Enum
        Enum_region = 'total'
    if Edenom is not None:
        if Edenom.endswith('_dw'):
            Edenom_label = Edenom[:-3]
            Edenom_region = 'dw'
        else:
            Edenom_label = Edenom
            Edenom_region = 'total'
        ylabel = rf"$E^{{\mathrm{{{Enum_label}}}}}_{{\mathrm{{{Enum_region}}}}} / E^{{\mathrm{{{Edenom_label}}}}}_{{\mathrm{{{Edenom_region}}}}}$"
    else:
        if y_unit_label is not None:
            unit_label = y_unit_label
        elif scale_exponent is not None and not np.isclose(resolved_y_scale, 1.0):
            unit_label = rf"$10^{{{scale_exponent}}}$ J"
        else:
            unit_label = "J"
        ylabel = rf"$E^{{\mathrm{{{Enum_label}}}}}_{{\mathrm{{{Enum_region}}}}}$ ({unit_label})"
    ax.set_ylabel(ylabel, fontsize=8)
    if legend:
        ax.legend(frameon=True, fontsize=8)

    # PRB-style border
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
    ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.6)

    return


# ============================================================================
# PLOTS FOR MANUSCRIPT FIGURES
# ============================================================================
# ============================================================================
# PLOT: Stripe domain collapse energy evolution
# ============================================================================

# TODO(refactor): Move family selection and aggregation into module-level,
# independently testable helpers.
def plot_stripe_collapse(domains_chron, n_frames=400, simulation_duration=100, mag0=200, use_mag=True,
                        figsize=(3.3, 2.6), dpi=600, xmax=45, max_families=12, skip_domains=None,
                        min_family_frames=50, filter_trivial_families=True):
    """
    Plot energy evolution for stripe domains (parent + included children).
    
    Parameters
    ----------
    domains_chron : dict
        Domain chronology dictionary
    simulation_duration : float
        Duration in ns (default 100)
    mag0 : float
        Initial magnetic field in mT (default 200)
    use_mag : bool
        Use magnetic field for x-axis instead of time (default True)
    figsize : tuple
        Figure size (default (3.3, 2.6))
    dpi : int
        DPI (default 600)
    xmax : float
        Maximum x-axis value (default 45)
    max_families : int
        Maximum number of stripe domain families to plot (default 12)
    skip_domains : list or None
        List of domain indices to skip when selecting stripe domains (default None)
    min_family_frames : int or None
        Skip stripe families with a combined frame span shorter than this value.
        Set to None to disable this filter (default 50)
    filter_trivial_families : bool
        Skip families whose parent is Type-I from the beginning or whose family
        members have no type changes (default True)
    
    Returns
    -------
    fig, ax : matplotlib figure and axes
    """
    # Color and label definitions for energy contributions
    labels = {
        'E_Zeeman': 'Zeeman',
        'E_anis': 'Anis.',
        'E_demag': 'Demag.',
        'E_exch': 'Exch.',
        'E_total': 'Total'
    }
    
    colors = {
        'Zeeman': PRB_COLORS['red'],
        'Anis.': PRB_COLORS['blue'],
        'Demag.': PRB_COLORS['orange'],
        'Exch.': PRB_COLORS['green'],
        'Total': PRB_COLORS['purple'],
    }
    
    markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p', 'H', '*', '+', 'x']  # circle, square, triangle-up, diamond, triangle-down, triangle-left, triangle-right, pentagon, hexagon, star, plus, x
    dx,dy,dz = domains_chron[0].voxel
    dV = dx*dy*dz  # Convert to m^3
    
    # Calculate n_frames from data if not provided
    if n_frames is None:
        max_frame = max((domain.frames[-1] for domain in domains_chron.values()), default=0)
        n_frames = int(max_frame) + 1
    # Initialize skip list if not provided
    if skip_domains is None:
        skip_domains = []

    def _family_members(domain):
        """Return chronology objects belonging to the domain's tracked family."""

        return [domain] + [
            domains_chron[child_idx]
            for child_idx in domain.child_ids
            if child_idx in domains_chron
        ]

    def _has_type_transition(domain):
        """Return whether a domain changes between non-partial-depth types."""

        types = getattr(domain, 'type', [])
        return any(types[i] != types[i - 1] for i in range(1, len(types)))

    def _family_frame_span(family):
        """Return the inclusive absolute-frame span covered by a family."""

        frames = [
            frame
            for member in family
            for frame in getattr(member, 'frames', [])
        ]
        if not frames:
            return 0
        return max(frames) - min(frames) + 1

    def _should_skip_family(domain):
        """Return whether a domain family should be omitted from this plot."""

        family = _family_members(domain)

        if min_family_frames is not None and _family_frame_span(family) < min_family_frames:
            return True

        if filter_trivial_families:
            types = getattr(domain, 'type', [])
            if types and types[0] == 1:
                return True
            if not any(_has_type_transition(member) for member in family):
                return True

        return False
    
    # Find all stripe domains
    stripe_domain_idxs = []
    for domain_idx, domain in domains_chron.items():
        if (
            domain_idx not in skip_domains
            and np.any(domain.is_stripe, where=True)
            and not _should_skip_family(domain)
        ):
            stripe_domain_idxs.append(domain_idx)
    
    # Create figure and axes
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    
    # Plot each stripe domain family
    for plot_family_idx, domain_idx in enumerate(stripe_domain_idxs[:max_families]):
        if plot_family_idx >= max_families:
            break
        
        stripe_domain = domains_chron[domain_idx]
        frames = stripe_domain.frames
        time = (simulation_duration / n_frames) * np.array(frames)  # 400 frames total
        
        if use_mag:
            time = mag0 + time
        
        # Iterate over energy terms
        for e in stripe_domain.energy.keys():
            # Extract energy term label (remove trailing '_dw' or '_core')
            cut_label = 3
            if cut_label is not None:
                e_cut = e[:-cut_label]
            else:
                e_cut = e
            
            # Only plot domain-wall energies (exclude z-profiles and core energies)
            if not e.endswith('_z') and e.endswith('_dw') and not e.endswith('_core'):
                # Skip if label not in labels dict
                if e_cut not in labels:
                    continue
                
                stripe_energy = np.array(stripe_domain.energy[e]) * dV  # Convert to J
                
                # Add children energies to parent (collapse plot)
                for child_idx in stripe_domain.child_ids:
                    child = domains_chron[child_idx]
                    for child_frame_idx, child_frame in enumerate(child.frames):
                        for parent_frame_idx, parent_frame in enumerate(frames):
                            if child_frame == parent_frame:
                                stripe_energy[parent_frame_idx] += child.energy[e][child_frame_idx] * dV
                
                # Plot line
                if plot_family_idx == 0:
                    line, = ax.plot(time, stripe_energy, label=labels[e_cut],
                                   color=colors[labels[e_cut]], linewidth=1.2, alpha=0.7)
                    ax.plot(time[-1], stripe_energy[-1], color=colors[labels[e_cut]],
                           marker=markers[plot_family_idx % len(markers)], markersize=4)
                else:
                    ax.plot(time, stripe_energy, color=colors[labels[e_cut]],
                           linewidth=1.2, alpha=0.7)
                    ax.plot(time[-1], stripe_energy[-1], color=colors[labels[e_cut]],
                           marker=markers[plot_family_idx % len(markers)], markersize=4)
    
    # Axes labels and formatting
    ax.set_ylabel("Domain-wall energy contribution (J)")
    if use_mag:
        ax.set_xlabel("Ext. Magnetic Field (mT)")
        ax.set_xlim(mag0, mag0 + xmax)
    else:
        ax.set_xlabel("Time (ns)")
        ax.set_xlim(0, xmax)
    
    ax.grid(alpha=0.25, linestyle="--")
    
    # Legend
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=6)
    
    fig.tight_layout()
    return fig, ax


# ============================================================================
# PLOT: Domain type and transition histogram with line overlay
# ============================================================================

def plot_transition_histogram(ax, stats, xs, bin_width=5, legend=True, legend_fontsize=7):
    """Plot the transition-event histogram used by the combined count plot."""

    xs = np.asarray(xs, dtype=float)
    counts_hist = [
        stats['tr_stripe_II'], stats['tr_I_III'], stats['tr_II_III'],
        stats['tr_III_I_norot'], stats['tr_III_I_rot'],
        stats['tr_III_II_rot'],
        stats['rotations'],
    ]
    labels_hist = [
        'Stripe → II', 'I → III', 'II → III',
        'III → I', 'III → I, >90° rot.',
        'III → II, >90° rot.', '180° rotation',
    ]
    colors_hist = [
        '#d62728', '#1f77b4', '#ff7f0e', '#2ca02c',
        '#71d671', '#9467bd', '#666666',
    ]
    bins = np.arange(xs[0], xs[-1] + bin_width, bin_width)
    if len(bins) < 2:
        bins = np.array([xs[0], xs[0] + bin_width])
    x_positions = bins[:-1]
    all_binned_counts = [np.histogram(xs, bins=bins, weights=counts)[0] for counts in counts_hist]

    bottom = np.zeros_like(x_positions)
    bar_handles = []
    for binned_counts, color, label in zip(all_binned_counts, colors_hist, labels_hist):
        bars = ax.bar(
            x_positions, binned_counts, bottom=bottom, width=bin_width,
            align='edge', color=color, label=label, edgecolor='black', linewidth=0.5,
        )
        bottom += binned_counts
        bar_handles.append(bars[0])
    if legend:
        ax.legend(
            bar_handles, labels_hist, frameon=False,
            fontsize=legend_fontsize, title="Transition event", title_fontsize=legend_fontsize,
        )
    return bar_handles, labels_hist

def plot_transitions_and_domain_counts(stats, simulation_duration=100, n_frames=None, mag0=200,
                                       use_bz=True, bin_width=5, figsize=(3.3, 2.5), dpi=600):
    """
    Plot stacked transition events + domain type counts on x-axis (Bz or time).
    
    Parameters
    ----------
    stats : dict
        Output from compute_domain_statistics()
    simulation_duration : float
        Duration in ns
    n_frames : int or None
        Number of frames. If None, inferred from stats arrays length
    mag0 : float
        Initial magnetic field (mT) - used if use_bz=True
    use_bz : bool
        Use magnetic field (Bz) for x-axis instead of time
    bin_width : float
        Width of histogram bins
    
    Returns
    -------
    fig, ax : matplotlib figure and axes
    """
    # Get n_frames from stats if not provided
    if n_frames is None:
        n_frames = stats.get('n_frames', len(stats['n_typeI']))
    
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    
    # Create x-axis
    time = (simulation_duration / n_frames) * np.arange(n_frames)
    bz = mag0 + (simulation_duration / n_frames) * np.arange(n_frames)
    xs = bz if use_bz else time
    
    bar_handles, labels_hist = plot_transition_histogram(
        ax, stats, xs, bin_width=bin_width, legend=False,
    )
    
    # Line plot overlay (domain counts)
    effect = withStroke(linewidth=1.5, foreground="white")
    lines = [stats['n_typeII_stripe'], stats['n_typeI'], stats['n_typeII'], stats['n_typeIII']]
    labels_line = ['Stripe', 'Type-I', 'Type-II', 'Type-III']
    line_handles = []
    colors_line = [PRB_COLORS['gray'], COLOR_I_CW, COLOR_II, COLOR_II_III_II]
    
    for counts_arr, color, label in zip(lines, colors_line, labels_line):
        lh, = ax.plot(xs, counts_arr, color=color, linewidth=1.2, path_effects=[effect], label=label, alpha=0.8)
        line_handles.append(lh)
    
    # Labels and formatting
    ax.set_xlabel("Ext. Magnetic Field (mT)" if use_bz else "Time (ns)")
    ax.set_ylabel("Count (domains and transition events)")
    ax.grid(alpha=0.25, linestyle='--')
    ax.set_xlim(left=xs.min(), right=xs.max())
    
    # Legends
    legend1 = ax.legend(line_handles, labels_line, frameon=True, framealpha=0.8, 
                       fancybox=False, title="Domain type", loc="upper left")
    ax.add_artist(legend1)
    ax.legend(bar_handles, labels_hist, frameon=True, framealpha=0.8,
             fancybox=False, title="Transition event", loc="upper right")
    
    return fig, ax


# ============================================================================
# PLOT: Dual-panel - transitions (left) + volume fraction stacked area (right)
# ============================================================================

def plot_transitions_and_volumes(stats, simulation_duration=100, n_frames=None, bin_width=2.5,
                                 figsize=(7, 3), dpi=600):
    """
    Dual-panel plot: left = stacked transitions, right = stacked volume fractions.
    
    Parameters
    ----------
    stats : dict
        Output from compute_domain_statistics()
    simulation_duration : float
        Duration in ns
    n_frames : int or None
        Number of frames. If None, inferred from stats arrays length
    bin_width : float
        Bin width for histograms
    
    Returns
    -------
    fig, (ax_left, ax_right) : matplotlib figure and axes pair
    """
    # Get n_frames from stats if not provided
    if n_frames is None:
        n_frames = stats.get('n_frames', len(stats['n_typeI']))
    
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=figsize, dpi=dpi,
                                             gridspec_kw={'width_ratios': [1, 1]})
    
    time = (simulation_duration / n_frames) * np.arange(n_frames)
    
    # ===== LEFT PANEL: Transitions =====
    counts_hist = [
        stats['tr_stripe_II'], stats['tr_I_III'], stats['tr_II_III'],
        stats['tr_III_I_norot'], stats['tr_III_I_rot'],
        stats['tr_III_II_norot'], stats['tr_III_II_rot']
    ]
    labels_hist = ['Stripe → II', 'I → III', 'II → III', 'III → I', 'III → I, rot.',
                   'III → II', 'III → II, rot.']
    colors_hist = [
        PRB_COLORS['red'], PRB_COLORS['blue'], PRB_COLORS['orange'],
        PRB_COLORS['green'], PRB_COLORS['sky'], PRB_COLORS['purple'],
        PRB_COLORS['yellow'],
    ]
    
    bins = np.arange(time[0], time[-1] + bin_width, bin_width)
    x_positions = bins[:-1]
    all_binned_counts = [np.histogram(time, bins=bins, weights=c)[0] for c in counts_hist]
    
    # Stacked bars
    bottom = np.zeros_like(x_positions)
    bar_handles = []
    for binned_counts, color, label in zip(all_binned_counts, colors_hist, labels_hist):
        bars = ax_left.bar(x_positions, binned_counts, bottom=bottom, width=bin_width,
                           align='edge', color=color, label=label, edgecolor='black', linewidth=0.5)
        bottom += binned_counts
        bar_handles.append(bars[0])
    
    # Domain type lines
    effect = withStroke(linewidth=1.5, foreground="white")
    lines = [stats['n_typeII_stripe'], stats['n_typeI'], stats['n_typeII'], stats['n_typeIII']]
    labels_line = ['Stripe', 'Type-I', 'Type-II', 'Type-III']
    line_handles = []
    colors_line = [PRB_COLORS['gray'], COLOR_I_CW, COLOR_II, COLOR_II_III_II]
    
    for counts_arr, color, label in zip(lines, colors_line, labels_line):
        lh, = ax_left.plot(time, counts_arr, color=color, linewidth=1.2, path_effects=[effect],
                           label=label, alpha=0.6)
        line_handles.append(lh)
    
    ax_left.set_xlabel("Time (ns)")
    ax_left.set_ylabel("Count (domains and transition events)")
    ax_left.grid(alpha=0.25, linestyle='--')
    ax_left.set_xlim(left=time.min(), right=time.max())
    
    legend1 = ax_left.legend(line_handles, labels_line, frameon=True, framealpha=0.8,
                             fancybox=False, title="Domain type", loc="center left")
    ax_left.add_artist(legend1)
    ax_left.legend(bar_handles, labels_hist, frameon=True, framealpha=0.8,
                  fancybox=False, title="Transition event", loc="center right")
    
    # ===== RIGHT PANEL: Volume fractions (stacked area) =====
    total_vol = stats['total_vol']
    vs = [
        100 * stats['v_typeII_stripe'] / total_vol,
        100 * stats['v_typeI'] / total_vol,
        100 * stats['v_typeII'] / total_vol,
        100 * stats['v_typeIII'] / total_vol
    ]
    
    colors_area = [PRB_COLORS['gray'], COLOR_I_CW, COLOR_II, COLOR_II_III_II]
    polys = ax_right.stackplot(time, vs, labels=['Stripe', 'Type-I', 'Type-II', 'Type-III'],
                               colors=colors_area, alpha=1)
    for poly in polys:
        poly.set_edgecolor('black')
        poly.set_linewidth(0.3)
    
    ax_right.set_xlim(0, simulation_duration * ((n_frames - 1) / n_frames))
    ax_right.set_ylim(0, 20)
    ax_right.set_xlabel("Time (ns)")
    ax_right.set_ylabel("Volume fraction (%)")
    ax_right.grid(alpha=0.25, linestyle='--')
    ax_right.legend(frameon=True, framealpha=0.8, fancybox=False, title="Domain type", loc="upper right")
    
    # Panel labels
    ax_left.text(0.02, 0.95, "(a)", transform=ax_left.transAxes, fontsize=8, fontweight="bold", va="top", ha="left")
    ax_right.text(0.02, 0.95, "(b)", transform=ax_right.transAxes, fontsize=8, fontweight="bold", va="top", ha="left")
    
    fig.tight_layout()
    return fig, (ax_left, ax_right)


# ============================================================================
# PLOT: Energy heatmap - modular functions
# ============================================================================

def _shift_label_away_from_rows(y_center, lower, upper, occupied_rows, min_gap=1.2):
    """Move a category label inside its band if it overlaps highlighted rows."""
    if not occupied_rows:
        return y_center

    occupied = [row + 0.5 for row in occupied_rows if row is not None and lower <= row + 0.5 <= upper]
    if not occupied:
        return y_center

    def overlaps(y):
        """Return whether a proposed label position overlaps an occupied row."""

        return any(abs(y - row_y) < min_gap for row_y in occupied)

    if not overlaps(y_center):
        return y_center

    pad = min(0.5, max((upper - lower) * 0.1, 0.0))
    y_min = lower + pad
    y_max = upper - pad

    for offset in (min_gap, -min_gap, 2 * min_gap, -2 * min_gap, 3 * min_gap, -3 * min_gap):
        candidate = y_center + offset
        if y_min <= candidate <= y_max and not overlaps(candidate):
            return candidate

    return y_center

def _chirality_ratio_from_gamma_frame(gamma_frame, use_helicity=False):
    """Compute the point-weighted chirality ratio from full per-layer gamma arrays."""
    if isinstance(gamma_frame, (int, float, np.number)):
        raise ValueError(
            "Initial chirality ratio requires full per-point gamma arrays, "
            "but this chronology only has scalar gamma summaries."
        )

    total = 0.0
    count = 0
    scalar_summary_count = 0
    for layer_gamma in gamma_frame:
        arr = np.asarray(layer_gamma)
        if arr.size == 0:
            continue

        if arr.ndim == 0:
            scalar_summary_count += 1
            continue

        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            continue

        if use_helicity:
            total += np.sum(finite)
        else:
            total += np.sum(finite > 0)
        count += finite.size

    if count == 0:
        if scalar_summary_count:
            raise ValueError(
                "Initial chirality ratio requires full per-point gamma arrays, "
                "but this chronology only has scalar gamma summaries. "
                "Use the non-optimized chronology file or save chirality ratios during optimization."
            )
        return np.nan

    return total / count

def _mean_gamma_frame(gamma_frame):
    """Mean gamma for array-per-layer or scalar-per-layer gamma frames."""
    if isinstance(gamma_frame, (int, float, np.number)):
        return float(gamma_frame)

    means = []
    for layer_gamma in gamma_frame:
        arr = np.asarray(layer_gamma)
        if arr.size == 0:
            continue
        finite = arr[np.isfinite(arr)]
        if finite.size:
            means.append(np.mean(finite))

    return np.mean(means) if means else np.nan

def plot_energy_heatmap(domains_chron, stats, contributions=None, 
                        simulation_duration=None, n_frames=None, figsize=(7, 6), dpi=600,
                        x_ticks=None):
    """
    Plot energy evolution as heatmap for all domains grouped by category.
    
    Parameters
    ----------
    domains_chron : dict
        Domain chronology dictionary
    stats : dict
        Output from compute_domain_statistics(). Used to extract domain categories
        and infer n_frames if not provided.
    contributions : list or None
        Energy terms to plot ['E_total', 'E_Zeeman', 'E_anis', 'E_demag', 'E_exch']
        Can also include suffixes like 'E_total_dw'.
    simulation_duration : float or None
        Total simulation duration in ns. If None, defaults to 100 ns.
    n_frames : int or None
        Total number of frames. If None, inferred from stats.
    x_ticks : array-like or None
        Optional tick values for x-axis. If provided, overrides auto-generated ticks.
    
    Returns
    -------
    fig, axes, cax : Figure, axes array, and colorbar axis
    """
    # Infer n_frames from stats if not provided
    if n_frames is None:
        n_frames = stats.get('n_frames', 400)
    if simulation_duration is None:
        simulation_duration = 100
    
    if contributions is None:
        contributions = ['E_total', 'E_Zeeman', 'E_anis', 'E_demag', 'E_exch']
    
    # Determine ylabel based on presence of _dw suffix
    has_dw = any('_dw' in c for c in contributions)
    ylabel = 'DW energy contribution (J)' if has_dw else 'Total energy contribution (J)'
    
    # Extract categories from stats (Type-I-only domains intentionally excluded)
    categories = {
        'II': stats.get('idx_II', []),
        'II→III→I (CW)': stats.get('idx_II_III_I_CW', []),
        'II→III→I (CCW)': stats.get('idx_II_III_I_CCW', []),
        'II→III→II': stats.get('idx_II_III_II', []),
    }
    # Remove empty categories
    categories = {k: v for k, v in categories.items() if v}
    
    n_cols = len(contributions)
    
    # Sort domains by category then appearance
    sorted_indices = []
    category_bounds = []
    cat_names = []
    for cat, inds in categories.items():
        inds_sorted = sorted(inds, key=lambda i: domains_chron[i].frames[0] if i in domains_chron else 10**9)
        sorted_indices.extend(inds_sorted)
        category_bounds.append(len(sorted_indices))
        cat_names.append(cat)
    
    n_domains = len(sorted_indices)
    
    # Find time frame bounds
    min_frame, max_frame = 10**9, -1
    for d_idx in sorted_indices:
        if d_idx in domains_chron:
            dom = domains_chron[d_idx]
            min_frame = min(min_frame, dom.frames[0])
            max_frame = max(max_frame, dom.frames[-1])
    
    if min_frame == 10**9:
        raise RuntimeError("No domain frames found")
    
    frame_to_time = simulation_duration / n_frames  # ns per frame
    n_timecols = max_frame - min_frame + 1
    
    # Build energy matrices (NaN for missing)
    energy_data = {}
    for contrib in contributions:
        energy_data[contrib] = np.full((n_domains, n_timecols), np.nan)
    
    for row, d_idx in enumerate(sorted_indices):
        if d_idx not in domains_chron:
            continue
        dom = domains_chron[d_idx]
        shifted = [f - min_frame for f in dom.frames]
        for contrib in contributions:
            if contrib in dom.energy:
                vals = np.array(dom.energy[contrib])
                energy_data[contrib][row, shifted] = vals
    
    # Global color scaling
    all_vals = np.concatenate([energy_data[c].ravel() for c in contributions])
    all_vals = all_vals[~np.isnan(all_vals)]
    vmin, vmax = all_vals.min(), all_vals.max()
    
    # Create figure with GridSpec: row 0 = heatmaps, row 1 = colorbar
    fig = plt.figure(figsize=figsize, dpi=dpi, constrained_layout=True)
    gs = GridSpec(2, n_cols, figure=fig,
                  height_ratios=[1, 0.06],
                  hspace=0.06, wspace=0.04)
    fig.set_constrained_layout_pads(w_pad=0.01, h_pad=0.01, wspace=0.02, hspace=0.02)
    axes = np.array([[fig.add_subplot(gs[0, col]) for col in range(n_cols)]])
    cax = fig.add_subplot(gs[1, :])
    
    cmap = plt.cm.magma.copy()
    cmap.set_bad(color="lightgray")
    
    min_time = min_frame * frame_to_time
    max_time = (max_frame + 1) * frame_to_time
    axis_min_time, axis_max_time, default_x_ticks = _build_time_axis(min_time, max_time)
    if x_ticks is None:
        x_ticks = default_x_ticks
    else:
        x_ticks = np.asarray(x_ticks, dtype=float)
    
    # Plot heatmaps
    im = None
    for col, contrib in enumerate(contributions):
        ax = axes[0, col]
        im = ax.imshow(energy_data[contrib], aspect='auto', interpolation='none',
                       cmap=cmap, vmin=vmin, vmax=vmax, origin='lower',
                       extent=[min_time, max_time, 0, n_domains])
        ax.set_xlim(axis_min_time, axis_max_time)
        ax.set_title(CONTRIBUTION_LABEL_MAP.get(contrib, contrib), fontsize=8)
        ax.set_yticks([])
        
        if col == 0:
            ax.set_ylabel("Domains", fontsize=8)
        
        # Category separators
        prev = 0
        for bound, cname in zip(category_bounds, cat_names):
            ax.axhline(bound, color='white', linestyle='--', lw=0.6, alpha=0.9)
            if col == 0:
                y_center = (prev + bound) / 2.0
                trans = blended_transform_factory(ax.transAxes, ax.transData)
                ax.text(0.98, y_center, cname, transform=trans, ha='right', va='center',
                       fontsize=7, color='black', bbox=dict(facecolor='white', alpha=0.8, pad=2, lw=0))
            prev = bound
        
        ax.set_xticks(x_ticks)
        ax.set_xticklabels([f"{t:.0f}" for t in x_ticks], fontsize=7)
        ax.set_xlabel("Time (ns)", fontsize=8)
        ax.tick_params(labelsize=7)
    
    cbar = fig.colorbar(im, cax=cax, orientation='horizontal')
    cbar.set_label(ylabel, fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    
    return fig, axes, cax

def plot_energy_representatives(domains_chron, rep_indices, contributions=None,
                               stats=None, simulation_duration=None, n_frames=None,
                               figsize=(7, 3), dpi=600, x_ticks=None):
    """
    Plot energy evolution for representative domains.
    
    Parameters
    ----------
    domains_chron : dict
        Domain chronology dictionary
    rep_indices : list
        Representative domain IDs to plot
    contributions : list or None
        Energy terms to plot. Can also include suffixes like 'E_total_dw'.
    simulation_duration : float or None
        Total simulation duration in ns. If None, defaults to 100 ns.
    n_frames : int or None
        Total number of frames. If None, inferred from max domain frame.
    x_ticks : array-like or None
        Optional tick values for x-axis. If provided, overrides auto-generated ticks.
    
    Returns
    -------
    fig, axes : Figure and axes array
    """
    if contributions is None:
        contributions = ['E_total', 'E_Zeeman', 'E_anis', 'E_demag', 'E_exch']

    # Exclude Type-I-only domains from representative curves
    rep_indices = [
        d_idx for d_idx in rep_indices
        if d_idx in domains_chron and not all(t == 1 for t in domains_chron[d_idx].type)
    ]
    if len(rep_indices) == 0:
        raise RuntimeError("No non-Type-I representative domains to plot")
    
    # Determine ylabel based on presence of _dw suffix
    has_dw = any('_dw' in c for c in contributions)
    ylabel = 'DW energy contribution (J)' if has_dw else 'Total energy contribution (J)'
    
    n_cols = len(contributions)
    
    # Infer n_frames with priority matching heatmap functions
    if n_frames is None:
        if stats is not None and 'n_frames' in stats:
            n_frames = stats['n_frames']
        else:
            max_frame = -1
            for d_idx in rep_indices:
                if d_idx in domains_chron:
                    max_frame = max(max_frame, domains_chron[d_idx].frames[-1])
            n_frames = max_frame + 1 if max_frame >= 0 else 400
    if simulation_duration is None:
        simulation_duration = 100
    
    # Find time bounds
    min_frame, max_frame = 10**9, -1
    for d_idx in rep_indices:
        if d_idx in domains_chron:
            dom = domains_chron[d_idx]
            min_frame = min(min_frame, dom.frames[0])
            max_frame = max(max_frame, dom.frames[-1])
    
    frame_to_time = simulation_duration / n_frames
    min_time = min_frame * frame_to_time
    max_time = (max_frame + 1) * frame_to_time
    axis_min_time, axis_max_time, default_x_ticks = _build_time_axis(min_time, max_time)
    if x_ticks is None:
        x_ticks = default_x_ticks
    else:
        x_ticks = np.asarray(x_ticks, dtype=float)
    
    fig, axes = plt.subplots(1, n_cols, figsize=figsize, sharex='col', sharey='row',
                            constrained_layout=True, dpi=dpi)
    
    if n_cols == 1:
        axes = axes.reshape(1, 1)
    else:
        axes = axes.reshape(1, n_cols)
    
    # Build domain-ID → (color, type_label) lookup from stats categories
    id_to_type = {}
    if stats is not None:
        _type_cats = [
            ('II',        stats.get('idx_II', [])),
            ('II→III→II',      stats.get('idx_II_III_II', [])),
            ('II→III→I (CW)',  stats.get('idx_II_III_I_CW', [])),
            ('II→III→I (CCW)', stats.get('idx_II_III_I_CCW', [])),
        ]
        for type_label, ids in _type_cats:
            color = TYPE_COLOR_MAP.get(type_label, 'gray')
            for d_idx in ids:
                id_to_type[d_idx] = (color, type_label)
    
    # Fallback: classify any rep domain not found in stats directly from domain.type
    for d_idx in rep_indices:
        if d_idx in id_to_type or d_idx not in domains_chron:
            continue
        dom_types = _normal_types(domains_chron[d_idx])
        final_idx = _final_normal_index(domains_chron[d_idx])
        if not dom_types or final_idx is None:
            continue
        if all(t == 2 for t in dom_types):
            type_label = 'II'
        elif all(t in (2, 3) for t in dom_types):
            type_label = 'II→III→II'
        elif dom_types[-1] == 1 and 3 in dom_types:
            try:
                gammas = [np.mean(z) for z in domains_chron[d_idx].gamma[final_idx]
                          if z is not None and np.asarray(z).size > 0]
                type_label = 'II→III→I (CW)' if np.mean(gammas) < 0 else 'II→III→I (CCW)'
            except (TypeError, AttributeError):
                type_label = 'II→III→I (CCW)'
        else:
            continue
        id_to_type[d_idx] = (TYPE_COLOR_MAP.get(type_label, 'gray'), type_label)

    for col, contrib in enumerate(contributions):
        ax = axes[0, col]
        ax.axhline(0, color='0.6', linestyle='-', linewidth=0.8)
        ax.set_axisbelow(True)
        ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.6)
        ax.set_title(CONTRIBUTION_LABEL_MAP.get(contrib, contrib), fontsize=8)
        
        legend_handles = {}
        for dom_id in rep_indices:
            if dom_id not in domains_chron:
                continue
            dom = domains_chron[dom_id]
            times = np.array(dom.frames) * frame_to_time
            color, type_label = id_to_type.get(dom_id, ('gray', f"ID {dom_id}"))
            if contrib in dom.energy:
                yvals = np.array(dom.energy[contrib])
                line, = ax.plot(times, yvals, lw=1.0, color=color, label=type_label)
                if type_label not in legend_handles:
                    legend_handles[type_label] = line
        
        ax.set_xlim(axis_min_time, axis_max_time)
        ax.set_xticks(x_ticks)
        ax.set_xticklabels([f"{t:.0f}" for t in x_ticks], fontsize=7)
        ax.set_xlabel("Time (ns)", fontsize=8)
        if col == 0:
            ax.set_ylabel(ylabel, fontsize=8)
        ax.tick_params(labelsize=7)
        
        if col == 0 and legend_handles:
            ax.legend(handles=list(legend_handles.values()),
                      labels=list(legend_handles.keys()),
                      frameon=False, fontsize=7, loc='upper right')
    
    return fig, axes

# TODO(refactor): Reuse shared energy-matrix preparation and separate the two
# panel renderers from figure composition.
def plot_energy_heatmap_with_representatives(domains_chron, stats, rep_indices=None,
                                            contributions=None, simulation_duration=None,
                                            n_frames=None, figsize=(7, 6), dpi=600,
                                            x_ticks=None):
    """
    Plot energy evolution as representative curves (top) + heatmap (bottom).
    Combines plot_energy_heatmap() and plot_energy_representatives().
    
    Parameters
    ----------
    domains_chron : dict
        Domain chronology dictionary
    stats : dict
        Output from compute_domain_statistics(). Used to extract domain categories
        and infer n_frames if not provided.
    rep_indices : list or None
        Representative domain IDs to highlight (will draw bounding rects)
    contributions : list or None
        Energy terms to plot. Can also include suffixes like 'E_total_dw'.
    simulation_duration : float or None
        Total simulation duration in ns. If None, defaults to 100 ns.
    n_frames : int or None
        Total number of frames. If None, inferred from stats.
    x_ticks : array-like or None
        Optional tick values for x-axis. If provided, overrides auto-generated ticks.
    
    Returns
    -------
    fig, axes, cax : Figure, array of axes (2 rows × n_contrib), and colorbar axis
    """
    if rep_indices is None:
        rep_indices = []
    else:
        # Exclude Type-I-only domains from representative curves
        rep_indices = [
            d_idx for d_idx in rep_indices
            if d_idx in domains_chron and not all(t == 1 for t in domains_chron[d_idx].type)
        ]
    
    # Infer n_frames from stats if not provided
    if n_frames is None:
        n_frames = stats.get('n_frames', 400)
    if simulation_duration is None:
        simulation_duration = 100
    
    if contributions is None:
        contributions = ['E_total', 'E_Zeeman', 'E_anis', 'E_demag', 'E_exch']
    
    # Determine ylabel based on presence of _dw suffix
    has_dw = any('_dw' in c for c in contributions)
    ylabel = 'DW energy contribution (J)' if has_dw else 'Total energy contribution (J)'
    
    # Extract categories from stats (Type-I-only domains intentionally excluded)
    categories = {
        'II': stats.get('idx_II', []),
        'II→III→I (CW)': stats.get('idx_II_III_I_CW', []),
        'II→III→I (CCW)': stats.get('idx_II_III_I_CCW', []),
        'II→III→II': stats.get('idx_II_III_II', []),
    }
    # Remove empty categories
    categories = {k: v for k, v in categories.items() if v}
    
    n_cols = len(contributions)
    
    # Sort domains by category then appearance
    sorted_indices = []
    category_bounds = []
    cat_names = []
    for cat, inds in categories.items():
        inds_sorted = sorted(inds, key=lambda i: domains_chron[i].frames[0] if i in domains_chron else 10**9)
        sorted_indices.extend(inds_sorted)
        category_bounds.append(len(sorted_indices))
        cat_names.append(cat)
    
    n_domains = len(sorted_indices)
    
    # Find time frame bounds
    min_frame, max_frame = 10**9, -1
    rep_row = {rep: None for rep in rep_indices}
    for row, d_idx in enumerate(sorted_indices):
        if d_idx in rep_row:
            rep_row[d_idx] = row
        if d_idx in domains_chron:
            dom = domains_chron[d_idx]
            min_frame = min(min_frame, dom.frames[0])
            max_frame = max(max_frame, dom.frames[-1])
    
    if min_frame == 10**9:
        raise RuntimeError("No domain frames found")
    
    frame_to_time = simulation_duration / n_frames  # ns per frame
    n_timecols = max_frame - min_frame + 1
    
    # Build energy matrices (NaN for missing)
    energy_data = {}
    for contrib in contributions:
        energy_data[contrib] = np.full((n_domains, n_timecols), np.nan)
    
    for row, d_idx in enumerate(sorted_indices):
        if d_idx not in domains_chron:
            continue
        dom = domains_chron[d_idx]
        shifted = [f - min_frame for f in dom.frames]
        for contrib in contributions:
            if contrib in dom.energy:
                vals = np.array(dom.energy[contrib])
                energy_data[contrib][row, shifted] = vals
    
    # Global color scaling
    all_vals = np.concatenate([energy_data[c].ravel() for c in contributions])
    all_vals = all_vals[~np.isnan(all_vals)]
    vmin, vmax = all_vals.min(), all_vals.max()
    
    # Create figure with GridSpec: row 0 = rep curves, row 1 = heatmaps, row 2 = colorbar
    fig = plt.figure(figsize=figsize, dpi=dpi, constrained_layout=True)
    gs = GridSpec(3, n_cols, figure=fig, 
                  height_ratios=[1, 1, 0.06],
                  hspace=0.06, wspace=0.04)
    fig.set_constrained_layout_pads(w_pad=0.01, h_pad=0.01, wspace=0.02, hspace=0.02)
    axes = np.empty((2, n_cols), dtype=object)

    # Row 0 (shared y)
    axes[0, 0] = fig.add_subplot(gs[0, 0])
    for col in range(1, n_cols):
        axes[0, col] = fig.add_subplot(gs[0, col], sharey=axes[0, 0])
    for col in range(1, n_cols):
        axes[0, col].tick_params(labelleft=False)

    # Row 1 (no sharing needed)
    for col in range(n_cols):
        axes[1, col] = fig.add_subplot(gs[1, col])

    cax = fig.add_subplot(gs[2, :])
    
    cmap = plt.cm.magma.copy()
    cmap.set_bad(color="lightgray")
    
    min_time = min_frame * frame_to_time
    max_time = (max_frame + 1) * frame_to_time
    axis_min_time, axis_max_time, default_x_ticks = _build_time_axis(min_time, max_time)
    if x_ticks is None:
        x_ticks = default_x_ticks
    else:
        x_ticks = np.asarray(x_ticks, dtype=float)
    
    # Bottom row: heatmaps
    im = None
    for col, contrib in enumerate(contributions):
        ax = axes[1, col]
        im = ax.imshow(energy_data[contrib], aspect='auto', interpolation='none',
                       cmap=cmap, vmin=vmin, vmax=vmax, origin='lower',
                       extent=[min_time, max_time, 0, n_domains])
        ax.set_xlim(axis_min_time, axis_max_time)
        ax.set_yticks([])
        ax.set_xticks(x_ticks)
        ax.set_xticklabels([f"{t:.0f}" for t in x_ticks], fontsize=7)
        ax.set_xlabel("Time (ns)", fontsize=8)
        ax.tick_params(labelsize=7)
        
        if col == 0:
            ax.set_ylabel("Domains", fontsize=8)
        
        # Category separators
        prev = 0
        occupied_rep_rows = [row for row in rep_row.values() if row is not None]
        for bound, cname in zip(category_bounds, cat_names):
            ax.axhline(bound, color='white', linestyle='--', lw=0.6, alpha=0.9)
            if col == 0:
                y_center = (prev + bound) / 2.0
                y_center = _shift_label_away_from_rows(y_center, prev, bound, occupied_rep_rows)
                trans = blended_transform_factory(ax.transAxes, ax.transData)
                ax.text(0.98, y_center, cname, transform=trans, ha='right', va='center',
                       fontsize=7, color='black', bbox=dict(facecolor='white', alpha=0.8, pad=2, lw=0))
            prev = bound
    
    # Build domain-ID → (color, type_label) lookup from categories already assembled
    id_to_type = {}
    for type_label, ids in categories.items():
        color = TYPE_COLOR_MAP.get(type_label, 'gray')
        for d_idx in ids:
            id_to_type[d_idx] = (color, type_label)

    # Fallback: classify any rep domain not found in categories directly from domain.type
    for d_idx in rep_indices:
        if d_idx in id_to_type or d_idx not in domains_chron:
            continue
        dom_types = _normal_types(domains_chron[d_idx])
        final_idx = _final_normal_index(domains_chron[d_idx])
        if not dom_types or final_idx is None:
            continue
        if all(t == 2 for t in dom_types):
            type_label = 'II'
        elif all(t in (2, 3) for t in dom_types):
            type_label = 'II→III→II'
        elif dom_types[-1] == 1 and 3 in dom_types:
            try:
                gammas = [np.mean(z) for z in domains_chron[d_idx].gamma[final_idx]
                          if z is not None and np.asarray(z).size > 0]
                type_label = 'II→III→I (CW)' if np.mean(gammas) < 0 else 'II→III→I (CCW)'
            except (TypeError, AttributeError):
                type_label = 'II→III→I (CCW)'
        else:
            continue
        id_to_type[d_idx] = (TYPE_COLOR_MAP.get(type_label, 'gray'), type_label)

    # Top row: representative curves
    for col, contrib in enumerate(contributions):
        ax = axes[0, col]
        ax.axhline(0, color='0.6', linestyle='-', linewidth=0.8)
        ax.set_axisbelow(True)
        ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.6)
        ax.set_title(CONTRIBUTION_LABEL_MAP.get(contrib, contrib), fontsize=8)
        
        legend_handles = {}
        for dom_id in rep_indices:
            if dom_id not in domains_chron:
                continue
            dom = domains_chron[dom_id]
            times = np.array(dom.frames) * frame_to_time
            color, type_label = id_to_type.get(dom_id, ('gray', f"ID {dom_id}"))
            if contrib in dom.energy:
                yvals = np.array(dom.energy[contrib])
                line, = ax.plot(times, yvals, lw=1.0, color=color, label=type_label)
                if type_label not in legend_handles:
                    legend_handles[type_label] = line
                
                # Rectangle on heatmap
                if rep_row[dom_id] is not None:
                    rect = patches.Rectangle((frame_to_time * dom.frames[0], rep_row[dom_id]),
                                            frame_to_time * (dom.frames[-1] - dom.frames[0] + 1), 1,
                                            linewidth=0.5, edgecolor=color, facecolor='none')
                    axes[1, col].add_patch(rect)
        
        ax.set_xlim(axis_min_time, axis_max_time)
        ax.set_xticks(x_ticks)
        ax.set_xticklabels([])
        if col == 0:
            ax.set_ylabel(ylabel, fontsize=8)
        ax.tick_params(labelsize=7)
        
        if col == 0 and legend_handles:
            ax.legend(handles=list(legend_handles.values()),
                      labels=list(legend_handles.keys()),
                      frameon=False, fontsize=7, loc='upper right')
    
    cbar = fig.colorbar(im, cax=cax, orientation='horizontal')
    cbar.set_label(ylabel, fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    
    return fig, axes, cax


# ============================================================================
# PLOT: Chirality Analysis
# ============================================================================

def plot_typeI_initial_chirality_ratio(domains, use_helicity=False, bins=np.linspace(0.33, 0.67, 20)):
    """
    Plot separate histograms of the initial BL orientation for Type-I domains.

    Categories:
    1) Ends as Type-I with gamma < 0 (blue, CW)
    2) Ends as Type-I with gamma > 0 (red, CCW)
    
    Parameters
    ----------
    ax : matplotlib.axes.Axes or None
        Axes to plot on (if None, creates new figure)
    domains : dict
        Domain chronology dictionary
    use_helicity : bool
        If True, use helicity instead of chirality ratio
    bins : array-like
        Histogram bins
    
    Returns
    -------
    fig, ax : Figure and axes (if input ax was None)
    """
    ratio_I_neg = []
    ratio_I_pos = []

    if use_helicity:
        bins = np.linspace(-np.pi/4, np.pi/4, 21)

    for domain in domains.values():
        # Skip domains that never become Type III
        if 3 not in domain.type:
            continue

        final_idx = _final_normal_index(domain)
        if final_idx is None or domain.type[final_idx] != 1:
            continue

        try:
            chirality_ratio = _chirality_ratio_from_gamma_frame(domain.gamma[0], use_helicity=use_helicity)
            final_gamma = _mean_gamma_frame(domain.gamma[final_idx])
        except (AttributeError, IndexError, TypeError):
            continue

        if np.isnan(chirality_ratio) or np.isnan(final_gamma):
            continue

        if final_gamma < 0:
            ratio_I_neg.append(chirality_ratio)
        else:
            ratio_I_pos.append(chirality_ratio)

    # Convert to numpy arrays
    ratio_I_neg = np.array(ratio_I_neg)
    ratio_I_pos = np.array(ratio_I_pos)

    # ---- PRB-style figure aesthetics ----
    fig, ax = plt.subplots(1, 1, figsize=(3.3, 3), dpi=600)

    hist_data = [
        (ratio_I_neg, 'Type-I, CW', COLOR_I_CW),
        (ratio_I_pos, 'Type-I, CCW', COLOR_I_CCW),
    ]

    for (data, label, color) in hist_data:
        ax.hist(data, bins=bins, color=color, alpha=1, label=label)

    ax.axvline(x=0.5, color='0.6', linestyle='-', linewidth=0.8)  # even-split line at x=0.5
    ax.set_ylabel("Count")
    #ax.set_title("Final Chirality vs. Initial Chirality Ratio", fontsize=9, pad=2)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)

    if use_helicity:
        ax.set_xlabel("Initial DW Helicity (rad)")
        ax.set_xticks(np.linspace(-np.pi/4, np.pi/4, 7, True))
    else:
        ax.set_xlabel("Initial DW Chirality Ratio")
        ax.set_xticks(np.linspace(0.4, 0.6, 5, True))

    ax.legend();

    return fig, ax

def plot_typeII_initial_chirality_ratio(domains, bins=np.linspace(0.33, 0.67, 21), figsize=(3.3, 3), dpi=600):
    """
    Plot histogram of initial chirality ratio for Type-II domains that transition III.
    
    Parameters
    ----------
    domains : dict
        Domain chronology dictionary
    bins : array-like
        Histogram bins
    figsize : tuple
        Figure size
    dpi : int
        Figure DPI
    
    Returns
    -------
    fig, ax : Figure and axes
    """
    ratio_II = []

    for domain in domains.values():
        # Filter: final type must be Type-II
        final_idx = _final_normal_index(domain)
        if final_idx is None or domain.type[final_idx] != 2:
            continue

        # Filter: must have gone through Type-III
        if 3 not in domain.type:
            continue

        # Filter: skip domains starting at frame 0
        if domain.frames[0] == 0:
            continue

        # Compute initial chirality ratio
        try:
            chirality_ratio = _chirality_ratio_from_gamma_frame(domain.gamma[0])
            if np.isnan(chirality_ratio):
                continue
            ratio_II.append(chirality_ratio)
        except (AttributeError, IndexError, TypeError):
            continue

    ratio_II = np.array(ratio_II)

    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=figsize, dpi=dpi)

    if len(ratio_II) > 0:
        ax.hist(ratio_II, bins=bins, color=COLOR_II, alpha=1, label='Type-II')
    ax.axvline(x=0.5, color='0.6', linestyle='-', linewidth=0.8)  # even-split line
    ax.set_ylabel("Count", fontsize=9)
    ax.set_title("Type-II Initial Chirality Ratio", fontsize=9, pad=2)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)

    ax.set_xlabel("Initial Chirality Ratio", fontsize=10)
    ax.set_xticks(np.linspace(0.4, 0.6, 5, True))

    ax.legend()
    plt.tight_layout()
    return fig, ax


# ============================================================================
# PLOT: Surface Charge Analysis
# ============================================================================

# TODO(refactor): Separate frame selection and charge aggregation from plotting.
def plot_surface_charge(domains, frame_offset=0, transition=0, ratio=True, dw=False,
                       collapse_method='max', skipII=False, msat=4e5, filter_fn=None):
    """
    Plot the surface charge distribution at specified frames for all domains.
    
    Parameters
    ----------
    domains : dict
        Domain chronology dictionary
    frame_offset : int
        Frame offset to use
    transition : int
        Transition type: 0=none, 1=II→III, 2=III→other
    ratio : bool
        If True, plot ratio. If False, plot both bottom and top charges
    dw : bool
        If True, use domain wall sigma. If False, use surface magnetization method
    collapse_method : str
        How to collapse z-dimension: 'abs', 'min', 'max', 'sum', 'avg'
    skipII : bool
        If True, skip domains that stay Type-II
    msat : float
        Saturation magnetization value
    filter_fn : callable or None
        Optional filter function: filter_fn(domain, frame_offset, skipII) → bool (True to skip)
    
    Returns
    -------
    fig : matplotlib.figure.Figure
        Created figure
    """
    # Import seaborn if available
    try:
        import seaborn as sns
    except ImportError:
        print("Warning: seaborn not available, using matplotlib only")
        sns = None
    
    # Storage for helicity profiles
    sigma0_II = []
    sigma0_II_always = []
    sigma0_I_CW = []
    sigma0_I_CCW = []

    sigma1_II = []
    sigma1_II_always = []
    sigma1_I_CW = []
    sigma1_I_CCW = []

    ratio_II = []
    ratio_II_always = []
    ratio_I_CW = []
    ratio_I_CCW = []

    for key, domain in domains.items():
        # Apply filter 
        if filter_fn is not None:
            if filter_fn(domain, frame_offset, skipII):
                continue
        else:
            # Use default filter
            if filter_domains(domain, frame_offset, skipII):
                continue
        
        # Skip specific domains
        if key in [30, 59]:
            continue

        Nz = domain.shape[2]
        final_idx = _final_normal_index(domain)
        if final_idx is None:
            continue
        final_type = domain.type[final_idx]

        # Determine frame of transition
        local_offset = frame_offset
        if transition == 1:
            # Find II→III transition
            local_offset = next((i for i in range(len(domain.type)-1) 
                                if domain.type[i] == 2 and domain.type[i+1] == 3), frame_offset)
        if transition == 2:
            # Find III→other transition
            local_offset = next((i for i in range(len(domain.type)-1) 
                                if domain.type[i] == 3 and domain.type[i+1] != 3), frame_offset)

        # Extract surface charge values
        if dw:
            sigma0 = getattr(domain, 'sigma0_dw')[0 + local_offset]
            sigma1 = getattr(domain, 'sigma1_dw')[0 + local_offset]
            
            # Collapse z-dimension
            if collapse_method in ['avg', 'mean']:
                sigma0 = np.mean(sigma0)
                sigma1 = np.mean(sigma1)
            elif collapse_method == 'min':
                sigma0 = min(sigma0)
                sigma1 = min(sigma1)
            elif collapse_method == 'max':
                sigma0 = max(sigma0)
                sigma1 = max(sigma1)
            elif collapse_method == 'abs':
                sigma0 = max(sigma0, key=abs)
                sigma1 = max(sigma1, key=abs)
            elif collapse_method == 'sum':
                sigma0 = np.sum(sigma0)
                sigma1 = np.sum(sigma1)
        else:
            sigma0 = getattr(domain, 'sigma0')[0 + local_offset]
            sigma1 = getattr(domain, 'sigma1')[0 + local_offset]
        
        charge_ratio = abs(sigma1 / sigma0) if sigma0 != 0 else np.inf

        # Quality check
        if sigma0 < 0 or sigma1 > 0 or charge_ratio > 1.5:
            print(f"Warning: unusual surface charges at domain {key}")
            print(f"  bottom: {sigma0:.2e}, top: {sigma1:.2e}, ratio: {charge_ratio:.2f}")

        # Categorize by final domain type
        if final_type == 2:
            if 3 not in domain.type:
                sigma0_II_always.append(sigma0)
                sigma1_II_always.append(sigma1)
                ratio_II_always.append(charge_ratio)
            else:
                sigma0_II.append(sigma0)
                sigma1_II.append(sigma1)
                ratio_II.append(charge_ratio)
        elif final_type == 1:
            # Average gamma over z-slices in final frame (with safe handling)
            try:
                gamma_final = domain.gamma[final_idx]
                if isinstance(gamma_final, (int, float, np.number)):
                    gammas = [gamma_final]
                else:
                    gammas = [np.mean(z) if not isinstance(z, (int, float, np.number)) else z 
                              for z in gamma_final]
                # Check skyrmion chirality
                if np.mean(gammas) < 0:
                    sigma0_I_CW.append(sigma0)
                    sigma1_I_CW.append(sigma1)
                    ratio_I_CW.append(charge_ratio)
                else:
                    sigma0_I_CCW.append(sigma0)
                    sigma1_I_CCW.append(sigma1)
                    ratio_I_CCW.append(charge_ratio)
            except (AttributeError, IndexError, TypeError):
                pass

    # Set up data and labels
    if skipII:
        data0 = [sigma0_II, sigma0_I_CW, sigma0_I_CCW]
        data1 = [sigma1_II, sigma1_I_CW, sigma1_I_CCW]
        data_ratio = [ratio_II, ratio_I_CW, ratio_I_CCW]
        xticks = [0, 1, 2]
        labels = ['II→III→II', 'II→III→I, CW', 'II→III→I, CCW']
        colors = [COLOR_II_III_II, COLOR_I_CW, COLOR_I_CCW]
    else:
        data0 = [sigma0_II_always, sigma0_II, sigma0_I_CW, sigma0_I_CCW]
        data1 = [sigma1_II_always, sigma1_II, sigma1_I_CW, sigma1_I_CCW]
        data_ratio = [ratio_II_always, ratio_II, ratio_I_CW, ratio_I_CCW]
        xticks = [0, 1, 2, 3]
        labels = ['II', 'II→III→II', 'II→III→I, CW', 'II→III→I, CCW']
        colors = [COLOR_II, COLOR_II_III_II, COLOR_I_CW, COLOR_I_CCW]

    # Plot
    if ratio:
        fig, ax = plt.subplots(1, 1, figsize=(3.3, 3), dpi=600)
        data = data_ratio
        if sns is not None:
            sns.violinplot(data=data, ax=ax, palette=colors)
            sns.swarmplot(data=data, size=3, palette=colors, ax=ax, edgecolor='k', linewidth=0.5)
        ax.set_xticks(xticks)
        ax.set_xticklabels(labels, rotation=0)
        ax.set_ylabel("Charge ratio |σ1/σ0|")
    else:
        fig, ax = plt.subplots(1, 2, figsize=(7, 3), dpi=600)
        if sns is not None:
            sns.violinplot(data=data0, ax=ax[0], palette=colors)
            sns.swarmplot(data=data0, size=3, palette=colors, ax=ax[0], edgecolor='k', linewidth=0.5)
            sns.violinplot(data=data1, ax=ax[1], palette=colors)
            sns.swarmplot(data=data1, size=3, palette=colors, ax=ax[1], edgecolor='k', linewidth=0.5)
        ax[0].set_xticks(xticks)
        ax[0].set_xticklabels(labels, rotation=0)
        ax[0].set_ylabel("Bottom surface charge σ0")
        ax[1].set_xticks(xticks)
        ax[1].set_xticklabels(labels, rotation=0)
        ax[1].set_ylabel("Top surface charge σ1")
    
    return fig
