"""Composite plotting helpers for manuscript Figures 1, 5, 6, and 7.

TODO(doc): Record the shared coordinate, field-sign, time, length-unit, and
domain-type conventions used by all manuscript figures.
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Iterable, Sequence
import warnings

import matplotlib.pyplot as plt
import numpy as np

from .plot_style import (
    DOMAIN_TYPE_COLORS,
    PRB_COLORS,
    PRB_DOUBLE_COLUMN,
    PRB_RCPARAMS,
    PRB_SINGLE_COLUMN,
    style_prb_axes,
)
from .tracker_analysis import (
    plot_bl_angular_delta_over_time,
    plot_bl_height_over_time,
    plot_bl_orientation_over_time,
    plot_energy_ratio_vs_z,
    plot_transition_histogram,
)
from .tracker_utils import cumulative_rotation, filter_domains, get_data, unpack_mask


TRANSITION_NODES = ("Stripe", "I", "II", "III")


def _natural_path_key(path):
    """Sort paths naturally so numeric OVF frame suffixes remain ordered."""

    return tuple(int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name))


def _list_ovf_paths(ovf_directory, pattern="*.ovf"):
    """Return naturally sorted OVF paths matching a directory pattern."""

    directory = Path(ovf_directory).expanduser()
    if not directory.is_dir():
        raise NotADirectoryError(f"OVF directory does not exist or is not a directory: {directory}")

    ovf_paths = sorted((path for path in directory.glob(pattern) if path.is_file()), key=_natural_path_key)
    if not ovf_paths:
        raise FileNotFoundError(f"No OVF files matching {pattern!r} found in {directory}")
    return ovf_paths


def _select_ovf_frames(ovf_directory, frame_indices, pattern="*.ovf"):
    """Resolve four or five positional frame indices to OVF paths.

    TODO(doc): Clarify whether indices are file-list positions or absolute
    simulation frame numbers throughout the Figure 5 API.
    """

    ovf_paths = _list_ovf_paths(ovf_directory, pattern=pattern)

    indices = [int(index) for index in frame_indices]
    if len(indices) not in (4, 5):
        raise ValueError("Figure 5 expects four or five frame indices")
    invalid = [index for index in indices if index < 0 or index >= len(ovf_paths)]
    if invalid:
        raise IndexError(
            f"OVF frame indices {invalid} are outside the available range "
            f"0–{len(ovf_paths) - 1} in {directory}"
        )
    return [ovf_paths[index] for index in indices], indices


def _ovf_frame_number(path):
    """Extract a trailing integer frame number from an OVF filename."""

    match = re.search(r"(\d+)(?=\.ovf$)", path.name, flags=re.IGNORECASE)
    return int(match.group(1)) if match else None


def _debug_figure5(enabled, message):
    """Emit a Figure 5 diagnostic message when debugging is enabled."""

    if enabled:
        print(f"[make_figure5] {message}")


def _domain_rotation_score(domain):
    """Score pre-Type-III BL rotation and return useful chronology indices."""

    types = list(getattr(domain, "type", []))
    normal = [(index, state) for index, state in enumerate(types) if state != 0]
    transition_position = next(
        (i for i in range(len(normal) - 1) if normal[i][1] == 3 and normal[i + 1][1] == 1),
        None,
    )
    if transition_position is None:
        raise ValueError("does not contain a Type III→I transition")
    type3_index = normal[transition_position][0]
    type1_index = normal[transition_position + 1][0]
    type3_start = transition_position
    while type3_start > 0 and normal[type3_start - 1][1] == 3:
        type3_start -= 1
    type3_indices = [index for index, _ in normal[type3_start : transition_position + 1]]
    first_type3 = type3_indices[0]
    type2_indices = [index for index, state in normal if state == 2 and index < first_type3]
    if not type2_indices:
        raise ValueError("has no Type-II frame before Type III")

    orientations = np.asarray(getattr(domain, "bl_orientations", []), dtype=float)
    valid_type2 = [index for index in type2_indices if index < len(orientations) and np.isfinite(orientations[index])]
    if valid_type2:
        rotation, _ = cumulative_rotation(orientations[valid_type2])
        peak_offset = int(np.argmax(np.abs(rotation)))
        rotating_type2 = valid_type2[peak_offset]
        score = float(np.max(np.abs(rotation)))
    else:
        rotating_type2 = type2_indices[-1]
        score = 0.0

    representative_type3 = type3_indices[len(type3_indices) // 2]
    return score, rotating_type2, representative_type3, type1_index


def _select_transition_bubble(
    domains_chron,
    debug=True,
    final_type=None,
    exclude_domain_ids=None,
    stage_selector=None,
):
    """Select a chronology domain that satisfies Figure 5 transition filters.

    TODO(doc): Document the ranking rule used when multiple domains qualify.
    """

    exclude_domain_ids = set() if exclude_domain_ids is None else set(exclude_domain_ids)
    stage_selector = _domain_figure5_stages if stage_selector is None else stage_selector
    candidates = []
    for domain_id, domain in domains_chron.items():
        if domain_id in exclude_domain_ids:
            continue
        try:
            duration, *stage_indices = stage_selector(domain)
        except (AttributeError, IndexError, TypeError, ValueError) as exc:
            _debug_figure5(debug, f"skipping domain {domain_id}: {exc}")
            continue
        final_state_index = stage_indices[-1]
        if final_type is not None and int(domain.type[final_state_index]) != int(final_type):
            _debug_figure5(debug, f"skipping domain {domain_id}: final Figure 5 state is Type {domain.type[final_state_index]}")
            continue
        candidates.append((duration, domain_id, *stage_indices))
    if not candidates:
        message = "no domain contains rotating Type II followed by a stable Type III interval"
        if final_type is not None:
            message += f" and final Type {int(final_type)} state"
        _debug_figure5(debug, f"automatic bubble selection failed: {message}")
        raise ValueError(message)
    selected = max(candidates, key=lambda item: item[0])
    _debug_figure5(debug, f"selected domain {selected[1]} with Figure 5 score {selected[0]:g}")
    return selected[1], selected[2:]


def _domain_figure5_stages(domain):
    """Return Type-III duration plus the default Figure 5 chronology indices."""

    types = list(getattr(domain, "type", []))
    frames = np.asarray(getattr(domain, "frames", []), dtype=int)
    if len(types) != len(frames) or not types:
        raise ValueError("has missing or misaligned frame/type data")
    if frames[0] == 0:
        raise ValueError("starts in the initial frame and is not a nucleated bubble")

    runs = []
    start = None
    for index, state in enumerate(types + [None]):
        if state == 3 and start is None:
            start = index
        elif state != 3 and start is not None:
            end = index - 1
            runs.append((int(frames[end] - frames[start] + 1), start, end))
            start = None
    if not runs:
        raise ValueError("has no Type III interval")
    duration, type3_start, type3_end = max(runs, key=lambda item: item[0])

    type2_indices = [index for index in range(type3_start) if types[index] == 2]
    if not type2_indices:
        raise ValueError("has no Type-II frame before its longest Type-III interval")
    orientations = np.asarray(getattr(domain, "bl_orientations", []), dtype=float)
    valid = [index for index in type2_indices if index < len(orientations) and np.isfinite(orientations[index])]
    if len(valid) >= 2:
        rotation, _ = cumulative_rotation(orientations[valid])
        if len(rotation) and np.max(np.abs(rotation)) > 0:
            rotation_index = valid[int(np.argmax(np.abs(rotation)))]
        else:
            rotation_index = (type3_start + type3_end) // 2
    else:
        rotation_index = (type3_start + type3_end) // 2
    stable_type3_index = (type3_start + type3_end) // 2
    post_type3_indices = [
        index
        for index in range(type3_end + 1, len(types))
        if types[index] != 0
    ]
    if not post_type3_indices:
        raise ValueError("has no normal final-state frame after its longest Type-III interval")
    final_state_index = post_type3_indices[0]
    return duration, rotation_index, type3_start, stable_type3_index, final_state_index


def _domain_figure5_type1_stages(domain):
    """Return Type-I-ending montage stages for a second Figure 5 row."""

    types = list(getattr(domain, "type", []))
    frames = np.asarray(getattr(domain, "frames", []), dtype=int)
    if len(types) != len(frames) or not types:
        raise ValueError("has missing or misaligned frame/type data")
    if frames[0] == 0:
        raise ValueError("starts in the initial frame and is not a nucleated bubble")

    runs = []
    start = None
    for index, state in enumerate(types + [None]):
        if state == 3 and start is None:
            start = index
        elif state != 3 and start is not None:
            end = index - 1
            post_type1_indices = [
                idx
                for idx in range(end + 1, len(types))
                if types[idx] != 0
            ]
            if post_type1_indices and types[post_type1_indices[0]] == 1:
                runs.append((int(frames[end] - frames[start] + 1), start, end, post_type1_indices[0]))
            start = None
    if not runs:
        raise ValueError("has no Type-III interval that converts to Type I")
    duration, type3_start, type3_end, first_type1_index = max(runs, key=lambda item: item[0])

    type2_end = type3_start - 1
    while type2_end >= 0 and types[type2_end] != 2:
        type2_end -= 1
    if type2_end < 0:
        raise ValueError("has no Type-II frame before its Type-III interval")
    type2_start = type2_end
    while type2_start > 0 and types[type2_start - 1] == 2:
        type2_start -= 1
    middle_type2_index = (type2_start + type2_end) // 2
    type3_indices = np.arange(type3_start, type3_end + 1, dtype=int)
    one_third_type3_index = int(type3_indices[int(np.rint((len(type3_indices) - 1) / 3))])
    two_thirds_type3_index = int(type3_indices[int(np.rint(2 * (len(type3_indices) - 1) / 3))])

    type1_end = first_type1_index
    while type1_end + 1 < len(types) and types[type1_end + 1] == 1:
        type1_end += 1

    type1_lifetime = int(frames[type1_end] - frames[first_type1_index] + 1)
    score = float(duration) + 1e-3 * float(type1_lifetime)
    return score, middle_type2_index, one_third_type3_index, two_thirds_type3_index, first_type1_index


def _file_position_for_frame(ovf_paths, frame, debug=True):
    """Map an absolute simulation frame to its position in an OVF path list."""

    numbered = [(position, _ovf_frame_number(path)) for position, path in enumerate(ovf_paths)]
    exact = [position for position, number in numbered if number == int(frame)]
    if exact:
        return exact[0]
    available = [(position, number) for position, number in numbered if number is not None]
    if available:
        position, number = min(available, key=lambda item: abs(item[1] - int(frame)))
        _debug_figure5(debug, f"no OVF numbered {frame}; using nearest file frame {number} at index {position}")
        return position
    if 0 <= int(frame) < len(ovf_paths):
        _debug_figure5(debug, f"OVF names have no numeric suffix; treating frame {frame} as file-list index")
        return int(frame)
    raise IndexError(f"cannot map simulation frame {frame} to an OVF file")


def _automatic_frame_indices(domain, stage_indices, ovf_paths, stripe_frame_offsets=(10, 1), debug=True):
    """Choose OVF list positions for the default Type-II Figure 5 stages."""

    rotation_index, first_type3_index, stable_type3_index, final_state_index = stage_indices
    frames = np.asarray(domain.frames, dtype=int)
    if len(frames) == 0:
        raise ValueError("selected domain has no frames")
    if len(stripe_frame_offsets) < 1:
        raise ValueError("stripe_frame_offsets must contain at least one pre-nucleation offset")
    simulation_frames = [
        int(frames[0]) - int(stripe_frame_offsets[-1]),
        int(frames[rotation_index]),
        int(frames[first_type3_index]),
        int(frames[stable_type3_index]),
        int(frames[final_state_index]),
    ]
    labels = ("before nucleation", "rotation", "first Type III", "stable Type III", "final state")
    positions = [_file_position_for_frame(ovf_paths, frame, debug=debug) for frame in simulation_frames]
    for label, frame, position in zip(labels, simulation_frames, positions):
        _debug_figure5(debug, f"automatic stage {label}: simulation frame {frame}, OVF index {position}")
    return positions


def _automatic_type1_frame_indices(domain, stage_indices, ovf_paths, stripe_frame_offsets=(10, 1), debug=True):
    """Choose OVF list positions for the Type-I-ending Figure 5 stages."""

    middle_type2_index, one_third_type3_index, two_thirds_type3_index, first_type1_index = stage_indices
    frames = np.asarray(domain.frames, dtype=int)
    if len(frames) == 0:
        raise ValueError("selected Type-I domain has no frames")
    if len(stripe_frame_offsets) < 1:
        raise ValueError("stripe_frame_offsets must contain at least one pre-nucleation offset")
    simulation_frames = [
        int(frames[0]) - int(stripe_frame_offsets[-1]),
        int(frames[middle_type2_index]),
        int(frames[one_third_type3_index]),
        int(frames[two_thirds_type3_index]),
        int(frames[first_type1_index]),
    ]
    labels = (
        "before nucleation",
        "middle Type II",
        "1/3 Type III",
        "2/3 Type III",
        "first Type I",
    )
    positions = [_file_position_for_frame(ovf_paths, frame, debug=debug) for frame in simulation_frames]
    for label, frame, position in zip(labels, simulation_frames, positions):
        _debug_figure5(debug, f"automatic Type-I stage {label}: simulation frame {frame}, OVF index {position}")
    return positions


def _domain_center_at_frame(domain, frame, debug=True):
    """Return a domain center at an absolute frame, with chronology fallbacks.

    TODO(doc): Confirm when a later/earlier observed center is a physically
    valid substitute for a frame in which the domain is absent.
    """

    centers = np.asarray(getattr(domain, "properties", {}).get("center", []), dtype=float)
    frames = np.asarray(getattr(domain, "frames", []), dtype=int)
    if centers.ndim < 2 or centers.shape[0] != len(frames) or centers.shape[1] < 2:
        raise ValueError("selected domain has missing or misaligned center data")

    finite = np.all(np.isfinite(centers[:, :2]), axis=1)
    if not np.any(finite):
        raise ValueError("selected domain has no finite center data")

    # DomainChron is normally ordered, but sort explicitly so this lookup also
    # behaves correctly for reconstructed chronology objects.
    order = np.argsort(frames, kind="stable")
    sorted_frames = frames[order]
    sorted_centers = centers[order, :2]
    sorted_finite = finite[order]
    frame = int(frame)

    # Use the requested frame when present. If the bubble is absent, look
    # forward to its next observation, as required for pre-nucleation and
    # sparse chronology frames.
    forward = np.flatnonzero((sorted_frames >= frame) & sorted_finite)
    if forward.size:
        index = int(forward[0])
        if sorted_frames[index] != frame:
            _debug_figure5(
                debug,
                f"domain absent at frame {frame}; using next center from frame {sorted_frames[index]}",
            )
    else:
        index = int(np.flatnonzero(sorted_finite)[-1])
        _debug_figure5(
            debug,
            f"frame {frame} follows the domain; no later center exists, using frame {sorted_frames[index]}",
        )
    return sorted_centers[index]


def _centered_windows(domain, ovf_paths, window_size, debug=True):
    """Build fixed-size xy crop windows centered on a tracked domain."""

    if np.isscalar(window_size):
        width = height = int(window_size)
    else:
        width, height = (int(value) for value in window_size)
    if width <= 0 or height <= 0:
        raise ValueError("window_size values must be positive")
    windows = []
    for path in ovf_paths:
        frame = _ovf_frame_number(path)
        if frame is None:
            raise ValueError(f"cannot center automatically because {path.name} has no numeric frame suffix")
        center_x, center_y = _domain_center_at_frame(domain, frame, debug=debug)
        x0 = int(np.floor(center_x - width / 2))
        y0 = int(np.floor(center_y - height / 2))
        windows.append((x0, x0 + width, y0, y0 + height))
        _debug_figure5(
            debug,
            f"frame {frame}: center=({center_x:.1f}, {center_y:.1f}), "
            f"source window=({x0}, {x0 + width}, {y0}, {y0 + height})",
        )
    return windows


def _window_slices(window, shape):
    """Convert a crop window into bounded row and column slices."""

    if window is None:
        return slice(0, shape[0]), slice(0, shape[1])
    if len(window) == 4:
        x0, x1, y0, y1 = window
    elif len(window) == 2 and all(len(bounds) == 2 for bounds in window):
        (x0, x1), (y0, y1) = window
    else:
        raise ValueError("window must be (x0, x1, y0, y1) or ((x0, x1), (y0, y1))")
    def bounded(start, stop, limit):
        """Return a positive bounded slice that preserves requested size."""

        size = min(max(int(stop) - int(start), 1), int(limit))
        start = min(max(int(start), 0), int(limit) - size)
        return slice(start, start + size)

    return bounded(x0, x1, shape[0]), bounded(y0, y1, shape[1])


def _crop_induction_window(image, window, *, periodic=True):
    """Crop a display-oriented ``(y, x)`` image, wrapping PBC windows."""

    image = np.asarray(image)
    if window is None:
        return image
    if len(window) == 4:
        x0, x1, y0, y1 = (int(value) for value in window)
    elif len(window) == 2 and all(len(bounds) == 2 for bounds in window):
        (x0, x1), (y0, y1) = window
        x0, x1, y0, y1 = (int(value) for value in (x0, x1, y0, y1))
    else:
        raise ValueError("window must be (x0, x1, y0, y1) or ((x0, x1), (y0, y1))")
    if x1 <= x0 or y1 <= y0:
        raise ValueError("window bounds must have positive width and height")
    if periodic:
        x_indices = np.arange(x0, x1, dtype=int) % image.shape[1]
        y_indices = np.arange(y0, y1, dtype=int) % image.shape[0]
        return image[np.ix_(y_indices, x_indices)]
    xs, ys = _window_slices((x0, x1, y0, y1), (image.shape[1], image.shape[0]))
    return image[ys, xs]


def _draw_induction_quiver(
    ax,
    induction,
    *,
    count=13,
    color="white",
    alpha_range=(0.0, 0.85),
    length_fraction=0.62,
    width=0.003,
    vmin=None,
    vmax=None,
    flip_y=False,
):
    """Overlay ridge-style arrows whose length and opacity follow ``|B|``."""

    from matplotlib.colors import to_rgba
    from scipy import ndimage as ndi

    induction = np.asarray(induction)
    if induction.ndim != 2 or count is None or int(count) <= 0:
        return None
    bx, by = np.real(induction), np.imag(induction)
    bmag = np.abs(induction)
    ny_pixels, nx_pixels = induction.shape
    nx = max(2, int(count))
    ny = max(2, int(round(nx * ny_pixels / max(nx_pixels, 1))))
    x_margin = nx_pixels / (2 * nx)
    y_margin = ny_pixels / (2 * ny)
    xs = np.linspace(x_margin - 0.5, nx_pixels - 0.5 - x_margin, nx)
    ys = np.linspace(y_margin - 0.5, ny_pixels - 0.5 - y_margin, ny)
    xx, yy = np.meshgrid(xs, ys)
    coordinates = [yy.ravel(), xx.ravel()]
    sampled_bx = ndi.map_coordinates(bx, coordinates, order=1, mode="nearest")
    sampled_by = ndi.map_coordinates(by, coordinates, order=1, mode="nearest")
    sampled_mag = ndi.map_coordinates(bmag, coordinates, order=1, mode="nearest")
    if flip_y:
        sampled_by = -sampled_by

    vector_mag = np.hypot(sampled_bx, sampled_by)
    finite = np.isfinite(sampled_bx) & np.isfinite(sampled_by) & np.isfinite(sampled_mag) & (vector_mag > 0)
    if not np.any(finite):
        return None
    if vmax is None or not np.isfinite(vmax):
        visible_mag = sampled_mag[np.isfinite(sampled_mag)]
        vmax = float(np.nanmax(visible_mag)) if visible_mag.size else 1.0
    if vmin is None or not np.isfinite(vmin):
        visible_mag = sampled_mag[np.isfinite(sampled_mag)]
        vmin = float(np.nanmin(visible_mag)) if visible_mag.size else 0.0
    denominator = float(vmax) - float(vmin)
    if denominator <= 0 or not np.isfinite(denominator):
        denominator = max(abs(float(vmax)), 1.0)
    amplitude = np.clip((sampled_mag - float(vmin)) / denominator, 0.0, 1.0)
    max_length = min(nx_pixels / nx, ny_pixels / ny) * float(length_fraction)
    u = np.zeros_like(sampled_bx)
    v = np.zeros_like(sampled_by)
    u[finite] = sampled_bx[finite] / vector_mag[finite] * amplitude[finite] * max_length
    v[finite] = sampled_by[finite] / vector_mag[finite] * amplitude[finite] * max_length

    rgba = np.tile(to_rgba(color), (len(sampled_bx), 1))
    alpha_min, alpha_max = alpha_range
    rgba[:, 3] = np.clip(alpha_min + amplitude * (alpha_max - alpha_min), 0.0, 1.0)
    rgba[~finite, 3] = 0.0
    return ax.quiver(
        xx.ravel(), yy.ravel(), u, v,
        angles="xy", scale_units="xy", scale=1, color=rgba,
        pivot="middle", width=width, headwidth=3.8, headlength=4.8,
        headaxislength=4.2, minlength=0, zorder=8,
    )


def _magnetic_induction_from_ovf_data(
    data,
    *,
    saturation_magnetization=4e5,
    dx=None,
    dy=None,
    thickness=None,
    beam_tilt_degrees=4.0,
    transpose_axes=(1, 0, 2),
    z_projection="mean",
):
    """Calculate in-plane induction using the project's ltempy workflow."""

    try:
        import ltempy as lp
    except ImportError as exc:
        raise ImportError(
            "Figure 5 magnetic-induction panels require ltempy. "
            "Run this in the ltempy notebook environment."
        ) from exc

    fields = data.get("data", {})
    missing = [name for name in ("m_x", "m_y", "m_z") if name not in fields]
    if missing:
        raise KeyError(f"OVF magnetization is missing fields: {missing}")
    mx = np.asarray(fields["m_x"], dtype=float)
    my = np.asarray(fields["m_y"], dtype=float)
    mz = np.asarray(fields["m_z"], dtype=float)
    if mx.ndim != 3 or my.shape != mx.shape or mz.shape != mx.shape:
        raise ValueError("m_x, m_y, and m_z must be matching 3D arrays")

    metadata = data.get("metadata", {})
    dx = float(metadata.get("xstepsize", 1.0) if dx is None else dx)
    dy = float(metadata.get("ystepsize", 1.0) if dy is None else dy)
    if transpose_axes is not None:
        mx = np.transpose(mx, transpose_axes)
        my = np.transpose(my, transpose_axes)
        mz = np.transpose(mz, transpose_axes)
    if thickness is None:
        thickness = float(metadata.get("zstepsize", 6e-8))
    thickness = float(thickness)
    angle = np.deg2rad(float(beam_tilt_degrees))
    beam_direction = np.array([0.0, np.sin(angle), np.cos(angle)])
    induction = np.asarray(
        lp.ind_from_mag(
            saturation_magnetization * mx,
            saturation_magnetization * my,
            saturation_magnetization * mz,
            dx=dx,
            dy=dy,
            thickness=thickness,
            p=beam_direction,
        ),
        dtype=float,
    )
    if induction.ndim == 3 and induction.shape[0] == 2:
        return induction[0], induction[1]
    if induction.ndim == 4 and induction.shape[0] == 2:
        if z_projection == "mean":
            return np.nanmean(induction[0], axis=-1), np.nanmean(induction[1], axis=-1)
        if z_projection == "sum":
            return np.nansum(induction[0], axis=-1), np.nansum(induction[1], axis=-1)
        if z_projection == "middle":
            middle = induction.shape[-1] // 2
            return induction[0, :, :, middle], induction[1, :, :, middle]
    raise ValueError(f"Unexpected ltempy induction shape: {induction.shape}")


# TODO(refactor): Separate OVF loading, induction calculation, crop selection,
# and per-panel drawing; replace the long option list with grouped settings.
def plot_stripe_collapse_montage(
    ovf_paths: Sequence[str | Path],
    window,
    *,
    axes=None,
    titles: Sequence[str] | None = None,
    panel_labels: Sequence[str] | None = None,
    saturation_magnetization=4e5,
    dx=None,
    dy=None,
    thickness=None,
    beam_tilt_degrees=4.0,
    transpose_axes=(1, 0, 2),
    z_projection="mean",
    cielab_brightness="amplitude",
    cielab_alpha="uniform",
    cielab_shift=0,
    show_colorwheel=True,
    colorwheel_scale=0.24,
    show_scalebar=True,
    scalebar_length_nm=None,
    scalebar_color="white",
    scalebar_fontsize=7,
    periodic_window=True,
    show_quiver=True,
    quiver_count=13,
    quiver_color="white",
    quiver_alpha_range=(0.0, 0.85),
    quiver_length_fraction=0.62,
    quiver_width=0.003,
    quiver_vmin=0.0,
    quiver_vmax=None,
    quiver_flip_y=False,
    title_pad=1.0,
    title_location="above",
):
    """Plot ltempy magnetic induction using CIELAB vector colors.

    Hue represents the direction of ``Bx + i By`` and brightness represents
    its magnitude. ``window`` uses array coordinates ``(x0, x1, y0, y1)``.
    Windows wrap across periodic simulation boundaries by default.
    """

    paths = [Path(path) for path in ovf_paths]
    if not paths:
        raise ValueError("ovf_paths must contain at least one file")
    is_window_list = (
        window is not None
        and len(window) == len(paths)
        and all(hasattr(item, "__len__") and len(item) in (2, 4) for item in window)
    )
    windows = list(window) if is_window_list else [window] * len(paths)

    induction_images = []
    pixel_sizes = []
    inferred_titles = []
    for path, current_window in zip(paths, windows):
        data, title = get_data(path)
        metadata = data.get("metadata", {})
        pixel_sizes.append((
            float(metadata.get("xstepsize", 1.0) if dx is None else dx),
            float(metadata.get("ystepsize", 1.0) if dy is None else dy),
        ))
        bx, by = _magnetic_induction_from_ovf_data(
            data,
            saturation_magnetization=saturation_magnetization,
            dx=dx,
            dy=dy,
            thickness=thickness,
            beam_tilt_degrees=beam_tilt_degrees,
            transpose_axes=transpose_axes,
            z_projection=z_projection,
        )
        induction_image = bx + 1j * by
        if transpose_axes != (1, 0, 2):
            induction_image = induction_image.T
        induction_images.append(
            _crop_induction_window(induction_image, current_window, periodic=periodic_window)
        )
        inferred_titles.append(title)

    try:
        import ltempy as lp
    except ImportError as exc:
        raise ImportError("CIELAB induction rendering requires ltempy") from exc
    image_stack = np.stack(induction_images)
    finite_magnitudes = np.abs(image_stack)[np.isfinite(image_stack)]
    resolved_quiver_vmin = quiver_vmin
    resolved_quiver_vmax = quiver_vmax
    if resolved_quiver_vmin is None:
        resolved_quiver_vmin = float(np.nanmin(finite_magnitudes)) if finite_magnitudes.size else 0.0
    if resolved_quiver_vmax is None:
        resolved_quiver_vmax = float(np.nanmax(finite_magnitudes)) if finite_magnitudes.size else 1.0
    rgba_images = lp.cielab_rgba(
        image_stack,
        brightness=cielab_brightness,
        alpha=cielab_alpha,
        shift=cielab_shift,
    )

    if axes is None:
        fig, axes = plt.subplots(
            1,
            len(paths),
            figsize=(PRB_DOUBLE_COLUMN, max(1.35, PRB_DOUBLE_COLUMN / len(paths))),
            dpi=300,
            squeeze=False,
            constrained_layout=True,
        )
        axes = axes.ravel()
    else:
        axes = np.asarray(axes, dtype=object).ravel()
        if len(axes) != len(paths):
            raise ValueError("Number of axes must match number of OVF paths")
        fig = axes[0].figure

    titles = list(titles) if titles is not None else inferred_titles
    labels = list(panel_labels) if panel_labels is not None else [f"({chr(97 + i)})" for i in range(len(paths))]
    artists = []
    for ax, image, induction_image, title, label in zip(axes, rgba_images, induction_images, titles, labels):
        artist = ax.imshow(image, origin="lower", interpolation="nearest")
        artists.append(artist)
        if show_quiver:
            _draw_induction_quiver(
                ax,
                induction_image,
                count=quiver_count,
                color=quiver_color,
                alpha_range=quiver_alpha_range,
                length_fraction=quiver_length_fraction,
                width=quiver_width,
                vmin=resolved_quiver_vmin,
                vmax=resolved_quiver_vmax,
                flip_y=quiver_flip_y,
            )
        if title_location == "inside":
            ax.set_title("")
            ax.text(
                0.5, 0.96, str(title), transform=ax.transAxes, ha="center", va="top",
                fontsize=plt.rcParams.get("axes.titlesize", 8), color="white",
                bbox={"facecolor": "black", "edgecolor": "none", "alpha": 0.45, "pad": 1.3},
                zorder=20,
            )
        elif title_location == "above":
            ax.set_title(str(title), pad=title_pad)
        else:
            raise ValueError("title_location must be 'above' or 'inside'")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(
            0.03, 0.96, label, transform=ax.transAxes, ha="left", va="top",
            fontweight="bold", color="white",
            bbox={"facecolor": "black", "edgecolor": "none", "alpha": 0.55, "pad": 1.5},
        )
        for spine in ax.spines.values():
            spine.set_linewidth(0.8)

    if show_colorwheel:
        _add_cielab_colorwheel(
            axes[0],
            scale=colorwheel_scale,
            brightness=cielab_brightness,
            alpha=cielab_alpha,
            shift=cielab_shift,
        )
    if show_scalebar:
        _add_induction_scalebar(
            axes[0],
            image_width_pixels=rgba_images[0].shape[1],
            pixel_size_m=pixel_sizes[0][0],
            length_nm=scalebar_length_nm,
            color=scalebar_color,
            fontsize=scalebar_fontsize,
        )

    return fig, axes, artists


def _add_cielab_colorwheel(ax, *, scale=0.24, brightness="amplitude", alpha="uniform", shift=0.0):
    """Add an inset CIELAB induction-direction color wheel to an axis."""

    import ltempy as lp

    grid = np.linspace(-1, 1, 128)
    x, y = np.meshgrid(grid, grid)
    rgba = lp.cielab_rgba(x + 1j * y, brightness=brightness, alpha=alpha, shift=shift)
    radius = np.hypot(x, y)
    inside = radius <= 1
    target_alpha = 255.0 if np.issubdtype(rgba.dtype, np.integer) else 1.0
    radius_alpha = np.zeros_like(radius, dtype=float)
    if np.any(inside):
        max_inside_radius = np.nanmax(radius[inside])
        if max_inside_radius > 0:
            radius_alpha[inside] = np.clip(radius[inside] / max_inside_radius, 0.0, 1.0)
    rgba[..., 3] = (target_alpha * radius_alpha).astype(rgba.dtype)
    rgba[~inside] = 0
    inset = ax.inset_axes([1 - scale - 0.03, 0.03, scale, scale])
    inset.imshow(rgba, origin="lower")
    inset.set_axis_off()
    return inset


def _nice_scalebar_length_nm(span_nm):
    """Choose a readable nanometer scale-bar length for a displayed span."""

    target = 0.22 * float(span_nm)
    if not np.isfinite(target) or target <= 0:
        return None
    exponent = int(np.floor(np.log10(target)))
    candidates = [base * 10**power for power in range(exponent - 1, exponent + 2) for base in (1, 2, 2.5, 5)]
    below = [value for value in candidates if value <= target]
    return max(below) if below else min(candidates)


def _add_induction_scalebar(ax, *, image_width_pixels, pixel_size_m, length_nm=None, color="white", fontsize=7):
    """Add a horizontal physical-length scale bar to an induction image."""

    span_nm = float(image_width_pixels) * float(pixel_size_m) * 1e9
    if length_nm is None:
        length_nm = _nice_scalebar_length_nm(span_nm)
    if length_nm is None or span_nm <= 0:
        return None
    fraction = min(float(length_nm) / span_nm, 0.8)
    x0, y0 = 0.07, 0.08
    line, = ax.plot(
        [x0, x0 + fraction], [y0, y0], transform=ax.transAxes,
        color=color, linewidth=2, solid_capstyle="butt", zorder=20,
    )
    text = ax.text(
        x0 + fraction / 2, y0 + 0.025, f"{length_nm:g} nm",
        transform=ax.transAxes, color=color, fontsize=fontsize,
        ha="center", va="bottom", zorder=20,
        bbox={"facecolor": "black", "edgecolor": "none", "alpha": 0.35, "pad": 0.5},
    )
    return line, text


def _x_coordinate(stats, x_values=None):
    """Return supplied x coordinates or a default frame-number axis."""

    n_frames = int(stats.get("n_frames", len(stats["n_typeI"])))
    if x_values is None:
        return np.arange(n_frames, dtype=float)
    x_values = np.asarray(x_values, dtype=float)
    if len(x_values) != n_frames:
        raise ValueError(f"x_values has {len(x_values)} values; expected {n_frames}")
    return x_values


def _magnetic_field_axis(stats, field_values=None, *, start_mT=200.0, sweep_mT=100.0):
    """Return supplied or linearly generated magnetic-field coordinates.

    TODO(doc): Confirm the field-sign and sweep-direction convention.
    """

    n_frames = int(stats.get("n_frames", len(stats["n_typeI"])))
    if field_values is not None:
        fields = np.asarray(field_values, dtype=float)
        if len(fields) != n_frames:
            raise ValueError(f"field_values has {len(fields)} values; expected {n_frames}")
        return fields
    return float(start_mT) + (float(sweep_mT) / n_frames) * np.arange(n_frames)


def _metadata_field_mT(data, key=None):
    """Read one magnetic-field value from OVF metadata in millitesla.

    TODO(doc): List recognized metadata keys and their source units.
    """

    metadata = data.get("metadata", {})
    if key is not None:
        matches = [(name, value) for name, value in metadata.items() if name.lower() == key.lower()]
    else:
        matches = [
            (name, value) for name, value in metadata.items()
            if any(token in name.lower().replace(" ", "_") for token in ("b_ext", "external_field", "field", "bz"))
        ]
    for name, value in matches:
        if isinstance(value, (list, tuple, np.ndarray)):
            numbers = np.asarray(value, dtype=float).ravel()
        elif isinstance(value, (int, float, np.number)):
            numbers = np.asarray([value], dtype=float)
        else:
            found = re.findall(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?", str(value))
            numbers = np.asarray([float(item) for item in found], dtype=float)
        if numbers.size:
            field = float(numbers[-1])
            text = f"{name} {value}".lower()
            if "mt" not in text and ("tesla" in text or abs(field) < 10):
                field *= 1000
            return field
    return None


def _field_axis_from_ovf_metadata(ovf_paths, stats, *, key=None, debug=True):
    """Build a magnetic-field axis from naturally ordered OVF metadata."""

    endpoints = []
    for path in (ovf_paths[0], ovf_paths[-1]):
        data, _ = get_data(path)
        field = _metadata_field_mT(data, key=key)
        frame = _ovf_frame_number(path)
        if field is None or frame is None:
            return None
        endpoints.append((frame, field))
    (frame0, field0), (frame1, field1) = endpoints
    if frame1 == frame0:
        return None
    slope = (field1 - field0) / (frame1 - frame0)
    n_frames = int(stats.get("n_frames", len(stats["n_typeI"])))
    _debug_figure5(debug, f"magnetic-field axis inferred from OVF metadata: {field0:.3g} to {field1:.3g} mT")
    return field0 + slope * (np.arange(n_frames) - frame0)


def plot_domain_populations(
    stats,
    *,
    ax=None,
    x_values=None,
    x_label="Simulation frame",
    include_stripe=False,
    baseline_frame=None,
    legend=True,
):
    """Plot Type-I/II/III bubble populations on a supplied field/time axis.

    When ``baseline_frame`` is supplied, each curve is shifted by its
    population at that absolute simulation frame.
    """

    if ax is None:
        _, ax = plt.subplots(figsize=(3.3, 2.5), dpi=300)
    x = _x_coordinate(stats, x_values=x_values)
    series = [
        ("Type I", stats["n_typeI"], DOMAIN_TYPE_COLORS["I"], "-"),
        ("Type II", stats["n_typeII"], DOMAIN_TYPE_COLORS["II"], "-"),
        ("Type III", stats["n_typeIII"], DOMAIN_TYPE_COLORS["III"], "-"),
    ]
    if include_stripe:
        stripe = (
            np.asarray(stats.get("n_typeI_stripe", 0))
            + np.asarray(stats.get("n_typeII_stripe", 0))
            + np.asarray(stats.get("n_typeIII_stripe", 0))
        )
        series.insert(0, ("Stripe", stripe, PRB_COLORS["gray"], ":"))

    plotted_values = []
    for label, values, color, linestyle in series:
        values = np.asarray(values, dtype=float)
        if values.ndim == 0:
            values = np.full(len(x), float(values))
        if len(values) != len(x):
            raise ValueError(f"{label} population has {len(values)} values; expected {len(x)}")
        if baseline_frame is not None:
            baseline_frame = int(baseline_frame)
            if not 0 <= baseline_frame < len(values):
                raise IndexError(f"baseline_frame {baseline_frame} is outside the population arrays")
            values = values - values[baseline_frame]
        plotted_values.append(values)
        ax.plot(x, values, label=label, color=color, linestyle=linestyle, linewidth=1.1)
    ax.set_xlabel(x_label)
    ax.set_ylabel("Bubble count")
    ax.set_xlim(float(x[0]), float(x[-1]))
    ax.set_ylim(bottom=min(0.0, *(float(np.nanmin(values)) for values in plotted_values)))
    style_prb_axes(ax, grid=True)
    if legend:
        ax.legend(loc="best")
    return ax


def _populations_excluding_preexisting(stats, domains_chron, reference_frame):
    """Recount direct stripe-collapse bubbles after lineage/reference filtering."""

    reference_frame = int(reference_frame)
    n_frames = int(stats.get("n_frames", len(stats["n_typeI"])))
    preexisting_ids = {
        domain_id
        for domain_id, domain in domains_chron.items()
        if np.any(np.asarray(getattr(domain, "frames", []), dtype=int) < reference_frame)
    }

    def is_stripe_domain(domain):
        """Return whether chronology values or tags identify a stripe."""

        stripe_values = np.asarray(getattr(domain, "is_stripe", False), dtype=bool)
        raw_tags = getattr(domain, "tags", None)
        tags = set(raw_tags) if raw_tags is not None else set()
        return bool(np.any(stripe_values)) or "stripe" in tags

    def parent_ids_for(domain_id):
        """Return known parent IDs for one chronology domain."""

        domain = domains_chron.get(domain_id)
        if domain is None:
            return []
        raw_parent_ids = getattr(domain, "parent_ids", None)
        return list(raw_parent_ids) if raw_parent_ids is not None else []

    def known_ancestor_ids(domain_id):
        """Return chronology IDs reachable through parent relationships."""

        ancestors = set()
        pending = list(parent_ids_for(domain_id))
        while pending:
            ancestor_id = pending.pop()
            if ancestor_id in ancestors or ancestor_id == domain_id:
                continue
            ancestors.add(ancestor_id)
            if ancestor_id in domains_chron:
                pending.extend(parent_ids_for(ancestor_id))
        return {ancestor_id for ancestor_id in ancestors if ancestor_id in domains_chron}

    nonstripe_ancestor_ids = {
        domain_id
        for domain_id in domains_chron
        if any(
            not is_stripe_domain(domains_chron[ancestor_id])
            for ancestor_id in known_ancestor_ids(domain_id)
        )
    }

    excluded_ids = preexisting_ids | nonstripe_ancestor_ids
    counts = {state: np.zeros(n_frames, dtype=float) for state in (1, 2, 3)}
    for domain_id, domain in domains_chron.items():
        if domain_id in excluded_ids:
            continue
        frames = np.asarray(getattr(domain, "frames", []), dtype=int)
        types = list(getattr(domain, "type", []))
        stripe_values = np.asarray(getattr(domain, "is_stripe", False), dtype=bool)
        for index, frame in enumerate(frames):
            if not 0 <= frame < n_frames or index >= len(types):
                continue
            is_stripe = bool(stripe_values) if stripe_values.ndim == 0 else (
                bool(stripe_values[index]) if index < len(stripe_values) else False
            )
            state = types[index]
            if not is_stripe and state in counts:
                counts[state][frame] += 1

    filtered_stats = dict(stats)
    filtered_stats["n_typeI"] = counts[1]
    filtered_stats["n_typeII"] = counts[2]
    filtered_stats["n_typeIII"] = counts[3]
    return filtered_stats, excluded_ids, preexisting_ids, nonstripe_ancestor_ids


def transition_count_matrix(stats):
    """Return a Stripe/I/II/III transition-count matrix from statistics."""

    matrix = np.zeros((len(TRANSITION_NODES), len(TRANSITION_NODES)), dtype=float)
    index = {label: i for i, label in enumerate(TRANSITION_NODES)}

    def total(*keys):
        """Sum one or more transition-statistic arrays."""

        return float(sum(np.sum(np.asarray(stats.get(key, 0))) for key in keys))

    edges = {
        ("Stripe", "I"): total("tr_stripe_I"),
        ("Stripe", "II"): total("tr_stripe_II"),
        ("Stripe", "III"): total("tr_stripe_III"),
        ("I", "II"): total("tr_I_II"),
        ("I", "III"): total("tr_I_III"),
        ("II", "I"): total("tr_II_I"),
        ("II", "III"): total("tr_II_III"),
        ("III", "I"): total("tr_III_I_norot", "tr_III_I_rot", "tr_III_I"),
        ("III", "II"): total("tr_III_II_norot", "tr_III_II_rot", "tr_III_II"),
    }
    # Avoid double-counting when an unsplit total and split totals coexist.
    if "tr_III_I" in stats and ("tr_III_I_norot" in stats or "tr_III_I_rot" in stats):
        edges[("III", "I")] = total("tr_III_I")
    if "tr_III_II" in stats and ("tr_III_II_norot" in stats or "tr_III_II_rot" in stats):
        edges[("III", "II")] = total("tr_III_II")

    for (source, target), value in edges.items():
        matrix[index[source], index[target]] = value
    return matrix


def plot_transition_counts(stats, *, ax=None, view="matrix", cmap="Blues", min_count=0):
    """Plot aggregate transition counts as a matrix or directed graph."""

    if ax is None:
        _, ax = plt.subplots(figsize=(3.3, 2.8), dpi=300)
    matrix = transition_count_matrix(stats)
    if view == "matrix":
        shown = np.ma.masked_where(matrix <= min_count, matrix)
        image = ax.imshow(shown, cmap=cmap, vmin=0, aspect="equal")
        ax.set_xticks(range(len(TRANSITION_NODES)), TRANSITION_NODES)
        ax.set_yticks(range(len(TRANSITION_NODES)), TRANSITION_NODES)
        ax.set_xlabel("To")
        ax.set_ylabel("From")
        for row in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                value = matrix[row, col]
                if value > min_count:
                    ax.text(col, row, f"{value:.0f}", ha="center", va="center", color="black")
        for spine in ax.spines.values():
            spine.set_linewidth(0.8)
        return ax, image

    if view != "graph":
        raise ValueError("view must be 'matrix' or 'graph'")

    positions = {
        "Stripe": np.array([0.0, 1.0]),
        "I": np.array([-0.9, -0.25]),
        "II": np.array([0.0, -0.85]),
        "III": np.array([0.9, -0.25]),
    }
    max_count = max(float(matrix.max()), 1.0)
    node_colors = {
        "Stripe": PRB_COLORS["gray"],
        "I": DOMAIN_TYPE_COLORS["I"],
        "II": DOMAIN_TYPE_COLORS["II"],
        "III": DOMAIN_TYPE_COLORS["III"],
    }
    for label, position in positions.items():
        ax.scatter(*position, s=520, color=node_colors[label], edgecolor="black", linewidth=0.8, zorder=3)
        ax.text(*position, label, ha="center", va="center", zorder=4)

    for source_i, source in enumerate(TRANSITION_NODES):
        for target_i, target in enumerate(TRANSITION_NODES):
            count = matrix[source_i, target_i]
            if count <= min_count:
                continue
            start, end = positions[source], positions[target]
            vector = end - start
            unit = vector / np.linalg.norm(vector)
            p0 = start + 0.18 * unit
            p1 = end - 0.18 * unit
            width = 0.7 + 2.3 * count / max_count
            ax.annotate(
                "",
                xy=p1,
                xytext=p0,
                arrowprops=dict(arrowstyle="-|>", color="#464C55", lw=width, shrinkA=0, shrinkB=0, connectionstyle="arc3,rad=0.08"),
                zorder=2,
            )
            mid = (p0 + p1) / 2
            ax.text(mid[0], mid[1] + 0.06, f"{count:.0f}", ha="center", va="center", fontsize=7, color="#1F2430")
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.2, 1.35)
    ax.set_aspect("equal")
    ax.axis("off")
    return ax, None


# TODO(refactor): Introduce a Figure 5 configuration object and extract each
# panel/row renderer from this figure-composition function.
def make_figure5(
    ovf_directory,
    stats,
    window=None,
    *,
    domains_chron=None,
    bubble_id=None,
    frame_indices=None,
    window_size=128,
    stripe_frame_offsets=(10, 1),
    ovf_pattern="m*.ovf",
    field_values=None,
    montage_titles=None,
    show_type1_montage=True,
    type1_bubble_id=None,
    type1_frame_indices=None,
    type1_window=None,
    type1_montage_titles=None,
    montage_title_pad=1.0,
    montage_title_location="above",
    saturation_magnetization=4e5,
    induction_dx=None,
    induction_dy=None,
    film_thickness=None,
    beam_tilt_degrees=4.0,
    induction_transpose_axes=(1, 0, 2),
    induction_z_projection="mean",
    cielab_brightness="amplitude",
    cielab_alpha="uniform",
    cielab_shift=0,
    transition_bin_width=10,
    field_start_mT=200.0,
    field_sweep_mT=100.0,
    field_metadata_key=None,
    frame_limits=(50, 300),
    ylim=None,
    population_ylim=None,
    transition_ylim=None,
    exclude_preexisting_populations=True,
    show_colorwheel=True,
    colorwheel_scale=0.24,
    show_scalebar=True,
    scalebar_length_nm=None,
    periodic_window=True,
    show_quiver=True,
    quiver_count=13,
    quiver_color="white",
    quiver_alpha_range=(0.0, 0.85),
    quiver_length_fraction=0.62,
    quiver_width=0.003,
    quiver_vmin=0.0,
    quiver_vmax=None,
    quiver_flip_y=False,
    figsize=(PRB_DOUBLE_COLUMN, 5.9),
    dpi=300,
    montage_height_ratio=None,
    summary_height_ratio=1.45,
    montage_row_hspace=0.0,
    montage_summary_hspace=0.0,
    debug=True,
):
    """Assemble Figure 5 from selected frames in an OVF directory.

    Manual ``frame_indices`` are positions in the naturally sorted OVF list.
    When omitted, five stages are selected automatically: immediately before
    nucleation, rotation, first Type III, stable Type III, and the first normal
    final-state frame after the Type-III interval.
    If ``show_type1_montage`` is true, a second montage row is selected from a
    different bubble whose Type-III interval converts to Type I. Its automatic
    checkpoints are immediately before nucleation, middle Type II, one-third
    Type III, two-thirds Type III, and first Type I. If ``window`` or
    ``type1_window`` is omitted, each panel follows its selected bubble using
    ``window_size``; positions outside the bubble lifetime or in chronology
    gaps use the next known center. Frames after the final observation fall
    back to the last known center.
    Montage titles are drawn above the image panels by default so they never
    cover the magnetic-induction images. ``montage_title_location="inside"``
    remains available for deliberately compact draft layouts.
    ``montage_summary_hspace`` is a real spacer-row height ratio between the
    montage block and the bottom summary plots; increase it when you need a
    visible gap there.
    Population curves exclude domain IDs that existed before
    ``frame_limits[0]`` by default.
    """

    try:
        all_ovf_paths = _list_ovf_paths(ovf_directory, pattern=ovf_pattern)
        automatic_stages = None
        selected_bubble_id = bubble_id
        selected_type1_bubble_id = type1_bubble_id
        type1_ovf_paths = []
        type1_frame_indices_resolved = []
        if selected_bubble_id is None and domains_chron is not None:
            selected_bubble_id, automatic_stages = _select_transition_bubble(domains_chron, debug=debug)
        elif selected_bubble_id is not None:
            if domains_chron is None:
                raise ValueError("domains_chron is required when bubble_id is provided")
            if selected_bubble_id not in domains_chron:
                raise KeyError(f"bubble_id {selected_bubble_id} is not present in domains_chron")
            if frame_indices is None:
                _, *automatic_stages = _domain_figure5_stages(domains_chron[selected_bubble_id])
                automatic_stages = tuple(automatic_stages)

        if frame_indices is None:
            if domains_chron is None or selected_bubble_id is None:
                raise ValueError("domains_chron is required for automatic frame selection")
            if automatic_stages is None:
                _, *automatic_stages = _domain_figure5_stages(domains_chron[selected_bubble_id])
            frame_indices = _automatic_frame_indices(
                domains_chron[selected_bubble_id],
                automatic_stages,
                all_ovf_paths,
                stripe_frame_offsets=stripe_frame_offsets,
                debug=debug,
            )

        ovf_paths, frame_indices = _select_ovf_frames(
            ovf_directory,
            frame_indices,
            pattern=ovf_pattern,
        )
        if window is None:
            if domains_chron is None or selected_bubble_id is None:
                raise ValueError("pass window, or pass domains_chron with a bubble_id for automatic centering")
            window = _centered_windows(
                domains_chron[selected_bubble_id],
                ovf_paths,
                window_size,
                debug=debug,
            )

        if show_type1_montage:
            if domains_chron is None:
                raise ValueError("domains_chron is required for the automatic Type-I montage row")
            automatic_type1_stages = None
            if selected_type1_bubble_id is None:
                selected_type1_bubble_id, automatic_type1_stages = _select_transition_bubble(
                    domains_chron,
                    debug=debug,
                    final_type=1,
                    exclude_domain_ids={selected_bubble_id},
                    stage_selector=_domain_figure5_type1_stages,
                )
            else:
                if selected_type1_bubble_id not in domains_chron:
                    raise KeyError(f"type1_bubble_id {selected_type1_bubble_id} is not present in domains_chron")
                _, *automatic_type1_stages = _domain_figure5_type1_stages(domains_chron[selected_type1_bubble_id])
                automatic_type1_stages = tuple(automatic_type1_stages)

            if type1_frame_indices is None:
                if automatic_type1_stages is None:
                    _, *automatic_type1_stages = _domain_figure5_type1_stages(domains_chron[selected_type1_bubble_id])
                type1_frame_indices = _automatic_type1_frame_indices(
                    domains_chron[selected_type1_bubble_id],
                    automatic_type1_stages,
                    all_ovf_paths,
                    stripe_frame_offsets=stripe_frame_offsets,
                    debug=debug,
                )
            type1_ovf_paths, type1_frame_indices_resolved = _select_ovf_frames(
                ovf_directory,
                type1_frame_indices,
                pattern=ovf_pattern,
            )
            if type1_window is None:
                type1_window = _centered_windows(
                    domains_chron[selected_type1_bubble_id],
                    type1_ovf_paths,
                    window_size,
                    debug=debug,
                )
    except Exception as exc:
        _debug_figure5(debug, f"setup failed: {type(exc).__name__}: {exc}")
        raise

    print("Figure 5 OVF files:")
    for panel, (index, path) in enumerate(zip(frame_indices, ovf_paths)):
        print(f"  ({chr(97 + panel)}) index {index}: {path.resolve()}")
    if show_type1_montage:
        print(f"Figure 5 Type-I montage OVF files (bubble {selected_type1_bubble_id}):")
        for panel, (index, path) in enumerate(zip(type1_frame_indices_resolved, type1_ovf_paths)):
            print(f"  ({chr(97 + len(ovf_paths) + panel)}) index {index}: {path.resolve()}")

    metadata_field_axis = None
    if field_values is None:
        try:
            metadata_field_axis = _field_axis_from_ovf_metadata(
                all_ovf_paths,
                stats,
                key=field_metadata_key,
                debug=debug,
            )
        except Exception as exc:
            _debug_figure5(debug, f"could not infer magnetic field from OVF metadata: {exc}")
    if field_values is None and metadata_field_axis is None:
        _debug_figure5(
            debug,
            f"using linear field schedule: start={field_start_mT:g} mT, sweep={field_sweep_mT:g} mT",
        )
    field_axis = _magnetic_field_axis(
        stats,
        metadata_field_axis if field_values is None else field_values,
        start_mT=field_start_mT,
        sweep_mT=field_sweep_mT,
    )
    frame_lo = min(len(field_axis) - 1, max(0, int(frame_limits[0])))
    frame_hi = min(len(field_axis) - 1, int(frame_limits[1]))
    if frame_lo >= frame_hi:
        _debug_figure5(debug, f"frame_limits {frame_limits} do not fit this dataset; using the full field axis")
        frame_lo, frame_hi = 0, len(field_axis) - 1
    field_xlim = (float(field_axis[frame_lo]), float(field_axis[frame_hi]))
    if montage_titles is None:
        selected_frames = [
            number if number is not None else index
            for number, index in zip((_ovf_frame_number(path) for path in ovf_paths), frame_indices)
        ]
        montage_titles = [
            r"$|B_{\mathrm{ext}}| = "
            + f"{field_axis[min(max(int(frame), 0), len(field_axis) - 1)]:.1f}"
            + r"\ \mathrm{mT}$"
            for frame in selected_frames
        ]
    if show_type1_montage and type1_montage_titles is None:
        selected_type1_frames = [
            number if number is not None else index
            for number, index in zip((_ovf_frame_number(path) for path in type1_ovf_paths), type1_frame_indices_resolved)
        ]
        type1_montage_titles = [
            r"$|B_{\mathrm{ext}}| = "
            + f"{field_axis[min(max(int(frame), 0), len(field_axis) - 1)]:.1f}"
            + r"\ \mathrm{mT}$"
            for frame in selected_type1_frames
        ]

    n_montage = len(ovf_paths)
    n_type1_montage = len(type1_ovf_paths) if show_type1_montage else 0
    n_montage_rows = 1 + int(show_type1_montage)
    if montage_height_ratio is None:
        montage_height_ratio = (0.76 if montage_title_location == "inside" else 0.94) * n_montage_rows
    resolved_montage_height_ratio = max(0.1, float(montage_height_ratio))
    resolved_summary_height_ratio = max(0.1, float(summary_height_ratio))
    resolved_montage_row_hspace = max(0.0, float(montage_row_hspace))
    resolved_montage_summary_hspace = max(0.0, float(montage_summary_hspace))
    fig = plt.figure(figsize=figsize, dpi=dpi, constrained_layout=True)
    fig.set_constrained_layout_pads(h_pad=0.01, hspace=0.0)
    if resolved_montage_summary_hspace > 0:
        gs = fig.add_gridspec(
            3,
            1,
            height_ratios=(
                resolved_montage_height_ratio,
                resolved_montage_summary_hspace,
                resolved_summary_height_ratio,
            ),
            hspace=0.0,
        )
        montage_spec = gs[0]
        spacer_ax = fig.add_subplot(gs[1, 0])
        spacer_ax.set_axis_off()
        summary_spec = gs[2]
    else:
        gs = fig.add_gridspec(
            2,
            1,
            height_ratios=(resolved_montage_height_ratio, resolved_summary_height_ratio),
            hspace=0.0,
        )
        montage_spec = gs[0]
        spacer_ax = None
        summary_spec = gs[1]
    montage_block = montage_spec.subgridspec(n_montage_rows, 1, hspace=resolved_montage_row_hspace)
    montage_grid = montage_block[0].subgridspec(1, n_montage)
    if show_type1_montage:
        type1_montage_grid = montage_block[1].subgridspec(1, n_type1_montage)
    summary_grid = summary_spec.subgridspec(1, 2)
    montage_axes = [fig.add_subplot(montage_grid[0, i]) for i in range(n_montage)]
    type1_montage_axes = (
        [fig.add_subplot(type1_montage_grid[0, i]) for i in range(n_type1_montage)]
        if show_type1_montage
        else []
    )
    population_ax = fig.add_subplot(summary_grid[0, 0])
    transition_ax = fig.add_subplot(summary_grid[0, 1])
    try:
        plot_stripe_collapse_montage(
            ovf_paths,
            window,
            axes=montage_axes,
            titles=montage_titles,
            panel_labels=tuple(f"({chr(97 + i)})" for i in range(n_montage)),
            saturation_magnetization=saturation_magnetization,
            dx=induction_dx,
            dy=induction_dy,
            thickness=film_thickness,
            beam_tilt_degrees=beam_tilt_degrees,
            transpose_axes=induction_transpose_axes,
            z_projection=induction_z_projection,
            cielab_brightness=cielab_brightness,
            cielab_alpha=cielab_alpha,
            cielab_shift=cielab_shift,
            show_colorwheel=show_colorwheel,
            colorwheel_scale=colorwheel_scale,
            show_scalebar=show_scalebar,
            scalebar_length_nm=scalebar_length_nm,
            periodic_window=periodic_window,
            show_quiver=show_quiver,
            quiver_count=quiver_count,
            quiver_color=quiver_color,
            quiver_alpha_range=quiver_alpha_range,
            quiver_length_fraction=quiver_length_fraction,
            quiver_width=quiver_width,
            quiver_vmin=quiver_vmin,
            quiver_vmax=quiver_vmax,
            quiver_flip_y=quiver_flip_y,
            title_pad=montage_title_pad,
            title_location=montage_title_location,
        )
    except Exception as exc:
        _debug_figure5(debug, f"OVF montage rendering failed: {type(exc).__name__}: {exc}")
        raise
    if show_type1_montage:
        try:
            plot_stripe_collapse_montage(
                type1_ovf_paths,
                type1_window,
                axes=type1_montage_axes,
                titles=type1_montage_titles,
                panel_labels=tuple(f"({chr(97 + n_montage + i)})" for i in range(n_type1_montage)),
                saturation_magnetization=saturation_magnetization,
                dx=induction_dx,
                dy=induction_dy,
                thickness=film_thickness,
                beam_tilt_degrees=beam_tilt_degrees,
                transpose_axes=induction_transpose_axes,
                z_projection=induction_z_projection,
                cielab_brightness=cielab_brightness,
                cielab_alpha=cielab_alpha,
                cielab_shift=cielab_shift,
                show_colorwheel=show_colorwheel,
                colorwheel_scale=colorwheel_scale,
                show_scalebar=show_scalebar,
                scalebar_length_nm=scalebar_length_nm,
                periodic_window=periodic_window,
                show_quiver=show_quiver,
                quiver_count=quiver_count,
                quiver_color=quiver_color,
                quiver_alpha_range=quiver_alpha_range,
                quiver_length_fraction=quiver_length_fraction,
                quiver_width=quiver_width,
                quiver_vmin=quiver_vmin,
                quiver_vmax=quiver_vmax,
                quiver_flip_y=quiver_flip_y,
                title_pad=montage_title_pad,
                title_location=montage_title_location,
            )
        except Exception as exc:
            _debug_figure5(debug, f"Type-I OVF montage rendering failed: {type(exc).__name__}: {exc}")
            raise
    population_stats = stats
    excluded_population_domain_ids = set()
    preexisting_population_domain_ids = set()
    nonstripe_ancestor_population_domain_ids = set()
    if exclude_preexisting_populations:
        if domains_chron is None:
            raise ValueError("domains_chron is required to exclude pre-existing population IDs")
        (
            population_stats,
            excluded_population_domain_ids,
            preexisting_population_domain_ids,
            nonstripe_ancestor_population_domain_ids,
        ) = _populations_excluding_preexisting(
            stats,
            domains_chron,
            frame_lo,
        )
        _debug_figure5(
            debug,
            f"excluding {len(excluded_population_domain_ids)} domain IDs that existed before "
            f"the displayed lower frame limit ({frame_lo})",
        )
        _debug_figure5(
            debug,
            f"excluding {len(nonstripe_ancestor_population_domain_ids)} domain IDs with at "
            "least one known non-stripe ancestor",
        )
    plot_domain_populations(
        population_stats,
        ax=population_ax,
        x_values=field_axis,
        x_label="Magnetic field (mT)",
        legend=False,
    )
    population_ax.set_xlim(*field_xlim)
    population_ax.legend(loc="upper right")
    requested_population_ylim = population_ylim if population_ylim is not None else ylim
    if requested_population_ylim is not None:
        population_ax.set_ylim(*requested_population_ylim)
    population_label = chr(97 + n_montage + n_type1_montage)
    population_ax.text(0.02, 0.96, f"({population_label})", transform=population_ax.transAxes,
                       ha="left", va="top", fontweight="bold")
    plot_transition_histogram(
        transition_ax,
        stats,
        field_axis,
        bin_width=transition_bin_width,
        legend=True,
    )
    transition_ax.set_xlabel("Magnetic field (mT)")
    transition_ax.set_ylabel("Transition count")
    transition_ax.set_xlim(*field_xlim)
    requested_transition_ylim = transition_ylim if transition_ylim is not None else ylim
    if requested_transition_ylim is not None:
        transition_ax.set_ylim(*requested_transition_ylim)
    else:
        ymin, ymax = transition_ax.get_ylim()
        transition_ax.set_ylim(ymin, ymax + 0.1 * max(ymax - ymin, 1.0))
    style_prb_axes(transition_ax, grid=True)
    transition_ax.text(0.02, 0.96, f"({chr(ord(population_label) + 1)})", transform=transition_ax.transAxes,
                       ha="left", va="top", fontweight="bold")
    return fig, {
        "montage": np.asarray(montage_axes, dtype=object),
        "type1_montage": np.asarray(type1_montage_axes, dtype=object),
        "populations": population_ax,
        "transitions": transition_ax,
        "montage_summary_spacer": spacer_ax,
        "ovf_paths": tuple(ovf_paths),
        "type1_ovf_paths": tuple(type1_ovf_paths),
        "frame_indices": tuple(frame_indices),
        "type1_frame_indices": tuple(type1_frame_indices_resolved),
        "bubble_id": selected_bubble_id,
        "type1_bubble_id": selected_type1_bubble_id,
        "excluded_population_domain_ids": tuple(sorted(excluded_population_domain_ids)),
        "preexisting_population_domain_ids": tuple(sorted(preexisting_population_domain_ids)),
        "nonstripe_ancestor_population_domain_ids": tuple(
            sorted(nonstripe_ancestor_population_domain_ids)
        ),
        "split_population_domain_ids": tuple(sorted(nonstripe_ancestor_population_domain_ids)),
        "windows": (
            tuple(window)
            if window is not None
            and len(window) == n_montage
            and all(hasattr(item, "__len__") and len(item) in (2, 4) for item in window)
            else window
        ),
        "type1_windows": (
            tuple(type1_window)
            if show_type1_montage
            and type1_window is not None
            and len(type1_window) == n_type1_montage
            and all(hasattr(item, "__len__") and len(item) in (2, 4) for item in type1_window)
            else type1_window
        ),
    }


def _domain_dw_mask(domain, frame_index):
    """Return one chronology DW mask from either a live or loaded domain."""

    mask = np.asarray(domain.dw[frame_index])
    shape = tuple(int(value) for value in domain.shape)
    if mask.shape == shape:
        return mask.astype(bool, copy=False)
    return unpack_mask(mask, shape)


def _domain_core_mask(domain, frame_index):
    """Return the filled core mask contoured by ``tracker_movie.py``."""

    mask = np.asarray(domain.core[frame_index])
    shape = tuple(int(value) for value in domain.shape)
    if mask.shape == shape:
        return mask.astype(bool, copy=False)
    return unpack_mask(mask, shape)


def _gamma_layer_means(domain, frame_index):
    """Return finite mean helicity values for each available depth layer."""

    nz = int(domain.shape[2])
    means = np.full(nz, np.nan, dtype=float)
    gamma_layers = domain.gamma[frame_index]
    if gamma_layers is None:
        return means
    for layer, values in enumerate(gamma_layers):
        if values is None or layer >= nz:
            continue
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        if values.size:
            means[layer] = float(np.mean(values))
    if np.any(np.isfinite(means)):
        valid = np.flatnonzero(np.isfinite(means))
        means = np.interp(np.arange(nz), valid, means[valid])
    else:
        means[:] = 0.0
    return means


def _gamma_volume_from_contours(domain, frame_index, mask):
    """Reconstruct spatial, z-resolved helicity from saved contour samples."""

    import cv2 as cv
    from scipy.ndimage import distance_transform_edt

    shape = tuple(int(value) for value in domain.shape)
    gamma_volume = np.full(shape, np.nan, dtype=float)
    gamma_layers = domain.gamma[frame_index]
    valid_layers = []
    has_spatial_samples = False
    for layer in range(shape[2]):
        if gamma_layers is None or layer >= len(gamma_layers) or gamma_layers[layer] is None:
            continue
        values = np.asarray(gamma_layers[layer], dtype=float).ravel()
        finite = np.isfinite(values)
        if not np.any(finite):
            continue
        has_spatial_samples |= values.size > 1
        if not np.all(finite):
            valid = np.flatnonzero(finite)
            values = np.interp(np.arange(len(values)), valid, values[valid])
        contours, _ = cv.findContours(
            mask[:, :, layer].astype(np.uint8),
            cv.RETR_TREE,
            cv.CHAIN_APPROX_NONE,
        )
        if not contours:
            continue
        contour = min(contours, key=lambda item: abs(len(item) - len(values)))
        points = contour[:, 0, :]
        if len(values) != len(points):
            sample_positions = np.linspace(0, len(values), len(points), endpoint=False)
            values_unwrapped = np.unwrap(values)
            values = np.interp(
                sample_positions,
                np.arange(len(values) + 1),
                np.r_[values_unwrapped, values_unwrapped[0]],
            )
            values = (values + np.pi) % (2 * np.pi) - np.pi

        layer_values = np.full(shape[:2], np.nan, dtype=float)
        # OpenCV points are (column, row); the mask array is indexed (row, column).
        rows = np.mod(points[:, 1], shape[0])
        columns = np.mod(points[:, 0], shape[1])
        layer_values[rows, columns] = values
        known = np.isfinite(layer_values)
        if not np.any(known):
            continue
        nearest = distance_transform_edt(~known, return_distances=False, return_indices=True)
        gamma_volume[:, :, layer] = layer_values[tuple(nearest)]
        valid_layers.append(layer)

    if not valid_layers:
        raise ValueError(f"No spatial helicity values are available at chronology index {frame_index}")
    if not has_spatial_samples:
        raise ValueError(
            "This chronology contains only layer-averaged helicity. "
            "Load a full chronology HDF5 with ragged contour-point gamma values."
        )
    for layer in range(shape[2]):
        if layer not in valid_layers:
            nearest_layer = min(valid_layers, key=lambda candidate: abs(candidate - layer))
            gamma_volume[:, :, layer] = gamma_volume[:, :, nearest_layer]
    return gamma_volume


def _resolve_ovf_path_for_frame(ovf_directory, frame, pattern="m*.ovf", *, allow_nearest=False):
    """Return the OVF path for an absolute simulation frame, or ``None``."""

    try:
        ovf_paths = _list_ovf_paths(ovf_directory, pattern=pattern)
    except (FileNotFoundError, NotADirectoryError) as exc:
        warnings.warn(str(exc), stacklevel=2)
        return None

    frame = int(frame)
    numbered = [(path, _ovf_frame_number(path)) for path in ovf_paths]
    exact = [path for path, number in numbered if number == frame]
    if exact:
        return exact[0]

    if allow_nearest:
        available = [(path, number) for path, number in numbered if number is not None]
        if available:
            path, number = min(available, key=lambda item: abs(item[1] - frame))
            warnings.warn(
                f"No OVF numbered {frame}; using nearest file frame {number}: {path}",
                stacklevel=2,
            )
            return path

    if all(number is None for _, number in numbered) and 0 <= frame < len(ovf_paths):
        warnings.warn(
            f"OVF names have no numeric suffix; treating frame {frame} as file-list index.",
            stacklevel=2,
        )
        return ovf_paths[frame]

    warnings.warn(
        f"No OVF file matching simulation frame {frame} found in {Path(ovf_directory).expanduser()} "
        f"with pattern {pattern!r}; skipping magnetization arrows for this panel.",
        stacklevel=2,
    )
    return None


def _even_surface_indices(points, n_points):
    """Choose roughly even point indices by deterministic farthest-point sampling."""

    points = np.asarray(points, dtype=float)
    if len(points) == 0 or n_points <= 0:
        return np.array([], dtype=int)
    candidates = np.arange(len(points), dtype=int)
    if len(candidates) <= n_points:
        return candidates

    candidate_points = points[candidates]
    center = np.mean(candidate_points, axis=0)
    start = int(np.argmin(np.linalg.norm(candidate_points - center, axis=1)))

    selected = [start]
    min_dist2 = np.sum((candidate_points - candidate_points[start]) ** 2, axis=1)
    for _ in range(1, int(n_points)):
        next_index = int(np.argmax(min_dist2))
        selected.append(next_index)
        dist2 = np.sum((candidate_points - candidate_points[next_index]) ** 2, axis=1)
        min_dist2 = np.minimum(min_dist2, dist2)
    return candidates[np.asarray(selected, dtype=int)]


def _magnetization_arrow_meshes_from_ovf(
    shell,
    ovf_path,
    *,
    shape,
    dw_mask,
    recenter_shifts=(0, 0),
    n_arrows=28,
    length=5.0,
    shaft_radius=0.035,
    tip_radius=0.10,
    tip_length=0.25,
    surface_offset=0.6,
    snap_to_shell=True,
    dw_to_ovf_axes=(0, 1, 2),
    dw_to_pyvista_axes=(1, 0, 2),
    magnetization_to_pyvista_axes=(1, 0, 2),
):
    """Build arrows from DW-mask sample points and OVF magnetization."""

    import pyvista as pv

    data, _ = get_data(Path(ovf_path))
    arrays = data.get("data", {})
    try:
        mx = np.asarray(arrays["m_x"], dtype=float)
        my = np.asarray(arrays["m_y"], dtype=float)
        mz = np.asarray(arrays["m_z"], dtype=float)
    except KeyError as exc:
        warnings.warn(f"{ovf_path} is missing magnetization component {exc}; skipping arrows.", stacklevel=2)
        return []

    expected_shape = tuple(int(value) for value in shape)
    dw_to_ovf_axes = tuple(int(axis) for axis in dw_to_ovf_axes)
    dw_to_pyvista_axes = tuple(int(axis) for axis in dw_to_pyvista_axes)
    magnetization_to_pyvista_axes = tuple(int(axis) for axis in magnetization_to_pyvista_axes)
    for name, axes in (
        ("dw_to_ovf_axes", dw_to_ovf_axes),
        ("dw_to_pyvista_axes", dw_to_pyvista_axes),
        ("magnetization_to_pyvista_axes", magnetization_to_pyvista_axes),
    ):
        if sorted(axes) != [0, 1, 2]:
            raise ValueError(f"{name} must be a permutation of (0, 1, 2)")

    expected_ovf_shape = tuple(np.asarray(expected_shape, dtype=int)[list(dw_to_ovf_axes)])
    if mx.shape != expected_ovf_shape or my.shape != expected_ovf_shape or mz.shape != expected_ovf_shape:
        warnings.warn(
            f"OVF magnetization shape {mx.shape} does not match expected shape {expected_ovf_shape} "
            f"from domain shape {expected_shape} and dw_to_ovf_axes={dw_to_ovf_axes}; "
            "skipping magnetization arrows for this panel.",
            stacklevel=2,
        )
        return []

    shift_y, shift_x = recenter_shifts
    if shift_y or shift_x:
        ovf_axis_for_dw_axis = {dw_axis: ovf_axis for ovf_axis, dw_axis in enumerate(dw_to_ovf_axes)}
        roll_axes = (ovf_axis_for_dw_axis[0], ovf_axis_for_dw_axis[1])
        mx = np.roll(mx, (shift_y, shift_x), axis=roll_axes)
        my = np.roll(my, (shift_y, shift_x), axis=roll_axes)
        mz = np.roll(mz, (shift_y, shift_x), axis=roll_axes)

    if shell.n_points == 0:
        return []

    shell_with_normals = shell.compute_normals(
        point_normals=True,
        cell_normals=False,
        auto_orient_normals=True,
        inplace=False,
    )
    shell_points = np.asarray(shell_with_normals.points, dtype=float)
    normals = np.asarray(shell_with_normals.point_data.get("Normals", np.zeros_like(shell_points)), dtype=float)
    dw_coordinates = np.argwhere(np.asarray(dw_mask, dtype=bool))
    if len(dw_coordinates) == 0:
        warnings.warn(
            f"Domain wall mask is empty for {ovf_path}; skipping arrows.",
            stacklevel=2,
        )
        return []

    candidate_points = dw_coordinates[:, list(dw_to_pyvista_axes)].astype(float)
    indices = _even_surface_indices(
        candidate_points,
        int(n_arrows),
    )

    meshes = []
    for index in indices:
        ovf_index = tuple(dw_coordinates[index][list(dw_to_ovf_axes)].astype(int))
        raw_vector = np.array(
            [
                mx[ovf_index],
                my[ovf_index],
                mz[ovf_index],
            ],
            dtype=float,
        )
        vector = raw_vector[list(magnetization_to_pyvista_axes)]
        norm = float(np.linalg.norm(vector))
        if not np.isfinite(norm) or norm <= 0:
            continue
        direction = vector / norm
        point = candidate_points[index]
        normal = np.zeros(3)
        if snap_to_shell:
            _, closest = shell_with_normals.find_closest_cell(
                np.asarray([point], dtype=float),
                return_closest_point=True,
            )
            point = np.asarray(closest[0], dtype=float)
            closest_point_index = int(np.argmin(np.sum((shell_points - point) ** 2, axis=1)))
            normal = normals[closest_point_index] if closest_point_index < len(normals) else normal
        normal_norm = float(np.linalg.norm(normal))
        if np.isfinite(normal_norm) and normal_norm > 1e-12:
            point = point + float(surface_offset) * normal / normal_norm
        start = point - 0.5 * float(length) * direction
        meshes.append(
            pv.Arrow(
                start=start,
                direction=direction,
                scale=float(length),
                shaft_radius=float(shaft_radius),
                tip_radius=float(tip_radius),
                tip_length=float(tip_length),
            )
        )
    return meshes


def _select_state_indices(types, state_sequence=(2, 3, 1)):
    """Select chronology indices representing an ordered type-state sequence."""

    selected = []
    lower_bound = 0
    for state in state_sequence:
        candidates = [i for i in range(lower_bound, len(types)) if types[i] == state]
        if not candidates:
            raise ValueError(f"Domain does not contain ordered state sequence {tuple(state_sequence)}")
        if state == 3:
            contiguous = [i for i in candidates if types[i] == 3]
            index = contiguous[len(contiguous) // 2]
        else:
            index = candidates[0]
        selected.append(index)
        lower_bound = index + 1
    return selected


def _crop_shared_white_margin(images, padding_fraction=0.04, threshold=250):
    """Crop a common white border from equally sized RGB/RGBA images."""

    if not images:
        return images
    arrays = [np.asarray(image) for image in images]
    if any(image.shape[:2] != arrays[0].shape[:2] for image in arrays[1:]):
        return images
    content = np.zeros(arrays[0].shape[:2], dtype=bool)
    for image in arrays:
        rgb = image[..., :3]
        content |= np.any(rgb < int(threshold), axis=-1)
    rows, columns = np.flatnonzero(np.any(content, axis=1)), np.flatnonzero(np.any(content, axis=0))
    if not rows.size or not columns.size:
        return images
    padding = int(np.ceil(max(rows[-1] - rows[0] + 1, columns[-1] - columns[0] + 1) * padding_fraction))
    row_center = 0.5 * (content.shape[0] - 1)
    col_center = 0.5 * (content.shape[1] - 1)
    row_half = int(np.ceil(max(row_center - rows[0], rows[-1] - row_center) + padding))
    col_half = int(np.ceil(max(col_center - columns[0], columns[-1] - col_center) + padding))
    row0 = max(int(np.floor(row_center - row_half)), 0)
    row1 = min(int(np.ceil(row_center + row_half)) + 1, content.shape[0])
    col0 = max(int(np.floor(col_center - col_half)), 0)
    col1 = min(int(np.ceil(col_center + col_half)) + 1, content.shape[1])
    return [image[row0:row1, col0:col1] for image in arrays]


def _select_bloch_point_endpoints(paths, gamma_volume, *, valid_layers=None, z_spacing=1.0,
                                line_types=None):
    """Infer one singular endpoint per paired, interior BL termination.

    ``paths`` maps BL IDs to (x, y, z) layer-center coordinates; helicity is
    indexed (y, x, z). Compare the shortest angular change at the same wall
    location across the BL/non-BL layer boundary. This is a rendering heuristic,
    not a topological measurement of a magnetic singularity. Missing layers,
    unpaired ends, and indistinguishable gradients do not receive markers.
    """

    from scipy.ndimage import map_coordinates

    nz = gamma_volume.shape[2]
    valid_layers = set(range(nz)) if valid_layers is None else set(valid_layers)
    candidates = {}

    def sample_angle(point, layer):
        coordinates = np.array([[point[1] % gamma_volume.shape[0]],
                                [point[0] % gamma_volume.shape[1]]])
        values = gamma_volume[:, :, layer]
        # Interpolate on the unit circle, including across periodic x/y edges.
        real = map_coordinates(np.cos(values), coordinates, order=1, mode="grid-wrap")[0]
        imag = map_coordinates(np.sin(values), coordinates, order=1, mode="grid-wrap")[0]
        if not np.isfinite(real + imag) or np.hypot(real, imag) < 1e-12:
            return np.nan
        return np.arctan2(imag, real)

    for line_id, points in paths.items():
        for side, point, step in (("bottom", points[0], -1), ("top", points[-1], 1)):
            layer = int(round(point[2]))
            neighbor = layer + step
            if not (0 <= neighbor < nz) or not {layer, neighbor} <= valid_layers:
                continue
            before = sample_angle(point, neighbor)
            after = sample_angle(point, layer)
            gradient = abs(np.arctan2(np.sin(after - before), np.cos(after - before))) / z_spacing
            if np.isfinite(gradient):
                candidates.setdefault(side, []).append({
                    "line_id": line_id,
                    "side": side,
                    "layer": layer,
                    "neighbor_layer": neighbor,
                    "circular_gradient": float(gradient),
                })

    selected = []
    for group in candidates.values():
        # Paired in/out lines can terminate in neighboring layers. Match ends
        # by depth proximity, requiring overlapping BL extents and opposite
        # chirality labels when supplied. Never compare unrelated disjoint BLs.
        pairs = []
        for index, first in enumerate(group):
            for second in group[index + 1:]:
                a, b = first["line_id"], second["line_id"]
                if line_types is not None and line_types.get(a) == line_types.get(b):
                    continue
                if max(paths[a][0, 2], paths[b][0, 2]) > min(paths[a][-1, 2], paths[b][-1, 2]):
                    continue
                pairs.append((abs(first["layer"] - second["layer"]), first, second))
        paired = set()
        for _, first, second in sorted(pairs, key=lambda item: item[0]):
            if first["line_id"] in paired or second["line_id"] in paired:
                continue
            paired.update((first["line_id"], second["line_id"]))
            ranked = sorted((first, second), key=lambda item: item["circular_gradient"], reverse=True)
            if not np.isclose(ranked[0]["circular_gradient"], ranked[1]["circular_gradient"]):
                selected.append(ranked[0])
    return selected


def _extend_bloch_line_to_voxel_faces(points):
    """Extend a layer-center BL path by half a voxel at each end."""

    points = np.asarray(points, dtype=float)
    bottom, top = points[0].copy(), points[-1].copy()
    bottom[2] -= 0.5
    top[2] += 0.5
    return np.vstack((bottom, points, top))


def _depth_from_zbuffer(zbuffer, camera):
    """Convert normalized OpenGL depth to positive camera-space distance."""

    zbuffer = np.asarray(zbuffer, dtype=float)
    near, far = camera.clipping_range
    if camera.parallel_projection:
        depth = near + zbuffer * (far - near)
    else:
        depth = 2 * near * far / (far + near - (2 * zbuffer - 1) * (far - near))
    return np.where(zbuffer >= 1.0, np.inf, depth)


def _capture_bloch_depth(plotter):
    """Read depth directly, avoiding older PyVista parallel-depth conversion."""

    from vtkmodules.vtkRenderingCore import vtkWindowToImageFilter
    from vtkmodules.util.numpy_support import vtk_to_numpy

    capture = vtkWindowToImageFilter()
    capture.SetInput(plotter.ren_win)
    capture.ReadFrontBufferOff()
    capture.SetInputBufferTypeToZBuffer()
    capture.ShouldRerenderOff()
    capture.Update()
    output = capture.GetOutput()
    width, height, _ = output.GetDimensions()
    # VTK images start at the bottom-left; screenshot arrays start at the top.
    zbuffer = vtk_to_numpy(output.GetPointData().GetScalars()).reshape(height, width)[::-1]
    return _depth_from_zbuffer(zbuffer, plotter.camera)


def _render_bloch_pass(camera, meshes, *, window_size, color, outline_width=None):
    """Render isolated geometry with the scene camera and positive depth."""

    import pyvista as pv

    if not meshes:
        height, width = int(window_size[1]), int(window_size[0])
        return np.zeros((height, width, 4), dtype=np.uint8), np.full((height, width), np.inf)
    plotter = pv.Plotter(off_screen=True, window_size=window_size)
    try:
        plotter.set_background("white")
        plotter.camera = camera.copy()
        for mesh in meshes:
            plotter.add_mesh(mesh, color=color, opacity=1.0, lighting=False,
                             reset_camera=False)
            if outline_width is not None:
                plotter.add_silhouette(mesh, color="black", opacity=1.0,
                                       line_width=float(outline_width),
                                       feature_angle=None, decimate=0.0)
        plotter.reset_camera_clipping_range()
        rgba = plotter.screenshot(return_img=True, transparent_background=True)
        # Camera-space distances remain comparable across passes with different
        # clipping ranges; normalized OpenGL depth does not.
        depth = _capture_bloch_depth(plotter)
        return rgba, depth
    finally:
        plotter.close()


def _composite_bloch_visibility(scene, shell_depth, lines, line_depth, points, point_depth,
                                *, hidden_opacity=0.25, line_opacity=1.0, tolerance=1e-3):
    """Make shell-visible pixels opaque and occluded pixels translucent.

    Visible BPs have priority over BLs. Hidden BPs never cover visible BLs;
    hidden geometry otherwise blends in depth order. Preserve screenshot alpha.
    """

    rgba = np.asarray(scene, dtype=float) / 255.0
    rgb_only = rgba.shape[2] == 3
    if rgb_only:
        rgba = np.dstack((rgba, np.ones(rgba.shape[:2])))
    lines = np.asarray(lines, dtype=float) / 255.0
    points = np.asarray(points, dtype=float) / 255.0
    line_present = (lines[..., 3] > 0) & np.isfinite(line_depth)
    point_present = (points[..., 3] > 0) & np.isfinite(point_depth)
    line_visible = line_present & (line_depth <= shell_depth + tolerance)
    point_visible = point_present & (point_depth <= shell_depth + tolerance)
    line_alpha = lines[..., 3] * np.where(line_visible, line_opacity, hidden_opacity) * line_present
    point_alpha = points[..., 3] * np.where(point_visible, 1.0, hidden_opacity) * point_present
    point_alpha[~point_visible & line_visible] = 0.0
    point_first = ~point_visible & (point_depth > line_depth)

    def over(destination, source, alpha):
        alpha = alpha[..., None]
        out_alpha = alpha + destination[..., 3:4] * (1 - alpha)
        premultiplied = (source[..., :3] * alpha
                         + destination[..., :3] * destination[..., 3:4] * (1 - alpha))
        out_rgb = np.divide(premultiplied, out_alpha, out=np.ones_like(premultiplied),
                            where=out_alpha > 0)
        return np.concatenate((out_rgb, out_alpha), axis=2)

    rgba = over(rgba, points, point_alpha * point_first)
    rgba = over(rgba, lines, line_alpha)
    rgba = over(rgba, points, point_alpha * ~point_first)
    if rgb_only:
        rgba = rgba[..., :3]
    return np.rint(np.clip(rgba, 0, 1) * 255).astype(np.uint8)


# TODO(refactor): Split shell construction, BL/arrow mesh generation, camera
# selection, rendering, and image cropping; group the many options into typed
# configuration objects.
def render_domain_transition_3d(
    domains_chron,
    domain_id: int,
    *,
    frame_indices: Sequence[int] | None = None,
    domain_frames: Sequence[tuple[int, int]] | None = None,
    state_sequence=(2, 3, 1),
    window_size=(700, 700),
    cmap="hsv",
    azimuth=-60,
    elevation=24,
    zoom=1.15,
    show_scalar_bar=False,
    center_domain=True,
    show_domain_axes=True,
    domain_axes=("x", "y", "z"),
    domain_axes_scale=1.725,
    domain_axes_xy_scale=2 / 3,
    domain_axes_font_size=28,
    domain_axes_shaft_radius=0.018,
    domain_axes_tip_radius=0.055,
    crop_white_space=True,
    crop_padding=0.04,
    camera_axes_weight=0.75,
    shared_camera_framing=True,
    auto_scale_domain_axes=True,
    domain_axes_view_fraction=0.98,
    domain_axes_label_margin=0.12,
    domain_axes_z_height_factor=1.2,
    show_reference_planes=True,
    reference_planes=("xy", "xz", "yz"),
    reference_plane_scale=1.0,
    reference_plane_opacity=0.035,
    reference_grid_opacity=0.20,
    reference_grid_resolution=8,
    reference_grid_spacing=5.0,
    reference_plane_color="#B8BDC5",
    show_bloch_lines=True,
    bloch_line_color="black",
    bloch_line_opacity=1.0,
    bloch_line_radius=0.45,
    bloch_line_surface_offset=0.0,
    bloch_line_radial_aspect=2.0,
    bloch_line_project_to_surface=True,
    bloch_line_smoothing_sigma=1.0,
    bloch_line_spline_points=80,
    bloch_line_layer_limits=None,
    show_bloch_points=True,
    bloch_point_radius=None,
    bloch_point_outline=True,
    bloch_point_outline_width=1.5,
    bloch_hidden_opacity=0.25,
    surface_smoothing_iterations=20,
    surface_smoothing_pass_band=0.1,
    surface_boundary_smoothing=False,
    ovf_directory=None,
    ovf_pattern="m*.ovf",
    show_magnetization_arrows=False,
    transparent_background=True,
    magnetization_arrow_count=28,
    magnetization_arrow_length=5.0,
    magnetization_arrow_shaft_radius=0.035,
    magnetization_arrow_tip_radius=0.10,
    magnetization_arrow_tip_length=0.25,
    magnetization_arrow_color="black",
    magnetization_arrow_opacity=0.45,
    magnetization_arrow_surface_offset=0.6,
    magnetization_arrow_lighting=False,
    magnetization_arrow_snap_to_shell=True,
    magnetization_arrow_dw_to_ovf_axes=(0, 1, 2),
    magnetization_arrow_dw_to_pyvista_axes=(1, 0, 2),
    magnetization_arrow_vector_to_pyvista_axes=(1, 0, 2),
):
    """Render selected states of one chronology domain as PyVista images.

    The shell is extracted from the filled core mask using the same grid,
    contour, sampling, and HSV angle-coloring path as ``tracker_movie``.
    Helicity is reconstructed spatially from ragged contour samples. BL paths
    and the shell reach voxel faces at z=-0.5 and z=Nz-0.5 (voxel coordinates).

    ``show_bloch_points`` adds opaque white spheres to inferred singular ends
    of partial BL pairs, selecting the larger circular helicity gradient across
    each interior BL/non-BL layer boundary. Tied, unpaired, or missing-layer
    comparisons are omitted. ``bloch_point_radius`` is in rendering voxel units;
    ``None`` uses the BL ellipse's major semiaxis. These are heuristic markers,
    not a topological singularity test. Disabling BLs also disables their markers.
    A BL confined to one layer is replaced by one white sphere at its layer
    center, using the same radius and visibility controls.
    ``bloch_line_layer_limits`` optionally maps absolute simulation frames to
    inclusive (minimum, maximum) z-layer limits for rendered BL samples only.
    BL/BP pixels visible in front of the shell are opaque by default; pixels
    behind the shell use ``bloch_hidden_opacity`` (X-ray rendering). Only visible
    BP pixels have foreground priority over BLs. ``bloch_line_opacity`` controls
    visible BL opacity. ``bloch_point_outline`` adds a black camera-following
    silhouette; ``bloch_point_outline_width`` controls its width in pixels.

    ``frame_indices`` are chronology-list indices, not absolute frame numbers.
    When omitted, the first ordered Type-II/III/I sequence is selected.
    ``domain_frames`` alternatively selects (domain ID, chronology index)
    pairs across several domains, sharing axes, planes, and camera framing.
    These domains must have the same simulation grid and voxel spacing.
    ``domain_axes`` selects labelled arrows from ("x", "y", "z");
    ``reference_planes`` selects grids from ("xy", "xz", "yz"). Empty
    selections hide the corresponding geometry, as do the show_* flags.
    ``reference_plane_scale`` uniformly scales axes and grids.
    """

    import pyvista as pv
    from .tracker_movie import angle_to_rgb

    if domain_id not in domains_chron:
        available = list(domains_chron)[:12]
        raise KeyError(f"Domain {domain_id} is not present; available IDs include {available}")
    domain = domains_chron[domain_id]
    axis_names = tuple(domain_axes)
    plane_names = ((reference_planes,) if isinstance(reference_planes, str)
                   else tuple(reference_planes))
    if len(set(axis_names)) != len(axis_names) or any(name not in ("x", "y", "z") for name in axis_names):
        raise ValueError("domain_axes must contain distinct names from ('x', 'y', 'z')")
    if len(set(plane_names)) != len(plane_names) or any(name not in ("xy", "xz", "yz") for name in plane_names):
        raise ValueError("reference_planes must contain distinct names from ('xy', 'xz', 'yz')")
    axis_indices = np.array([("x", "y", "z").index(name) for name in axis_names], dtype=int)
    show_domain_axes = bool(show_domain_axes and axis_names)
    show_reference_planes = bool(show_reference_planes and plane_names)
    framing_axes = set(axis_names) if show_domain_axes else set()
    if show_reference_planes:
        framing_axes.update("".join(plane_names))
    framing_indices = np.array([i for i, name in enumerate(("x", "y", "z"))
                                if name in framing_axes], dtype=int)
    shape = tuple(int(value) for value in domain.shape)
    voxel_nm = tuple(float(value) * 1e9 for value in domain.voxel)
    reference_plane_scale = float(reference_plane_scale)
    if not np.isfinite(reference_plane_scale) or reference_plane_scale <= 0:
        raise ValueError("reference_plane_scale must be finite and positive")
    point_radius = (
        float(bloch_line_radius) * np.sqrt(max(float(bloch_line_radial_aspect), 1.0))
        if bloch_point_radius is None else float(bloch_point_radius)
    )
    if not np.isfinite(point_radius) or point_radius <= 0:
        raise ValueError("bloch_point_radius must be finite and positive")
    for name, opacity in (("bloch_hidden_opacity", bloch_hidden_opacity),
                          ("bloch_line_opacity", bloch_line_opacity)):
        if not np.isfinite(float(opacity)) or not 0 <= float(opacity) <= 1:
            raise ValueError(f"{name} must be between 0 and 1")
    frames = np.asarray(domain.frames, dtype=int)
    types = list(domain.type)
    if domain_frames is None:
        selected = list(frame_indices) if frame_indices is not None else _select_state_indices(types, state_sequence=state_sequence)
        selections = [(domain_id, index) for index in selected]
    else:
        if frame_indices is not None:
            raise ValueError("Select frames with either frame_indices or domain_frames")
        selections = list(domain_frames)
        selected = [index for _, index in selections]
    if not selections:
        raise ValueError("At least one domain frame must be selected")
    for selected_id, index in selections:
        selected_domain = domains_chron[selected_id]
        if index < 0 or index >= len(selected_domain.frames):
            raise IndexError(f"Chronology index {index} is outside domain {selected_id}")
        if tuple(selected_domain.shape) != shape or not np.allclose(
            np.asarray(selected_domain.voxel) * 1e9, voxel_nm,
        ):
            raise ValueError("Shared rendering requires matching simulation grids and voxel spacing")

    def smooth_shell_geometry(shell):
        """Apply configured Taubin smoothing to a shell mesh."""

        iterations = int(surface_smoothing_iterations)
        if iterations <= 0:
            return shell
        return shell.smooth_taubin(
            n_iter=iterations,
            pass_band=float(surface_smoothing_pass_band),
            boundary_smoothing=bool(surface_boundary_smoothing),
            feature_smoothing=False,
            normalize_coordinates=True,
        )

    def bloch_line_meshes(frame_index, recenter_shifts, shell_surface, gamma_volume):
        """Build configured Bloch-line meshes for one chronology frame."""

        if not show_bloch_lines or frame_index >= len(getattr(domain, "bls", [])):
            return [], [], []
        bls = domain.bls[frame_index]
        if not hasattr(bls, "values"):
            return [], [], []
        frame_bps = domain.bps[frame_index] if frame_index < len(getattr(domain, "bps", [])) else []
        shift_y, shift_x = recenter_shifts

        def unwrap_periodic(values, period, target):
            """Unwrap periodic coordinates and shift them near a target."""

            values = np.asarray(values, dtype=float)
            if len(values) > 1:
                values = np.unwrap(values * (2 * np.pi / period)) * (period / (2 * np.pi))
            values += np.rint((target - np.mean(values)) / period) * period
            return values

        def coherent_layer_path(points):
            """Choose a minimum-displacement point path through depth layers."""

            """Choose one spatially continuous Bloch point per z layer.

            A tracked BL can contain more than one candidate point in a layer.
            Taking the first candidate makes a two-layer line jump between
            unrelated branches and renders it as two disconnected-looking
            end caps.  Minimize the cumulative in-plane displacement instead.
            """
            z_values = np.unique(points[:, 2])
            layers = [points[np.isclose(points[:, 2], z)] for z in z_values]
            if len(layers) == 1:
                return layers[0][:1]

            costs = np.zeros(len(layers[0]), dtype=float)
            predecessors = []
            for previous, current in zip(layers[:-1], layers[1:]):
                displacement = current[:, None, :2] - previous[None, :, :2]
                total_cost = np.sum(displacement**2, axis=2) + costs[None, :]
                best_previous = np.argmin(total_cost, axis=1)
                predecessors.append(best_previous)
                costs = total_cost[np.arange(len(current)), best_previous]

            selected = [int(np.argmin(costs))]
            for best_previous in reversed(predecessors):
                selected.append(int(best_previous[selected[-1]]))
            selected.reverse()
            return np.vstack([
                layer[index] for layer, index in zip(layers, selected)
            ])

        def elliptical_tube(centerline, sides=12):
            """Build an elliptical tube mesh around a 3D centerline."""

            centerline = np.asarray(centerline, dtype=float)
            tangents = np.gradient(centerline, axis=0)
            tangent_norms = np.linalg.norm(tangents, axis=1, keepdims=True)
            tangents = np.divide(tangents, tangent_norms, out=np.zeros_like(tangents), where=tangent_norms > 1e-12)

            major = np.column_stack((
                centerline[:, 0] - shape[1] / 2,
                centerline[:, 1] - shape[0] / 2,
                np.zeros(len(centerline)),
            ))
            # Keep the major axis radial while projecting it into the local
            # cross-section plane normal to the curve tangent.
            major -= np.sum(major * tangents, axis=1, keepdims=True) * tangents
            major_norms = np.linalg.norm(major, axis=1, keepdims=True)
            fallback = np.cross(tangents, np.array([0.0, 0.0, 1.0]))
            fallback_norms = np.linalg.norm(fallback, axis=1, keepdims=True)
            fallback = np.divide(fallback, fallback_norms, out=np.zeros_like(fallback), where=fallback_norms > 1e-12)
            major = np.where(major_norms > 1e-12, major, fallback)
            major_norms = np.linalg.norm(major, axis=1, keepdims=True)
            major = np.divide(major, major_norms, out=np.zeros_like(major), where=major_norms > 1e-12)
            minor = np.cross(tangents, major)
            minor_norms = np.linalg.norm(minor, axis=1, keepdims=True)
            minor = np.divide(minor, minor_norms, out=np.zeros_like(minor), where=minor_norms > 1e-12)

            aspect = max(float(bloch_line_radial_aspect), 1.0)
            major_radius = float(bloch_line_radius) * np.sqrt(aspect)
            minor_radius = float(bloch_line_radius) / np.sqrt(aspect)
            angles = np.linspace(0, 2 * np.pi, int(sides), endpoint=False)
            rings = (
                centerline[:, None, :]
                + major_radius * np.cos(angles)[None, :, None] * major[:, None, :]
                + minor_radius * np.sin(angles)[None, :, None] * minor[:, None, :]
            )
            surface_points = rings.reshape(-1, 3)
            faces = []
            n_sides = len(angles)
            for row in range(len(centerline) - 1):
                for side in range(n_sides):
                    next_side = (side + 1) % n_sides
                    faces.extend((
                        4,
                        row * n_sides + side,
                        row * n_sides + next_side,
                        (row + 1) * n_sides + next_side,
                        (row + 1) * n_sides + side,
                    ))
            faces.extend((n_sides, *range(n_sides - 1, -1, -1)))
            last_ring = (len(centerline) - 1) * n_sides
            faces.extend((n_sides, *(last_ring + side for side in range(n_sides))))
            return pv.PolyData(surface_points, np.asarray(faces, dtype=np.int64))

        paths = {}
        for line_id, bl in bls.items():
            positions = []
            for bp_index in bl.get("bp_indices", []):
                try:
                    position = np.asarray(frame_bps[int(bp_index)][0], dtype=float)
                except (IndexError, KeyError, TypeError, ValueError):
                    continue
                if position.size >= 3 and np.all(np.isfinite(position[:3])):
                    positions.append(position[:3])
            if not positions:
                position = np.asarray(bl.get("position", []), dtype=float)
                extent = np.asarray(bl.get("z_extent", []), dtype=float)
                if position.size >= 2 and extent.size >= 2:
                    positions = [
                        np.array([position[0], position[1], extent[0]]),
                        np.array([position[0], position[1], extent[1]]),
                    ]
            if not positions:
                continue

            points = np.asarray(positions, dtype=float)
            if bloch_line_layer_limits is not None:
                limits = bloch_line_layer_limits.get(int(frames[frame_index]))
                if limits is not None:
                    points = points[(points[:, 2] >= limits[0]) &
                                    (points[:, 2] <= limits[1])]
                    if not len(points):
                        continue
            points = points[np.argsort(points[:, 2], kind="stable")]
            # Stored Bloch points are (x, y, z); shell coordinates are also
            # (x, y, z), while mask recentering was applied as (shift_y, shift_x).
            points[:, 0] = unwrap_periodic(points[:, 0] + shift_x, shape[1], shape[1] / 2)
            points[:, 1] = unwrap_periodic(points[:, 1] + shift_y, shape[0], shape[0] / 2)
            points = coherent_layer_path(points)
            paths[line_id] = points

        gamma_layers = domain.gamma[frame_index]
        valid_layers = [
            layer for layer, values in enumerate(gamma_layers if gamma_layers is not None else [])
            if values is not None and np.any(np.isfinite(np.asarray(values, dtype=float)))
        ]
        point_ends = _select_bloch_point_endpoints(
            paths, gamma_volume, valid_layers=valid_layers, z_spacing=voxel_nm[2],
            line_types={line_id: bl.get("type") for line_id, bl in bls.items()}
            if all(bl.get("type") is not None for bl in bls.values()) else None,
        ) if show_bloch_points else []
        meshes, point_meshes = [], []
        for line_id, points in paths.items():
            points = points.copy()
            if bloch_line_project_to_surface and shell_surface.n_points:
                layer_centers = points[:, 2].copy()
                _, points = shell_surface.find_closest_cell(
                    points,
                    return_closest_point=True,
                )
                points = np.asarray(points, dtype=float).copy()
                points[:, 2] = layer_centers
            if len(points) == 1:
                # A collapsed BL is represented by one BP sphere, rather than
                # a tube or separate spheres at its two voxel faces.
                point_ends = [end for end in point_ends if end["line_id"] != line_id]
                if show_bloch_points:
                    center = points[0].copy()
                    radial = center[:2] - np.array([shape[1] / 2, shape[0] / 2])
                    radial_norm = np.linalg.norm(radial)
                    if radial_norm > 1e-12:
                        center[:2] += float(bloch_line_surface_offset) * radial / radial_norm
                    point_meshes.append(pv.Sphere(radius=point_radius, center=center,
                                                 theta_resolution=32, phi_resolution=24))
                    point_ends.append({
                        "line_id": line_id,
                        "side": "single_layer",
                        "layer": int(round(center[2])),
                        "position": tuple(float(value) for value in center),
                    })
                continue
            smoothing_sigma = float(bloch_line_smoothing_sigma)
            if smoothing_sigma > 0 and len(points) > 2:
                from scipy.ndimage import gaussian_filter1d

                points[:, 0] = gaussian_filter1d(points[:, 0], smoothing_sigma, mode="nearest")
                points[:, 1] = gaussian_filter1d(points[:, 1], smoothing_sigma, mode="nearest")
            points = _extend_bloch_line_to_voxel_faces(points)
            if bloch_line_project_to_surface:
                # Snap ends to the shell at their voxel face, preserving depth.
                for endpoint in (0, -1):
                    section = shell_surface.slice(normal=(0, 0, 1), origin=points[endpoint])
                    if section.n_cells:
                        _, closest = section.find_closest_cell(points[endpoint], return_closest_point=True)
                        points[endpoint, :2] = np.asarray(closest)[:2]
            if np.allclose(points[0], points[-1]):
                continue
            curve = pv.Spline(points, n_points=max(int(bloch_line_spline_points), len(points), 4))
            centerline = np.asarray(curve.points, dtype=float).copy()
            centerline[:, 2] = np.clip(centerline[:, 2], points[0, 2], points[-1, 2])
            # Vertical end tangents give flat tube caps flush with voxel faces.
            centerline[1, :2] = centerline[0, :2]
            centerline[-2, :2] = centerline[-1, :2]
            radial = centerline[:, :2] - np.array([shape[1] / 2, shape[0] / 2])
            radial_norm = np.linalg.norm(radial, axis=1, keepdims=True)
            radial_unit = np.divide(
                radial,
                radial_norm,
                out=np.zeros_like(radial),
                where=radial_norm > 1e-12,
            )
            centerline[:, :2] += float(bloch_line_surface_offset) * radial_unit
            meshes.append(elliptical_tube(centerline))
            for end in point_ends:
                if end["line_id"] != line_id:
                    continue
                center = centerline[0 if end["side"] == "bottom" else -1].copy()
                point_meshes.append(pv.Sphere(radius=point_radius, center=center,
                                             theta_resolution=32, phi_resolution=24))
                end["position"] = tuple(float(value) for value in center)
        return meshes, point_meshes, point_ends

    prepared = []
    shared_axes_length = 1.0
    for selected_id, frame_index in selections:
        domain = domains_chron[selected_id]
        mask = _domain_core_mask(domain, frame_index)
        dw_mask = _domain_dw_mask(domain, frame_index)
        gamma_volume = _gamma_volume_from_contours(domain, frame_index, mask)
        recenter_shifts = (0, 0)
        if center_domain:
            centers = getattr(domain, "properties", {}).get("center", [])
            if frame_index < len(centers):
                center = np.asarray(centers[frame_index], dtype=float)
                if center.size >= 2 and np.all(np.isfinite(center[:2])):
                    shifts = (
                        # Stored centers are (x, y), while masks are indexed
                        # (row=y, column=x).
                        int(np.rint(shape[0] / 2 - center[1])),
                        int(np.rint(shape[1] / 2 - center[0])),
                    )
                    recenter_shifts = shifts
                    mask = np.roll(mask, shifts, axis=(0, 1))
                    dw_mask = np.roll(dw_mask, shifts, axis=(0, 1))
                    gamma_volume = np.roll(gamma_volume, shifts, axis=(0, 1))

        occupied = np.argwhere(mask)
        if occupied.size:
            spans = np.ptp(occupied, axis=0).astype(float)
            # The origin is at the bottom-center: x/y need half a span, while
            # z must traverse the full bubble height. One scalar keeps every
            # triad identical across the montage.
            required_length = max(0.5 * spans[0], 0.5 * spans[1], spans[2], 1.0)
            shared_axes_length = max(shared_axes_length, float(domain_axes_scale) * required_length)
        prepared.append((selected_id, frame_index, mask, dw_mask, gamma_volume, recenter_shifts))

    directions = np.eye(3)
    axis_lengths = shared_axes_length * np.array(
        [domain_axes_xy_scale, domain_axes_xy_scale, 1.0],
        dtype=float,
    )
    camera_vector = np.array(
        (
            np.cos(np.deg2rad(elevation)) * np.cos(np.deg2rad(azimuth)),
            np.cos(np.deg2rad(elevation)) * np.sin(np.deg2rad(azimuth)),
            np.sin(np.deg2rad(elevation)),
        ),
        dtype=float,
    )
    camera_vector /= np.linalg.norm(camera_vector)
    view_up = np.array((0.0, 0.0, 1.0))
    view_up -= np.dot(view_up, camera_vector) * camera_vector
    if np.linalg.norm(view_up) < 1e-8:
        view_up = np.array((0.0, 1.0, 0.0))
        view_up -= np.dot(view_up, camera_vector) * camera_vector
    view_up /= np.linalg.norm(view_up)
    view_right = np.cross(view_up, camera_vector)
    view_right /= np.linalg.norm(view_right)
    aspect = float(window_size[0]) / float(window_size[1])

    def camera_spec(shell):
        """Return shared camera framing geometry for a shell mesh."""

        bubble_focus = np.asarray(shell.center, dtype=float)
        xmin, xmax, ymin, ymax, zmin, zmax = shell.bounds
        origin = np.array([0.5 * (xmin + xmax), 0.5 * (ymin + ymax), zmin])
        endpoints = origin[None, :] + directions * axis_lengths[:, None]
        negative_xy_endpoints = origin[None, :] - directions[:2] * axis_lengths[:2, None]
        camera_bounds = np.array(shell.bounds, dtype=float)
        if framing_axes:
            points = np.vstack((origin, endpoints[framing_indices],
                                negative_xy_endpoints[[i for i in framing_indices if i < 2]]))
            camera_bounds[0::2] = np.minimum(camera_bounds[0::2], np.min(points, axis=0))
            camera_bounds[1::2] = np.maximum(camera_bounds[1::2], np.max(points, axis=0))
            camera_bounds[0::2] -= 0.12 * shared_axes_length
            camera_bounds[1::2] += 0.12 * shared_axes_length
        bound_corners = np.array([
            [x, y, z]
            for x in (camera_bounds[0], camera_bounds[1])
            for y in (camera_bounds[2], camera_bounds[3])
            for z in (camera_bounds[4], camera_bounds[5])
        ])
        relative_corners = bound_corners - bubble_focus
        axes_scale = max(
            np.max(np.abs(relative_corners @ view_up)),
            np.max(np.abs(relative_corners @ view_right)) / aspect,
        )
        shell_corners = np.array([
            [x, y, z]
            for x in (xmin, xmax)
            for y in (ymin, ymax)
            for z in (zmin, zmax)
        ])
        relative_shell = shell_corners - bubble_focus
        shell_scale = max(
            np.max(np.abs(relative_shell @ view_up)),
            np.max(np.abs(relative_shell @ view_right)) / aspect,
        )
        panel_scale = max(1.10 * shell_scale, float(camera_axes_weight) * axes_scale, 1.0)
        camera_distance = max(float(np.linalg.norm(np.ptp(bound_corners, axis=0))), 1.0) * 2.0
        return bubble_focus, origin, endpoints, tuple(camera_bounds), panel_scale, camera_distance, shell_scale

    preview_specs = []
    preview_shells = []
    for selected_id, frame_index, mask, _, _, _ in prepared:
        preview_mask = np.pad(np.transpose(mask, (2, 0, 1)).astype(float),
                              ((1, 1), (0, 0), (0, 0)), mode="edge")
        preview_grid = pv.ImageData(
            dimensions=preview_mask.shape[::-1],
            spacing=(1, 1, 1),
            origin=(0.0, 0.0, -1.0),
        )
        preview_grid.point_data["mask"] = preview_mask.flatten()
        preview_shell = smooth_shell_geometry(
            preview_grid.contour(isosurfaces=[0.5], scalars="mask")
        ).clip(normal=(0, 0, 1), origin=(0, 0, -0.5), invert=False).clip(
            normal=(0, 0, 1), origin=(0, 0, shape[2] - 0.5), invert=True,
        )
        if preview_shell.n_points == 0:
            raise ValueError(f"Domain {selected_id} frame index {frame_index} produced an empty contour mesh")
        preview_shells.append(preview_shell)
        preview_specs.append(camera_spec(preview_shell))

    # The bubble geometry and zoom define one shared FOV. The triad is then
    # fitted into that fixed screen-space box, not the other way around.
    shared_parallel_scale = max(1.10 * spec[6] for spec in preview_specs) / float(zoom)
    if auto_scale_domain_axes and framing_axes:
        vertical_limit = shared_parallel_scale * (1.0 - float(domain_axes_label_margin))
        horizontal_limit = vertical_limit * aspect
        multipliers = np.array([domain_axes_xy_scale, domain_axes_xy_scale, 1.0], dtype=float)
        maximum_base_length = np.inf

        def endpoint_limit(offset, slope, limit):
            """Return the positive travel limit along one projected direction."""

            if abs(slope) < 1e-12:
                return np.inf
            if slope > 0:
                return (limit - offset) / slope
            return (-limit - offset) / slope

        for bubble_focus, origin, *_ in preview_specs:
            relative_origin = origin - bubble_focus
            origin_horizontal = float(relative_origin @ view_right)
            origin_vertical = float(relative_origin @ view_up)
            for i in (i for i in framing_indices if i < 2):
                direction, multiplier = directions[i], multipliers[i]
                horizontal_slope = float(direction @ view_right) * multiplier
                vertical_slope = float(direction @ view_up) * multiplier
                for sign in (-1.0, 1.0):
                    maximum_base_length = min(
                        maximum_base_length,
                        endpoint_limit(origin_horizontal, sign * horizontal_slope, horizontal_limit),
                        endpoint_limit(origin_vertical, sign * vertical_slope, vertical_limit),
                    )
        if np.isfinite(maximum_base_length) and maximum_base_length > 0:
            shared_axes_length = float(domain_axes_view_fraction) * maximum_base_length
            axis_lengths = shared_axes_length * multipliers
    if domain_axes_z_height_factor is not None:
        maximum_bubble_height = max(float(shell.bounds[5] - shell.bounds[4]) for shell in preview_shells)
        axis_lengths[2] = float(domain_axes_z_height_factor) * maximum_bubble_height
    axis_lengths *= float(reference_plane_scale)
    shared_axes_length = float(np.max(axis_lengths))
    preview_specs = [camera_spec(shell) for shell in preview_shells]
    shared_camera_distance = max(spec[5] for spec in preview_specs)

    screenshots = []
    metadata = []
    for panel_index, (selected_id, frame_index, mask, dw_mask, gamma_volume, recenter_shifts) in enumerate(prepared):
        domain = domains_chron[selected_id]
        frames = np.asarray(domain.frames, dtype=int)
        types = list(domain.type)

        # Match tracker_movie.py's grid orientation and HSV rendering path.
        # Continue the end layers beyond their centers, then trim the open wall
        # at voxel faces. Padding prevents the contour from ending half a voxel
        # short of the physical simulation depth.
        mask_for_contour = np.pad(np.transpose(mask, (2, 0, 1)).astype(float),
                                  ((1, 1), (0, 0), (0, 0)), mode="edge")
        gamma_for_grid = np.pad(np.transpose(gamma_volume, (2, 0, 1)),
                               ((1, 1), (0, 0), (0, 0)), mode="edge")
        grid = pv.ImageData(
            dimensions=mask_for_contour.shape[::-1],
            spacing=(1, 1, 1),
            origin=(0.0, 0.0, -1.0),
        )
        grid.point_data["mask"] = mask_for_contour.flatten()
        grid.point_data["gamma"] = gamma_for_grid.flatten()
        rgb = angle_to_rgb(gamma_for_grid)
        grid.point_data["R"] = rgb[..., 0].reshape(-1)
        grid.point_data["G"] = rgb[..., 1].reshape(-1)
        grid.point_data["B"] = rgb[..., 2].reshape(-1)
        shell = smooth_shell_geometry(
            grid.contour(isosurfaces=[0.5], scalars="mask")
        ).clip(normal=(0, 0, 1), origin=(0, 0, -0.5), invert=False).clip(
            normal=(0, 0, 1), origin=(0, 0, shape[2] - 0.5), invert=True,
        ).sample(grid)
        if shell.n_points == 0:
            raise ValueError(f"Domain {selected_id} frame index {frame_index} produced an empty contour mesh")
        shell.point_data["colors"] = np.c_[shell["R"], shell["G"], shell["B"]]
        (
            bubble_focus,
            origin,
            endpoints,
            camera_bounds,
            panel_scale,
            panel_distance,
            _,
        ) = camera_spec(shell)

        plotter = pv.Plotter(off_screen=True, window_size=window_size)
        theme = pv.themes.DocumentProTheme()
        theme.font.family = "times"
        theme.font.size = 10
        plotter.theme = theme
        plotter.set_background("white")
        if show_reference_planes:
            x_length, y_length, z_length = axis_lengths
            plane_specs = (
                # x/y span their full ± ranges. Vertical planes stop at the
                # local z=0 bottom and rise to 1.2× the shared bubble height.
                (origin, (0, 0, 1), 2 * x_length, 2 * y_length),
                # For normals y/x, PyVista maps i_size to z and j_size to x/y.
                (origin + np.array([0.0, 0.0, 0.5 * z_length]),
                 (0, 1, 0), z_length, 2 * x_length),
                (origin + np.array([0.0, 0.0, 0.5 * z_length]),
                 (1, 0, 0), z_length, 2 * y_length),
            )
            for name, (center, normal, size_i, size_j) in zip(("xy", "xz", "yz"), plane_specs):
                if name not in plane_names:
                    continue
                if reference_grid_spacing is not None and float(reference_grid_spacing) > 0:
                    resolution_i = max(int(round(float(size_i) / float(reference_grid_spacing))), 1)
                    resolution_j = max(int(round(float(size_j) / float(reference_grid_spacing))), 1)
                else:
                    resolution_i = resolution_j = max(int(reference_grid_resolution), 1)
                plane = pv.Plane(
                    center=center,
                    direction=normal,
                    i_size=max(float(size_i), 1.0),
                    j_size=max(float(size_j), 1.0),
                    i_resolution=resolution_i,
                    j_resolution=resolution_j,
                )
                plotter.add_mesh(
                    plane,
                    color=reference_plane_color,
                    opacity=float(reference_plane_opacity),
                    lighting=False,
                    reset_camera=False,
                )
                plotter.add_mesh(
                    plane,
                    color=reference_plane_color,
                    opacity=float(reference_grid_opacity),
                    style="wireframe",
                    line_width=0.6,
                    lighting=False,
                    reset_camera=False,
                )
        plotter.add_mesh(
            shell,
            scalars="colors",
            rgb=True,
            show_scalar_bar=False,
            opacity=1,
            lighting=False,
            reset_camera=False,
        )
        if show_magnetization_arrows:
            if ovf_directory is None:
                warnings.warn(
                    "show_magnetization_arrows=True but ovf_directory is None; skipping arrows.",
                    stacklevel=2,
                )
            else:
                frame = int(frames[frame_index])
                ovf_path = _resolve_ovf_path_for_frame(
                    ovf_directory,
                    frame,
                    pattern=ovf_pattern,
                )
                if ovf_path is not None:
                    for arrow_mesh in _magnetization_arrow_meshes_from_ovf(
                        shell,
                        ovf_path,
                        shape=shape,
                        dw_mask=dw_mask,
                        recenter_shifts=recenter_shifts,
                        n_arrows=magnetization_arrow_count,
                        length=magnetization_arrow_length,
                        shaft_radius=magnetization_arrow_shaft_radius,
                        tip_radius=magnetization_arrow_tip_radius,
                        tip_length=magnetization_arrow_tip_length,
                        surface_offset=magnetization_arrow_surface_offset,
                        snap_to_shell=magnetization_arrow_snap_to_shell,
                        dw_to_ovf_axes=magnetization_arrow_dw_to_ovf_axes,
                        dw_to_pyvista_axes=magnetization_arrow_dw_to_pyvista_axes,
                        magnetization_to_pyvista_axes=magnetization_arrow_vector_to_pyvista_axes,
                    ):
                        plotter.add_mesh(
                            arrow_mesh,
                            color=magnetization_arrow_color,
                            opacity=float(magnetization_arrow_opacity),
                            lighting=bool(magnetization_arrow_lighting),
                            reset_camera=False,
                        )
        line_meshes, point_meshes, point_ends = bloch_line_meshes(
            frame_index, recenter_shifts, shell, gamma_volume,
        )

        if show_domain_axes:
            reference_length = max(float(np.min(axis_lengths)), np.finfo(float).eps)
            common_shaft_radius = float(domain_axes_shaft_radius) * reference_length
            common_tip_radius = float(domain_axes_tip_radius) * reference_length
            for axis_index, (direction, length, color) in enumerate(
                zip(directions, axis_lengths, ("#C44E52", "#55A868", "#4C72B0"))
            ):
                if axis_index not in axis_indices:
                    continue
                arrow_directions = (direction, -direction) if axis_index < 2 else (direction,)
                for arrow_direction in arrow_directions:
                    arrow = pv.Arrow(
                        start=origin,
                        direction=arrow_direction,
                        scale=float(length),
                        shaft_radius=common_shaft_radius / float(length),
                        tip_radius=common_tip_radius / float(length),
                        tip_length=0.20,
                    )
                    plotter.add_mesh(
                        arrow,
                        color=color,
                        lighting=False,
                        reset_camera=False,
                    )
            plotter.add_point_labels(
                endpoints[axis_indices],
                list(axis_names),
                font_size=domain_axes_font_size,
                text_color="black",
                show_points=False,
                shape=None,
                always_visible=True,
                reset_camera=False,
            )
        if show_scalar_bar and panel_index == len(selected) - 1:
            scalar_bar_args = {
                "title": "Helicity, γ (rad)",
                "n_labels": 0,
                "color": "black",
                "font_family": "times",
                "title_font_size": 10,
                "label_font_size": 10,
                "vertical": False,
                "position_x": 0.2,
                "position_y": 0.05,
                "width": 0.6,
                "height": 0.08,
            }
            annotations = {
                -np.pi: "−π",
                -np.pi / 2: "−π/2",
                0.0: "0",
                np.pi / 2: "π/2",
                np.pi: "π",
            }
            cloud = pv.PolyData(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
            cloud["gamma"] = np.array([-np.pi, np.pi])
            plotter.add_mesh(
                cloud,
                scalars="gamma",
                cmap=cmap,
                clim=(-np.pi, np.pi),
                opacity=0,
                lighting=False,
                reset_camera=False,
                show_scalar_bar=True,
                scalar_bar_args=scalar_bar_args,
                annotations=annotations,
            )
        parallel_scale = shared_parallel_scale if shared_camera_framing else panel_scale / float(zoom)
        camera_distance = shared_camera_distance if shared_camera_framing else panel_distance

        plotter.camera.enable_parallel_projection()
        plotter.camera.focal_point = bubble_focus
        plotter.camera.position = bubble_focus + camera_vector * camera_distance
        plotter.camera.up = view_up
        plotter.camera.parallel_scale = parallel_scale
        plotter.reset_camera_clipping_range()
        screenshot = plotter.screenshot(return_img=True, transparent_background=transparent_background)
        if line_meshes or point_meshes:
            _, shell_depth = _render_bloch_pass(
                plotter.camera, [shell], window_size=window_size, color="#808080",
            )
            line_image, line_depth = _render_bloch_pass(
                plotter.camera, line_meshes, window_size=window_size, color=bloch_line_color,
            )
            point_image, point_depth = _render_bloch_pass(
                plotter.camera, point_meshes, window_size=window_size, color="white",
                outline_width=bloch_point_outline_width if bloch_point_outline else None,
            )
            screenshot = _composite_bloch_visibility(
                screenshot, shell_depth, line_image, line_depth, point_image, point_depth,
                hidden_opacity=float(bloch_hidden_opacity), line_opacity=float(bloch_line_opacity),
            )
        screenshots.append(screenshot)
        plotter.close()
        metadata.append({
            "domain_id": selected_id,
            "frame_index": int(frame_index),
            "frame": int(frames[frame_index]),
            "type": int(types[frame_index]),
            "camera_parallel_scale": float(parallel_scale),
            "axis_lengths": tuple(float(value) for value in axis_lengths),
            "bloch_points": point_ends,
        })
    if crop_white_space:
        screenshots = _crop_shared_white_margin(screenshots, padding_fraction=float(crop_padding))
    return screenshots, metadata


def _bubble_montage_axes(fig, subplot_spec, count):
    """Use the transition figure's top-row spacing for bubble montages."""
    grid = subplot_spec.subgridspec(1, count)
    return [fig.add_subplot(grid[0, i]) for i in range(count)]


def _bubble_montage_colorbar(fig, axes, cmap="hsv"):
    """Attach the same helicity colorbar to Figure 1 and the transition row."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    scalar_mappable = ScalarMappable(norm=Normalize(-np.pi, np.pi), cmap=cmap)
    scalar_mappable.set_array([])
    colorbar = fig.colorbar(
        scalar_mappable, ax=axes, orientation="horizontal", location="bottom",
        fraction=0.07, pad=0.04, aspect=40,
        ticks=[-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi],
    )
    colorbar.set_ticklabels([r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"])
    colorbar.set_label(r"Helicity, $\gamma$ (rad)")
    return colorbar


def make_figure1(
    domains_chron,
    *,
    selections=None,
    domain_frames=None,
    ovf_directory=None,
    render_kwargs=None,
    figsize=(PRB_DOUBLE_COLUMN, 3.0),
    dpi=600,
    show_colorbar=True,
):
    """Three representative bubbles using the transition montage's top row.

    Defaults reproduce the four-state montage settings in plot_chron.ipynb,
    with Type-I/II/III representatives substituted and the summary row omitted.
    Selection pairs are (domain ID, chronology index), not absolute frames.
    ``render_kwargs`` overrides the shared renderer's options. No Figure-1-only
    camera, reference-frame scaling, mesh scaling, or cropping is applied.
    Returns (fig, axes), including structures, render_metadata, and colorbar.
    """
    if selections is not None and domain_frames is not None:
        raise ValueError("Supply selections or domain_frames, not both")
    if domain_frames is None:
        selections = ({"type-I": (23, 8), "type-II": (55, 17), "type-III": (75, 24)}
                      if selections is None else selections)
        domain_frames = tuple(selections[name] for name in ("type-I", "type-II", "type-III"))
    domain_frames = tuple(domain_frames)
    if len(domain_frames) != 3:
        raise ValueError("Figure 1 requires three domain/frame pairs in Type-I/II/III order")
    for expected_type, (domain_id, frame_index) in enumerate(domain_frames, start=1):
        domain = domains_chron[domain_id]
        if frame_index < 0 or frame_index >= len(domain.frames):
            raise IndexError(f"Chronology index {frame_index} is outside domain {domain_id}")
        if domain.type[frame_index] != expected_type:
            raise ValueError(f"Domain {domain_id} at chronology index {frame_index} is not Type {expected_type}")

    # These are the rendering overrides of the four-state notebook montage.
    # Everything else uses the same renderer defaults as make_figure6.
    options = dict(
        azimuth=-135, elevation=20, zoom=1,
        domain_axes_font_size=50, domain_axes_view_fraction=0.95,
        domain_axes_label_margin=0.05, reference_plane_opacity=0.035,
        reference_grid_opacity=0.80, reference_grid_resolution=8,
        reference_plane_scale=1.0, surface_smoothing_iterations=20,
        surface_smoothing_pass_band=0.05, bloch_line_radius=0.75,
        bloch_line_opacity=1, bloch_line_radial_aspect=2,
        bloch_line_surface_offset=0.0, bloch_line_smoothing_sigma=3.0,
        bloch_point_outline_width=4.0, bloch_hidden_opacity=0.5,
        ovf_directory=ovf_directory, show_magnetization_arrows=True,
        magnetization_arrow_count=256, magnetization_arrow_length=5.0,
        magnetization_arrow_shaft_radius=0.035, magnetization_arrow_tip_radius=0.10,
        magnetization_arrow_tip_length=0.25, magnetization_arrow_color="black",
        magnetization_arrow_opacity=0.45, magnetization_arrow_surface_offset=0.6,
        magnetization_arrow_lighting=False, magnetization_arrow_snap_to_shell=True,
        magnetization_arrow_dw_to_ovf_axes=(1, 0, 2),
        magnetization_arrow_dw_to_pyvista_axes=(1, 0, 2),
        magnetization_arrow_vector_to_pyvista_axes=(0, 1, 2),
    )
    options.update({} if render_kwargs is None else render_kwargs)
    if any(name in options for name in ("frame_indices", "state_sequence", "domain_frames")):
        raise ValueError("Use selections or domain_frames to select Figure 1 states")
    options["show_scalar_bar"] = False
    screenshots, metadata = render_domain_transition_3d(
        domains_chron, domain_frames[0][0], domain_frames=domain_frames, **options,
    )
    with plt.rc_context(PRB_RCPARAMS):
        fig = plt.figure(figsize=figsize, dpi=dpi, constrained_layout=True)
        grid = fig.add_gridspec(1, 1)
        panels = _bubble_montage_axes(fig, grid[0], 3)
        for panel, (ax, image, title) in enumerate(zip(
            panels, screenshots, ("Type I", "Type II", "Type III"),
        )):
            ax.imshow(image)
            ax.axis("off")
            ax.set_title(title)
            ax.text(0.02, 0.97, f"({chr(97 + panel)})", transform=ax.transAxes,
                    va="top", ha="left", fontweight="bold", zorder=1000, fontsize=10)
        colorbar = (_bubble_montage_colorbar(fig, panels, options.get("cmap", "hsv"))
                    if show_colorbar else None)
    return fig, {"structures": np.asarray(panels), "render_metadata": metadata,
                 "colorbar": colorbar}


# TODO(refactor): Replace the very large forwarded option list with panel and
# 3D-render configuration objects, then extract panel composition helpers.
def make_figure6(
    domains_chron,
    domain_id,
    *,
    frame_indices=None,
    state_sequence=(2, 3, 1),
    absolute_time=True,
    summary_time_after_nucleation=False,
    frame_to_time=0.25,
    montage_time_decimals=1,
    montage_time_sigfigs=None,
    azimuth=-60,
    elevation=24,
    zoom=1.15,
    field_values=None,
    field_start_mT=200.0,
    field_sweep_mT=100.0,
    field_n_frames=None,
    figsize=(PRB_DOUBLE_COLUMN, 4.7),
    dpi=300,
    render_kwargs=None,
    show_domain_axes=True,
    domain_axes_scale=1.725,
    domain_axes_xy_scale=2 / 3,
    domain_axes_font_size=28,
    domain_axes_shaft_radius=0.018,
    domain_axes_tip_radius=0.055,
    crop_white_space=True,
    crop_padding=0.04,
    camera_axes_weight=0.75,
    shared_camera_framing=True,
    auto_scale_domain_axes=True,
    domain_axes_view_fraction=0.98,
    domain_axes_label_margin=0.12,
    domain_axes_z_height_factor=1.2,
    show_reference_planes=True,
    reference_plane_scale=1.0,
    reference_plane_opacity=0.035,
    reference_grid_opacity=0.20,
    reference_grid_resolution=8,
    reference_grid_spacing=5.0,
    reference_plane_color="#B8BDC5",
    show_bloch_lines=True,
    bloch_line_color="black",
    bloch_line_opacity=1.0,
    bloch_line_radius=0.45,
    bloch_line_surface_offset=0.0,
    bloch_line_radial_aspect=2.0,
    bloch_line_project_to_surface=True,
    bloch_line_smoothing_sigma=1.0,
    bloch_line_spline_points=80,
    show_bloch_points=True,
    bloch_point_radius=None,
    bloch_point_outline=True,
    bloch_point_outline_width=1.5,
    bloch_hidden_opacity=0.25,
    surface_smoothing_iterations=20,
    surface_smoothing_pass_band=0.1,
    surface_boundary_smoothing=False,
    ovf_directory=None,
    ovf_pattern="m*.ovf",
    show_magnetization_arrows=False,
    magnetization_arrow_count=28,
    magnetization_arrow_length=5.0,
    magnetization_arrow_shaft_radius=0.035,
    magnetization_arrow_tip_radius=0.10,
    magnetization_arrow_tip_length=0.25,
    magnetization_arrow_color="black",
    magnetization_arrow_opacity=0.45,
    magnetization_arrow_surface_offset=0.6,
    magnetization_arrow_lighting=False,
    magnetization_arrow_snap_to_shell=True,
    magnetization_arrow_dw_to_ovf_axes=(0, 1, 2),
    magnetization_arrow_dw_to_pyvista_axes=(1, 0, 2),
    magnetization_arrow_vector_to_pyvista_axes=(1, 0, 2),
    show_colorbar=True,
    show_selected_domain_text=True,
    bl_xlim=None,
    bl_extent_xlim=None,
    bl_orientation_xlim=None,
    bl_orientation_min_deg=None,
    bl_orientation_unwrap=True,
    bl_orientation_ylim=None,
    bl_delta_signed=False,
    bl_delta_ylim=None,
    bl_summary_lw=1.2,
    bl_summary_alpha=0.8,
    bl_summary_background_lw_scale=0.7,
    bl_summary_background_alpha_scale=0.3,
    bl_summary_highlight_lw_scale=1.8,
    bl_summary_highlight_alpha=0.95,
    bl_extent_fill_alpha=0.15,
    bl_extent_background_fill_alpha=None,
    bl_extent_highlight_fill_alpha=None,
    bl_extent_background_fill_alpha_scale=0.3,
    bl_extent_highlight_fill_alpha_scale=1.5,
    bl_extent_highlight_zorder=None,
    bl_extent_marker_alpha=0.9,
    bl_extent_marker_size=10,
    bl_delta_legend=True,
    bl_delta_legend_loc="lower right",
    bl_delta_append_type1_zero_endpoint=True,
    bl_delta_type1_zero_endpoint="smaller",
    connect_orientation_gaps=False,
    orientation_max_gap_frames=5,
):
    """Assemble Figure 6 from a chronology dictionary.

    ``domains_chron`` maps global domain IDs to live ``DomainChron`` objects or
    objects returned by :func:`load_domains_chron_hdf5`. ``frame_indices`` are
    positions within the selected domain chronology, not absolute frame IDs.
    Set ``summary_time_after_nucleation=True`` to shift only the bottom summary
    plots so every trajectory starts at its own nucleation time. Rendered-state
    panel titles use the same time origin as the summary plots. Time labels use
    fixed decimal places by default; set ``montage_time_decimals=None`` to use
    ``montage_time_sigfigs`` formatting instead.
    For domain 75 at simulation frame 148, the PyVista panel limits BLs to
    layer 12 to exclude the misclassified layer-13 continuation. Chronology
    data and summary plots retain their original values.
    """

    render_kwargs = {} if render_kwargs is None else dict(render_kwargs)
    if show_colorbar:
        render_kwargs["show_scalar_bar"] = False
    else:
        render_kwargs.setdefault("show_scalar_bar", False)
    render_kwargs.setdefault("azimuth", azimuth)
    render_kwargs.setdefault("elevation", elevation)
    render_kwargs.setdefault("zoom", zoom)
    render_kwargs.setdefault("show_domain_axes", show_domain_axes)
    render_kwargs.setdefault("domain_axes_scale", domain_axes_scale)
    render_kwargs.setdefault("domain_axes_xy_scale", domain_axes_xy_scale)
    render_kwargs.setdefault("domain_axes_font_size", domain_axes_font_size)
    render_kwargs.setdefault("domain_axes_shaft_radius", domain_axes_shaft_radius)
    render_kwargs.setdefault("domain_axes_tip_radius", domain_axes_tip_radius)
    render_kwargs.setdefault("crop_white_space", crop_white_space)
    render_kwargs.setdefault("crop_padding", crop_padding)
    render_kwargs.setdefault("camera_axes_weight", camera_axes_weight)
    render_kwargs.setdefault("shared_camera_framing", shared_camera_framing)
    render_kwargs.setdefault("auto_scale_domain_axes", auto_scale_domain_axes)
    render_kwargs.setdefault("domain_axes_view_fraction", domain_axes_view_fraction)
    render_kwargs.setdefault("domain_axes_label_margin", domain_axes_label_margin)
    render_kwargs.setdefault("domain_axes_z_height_factor", domain_axes_z_height_factor)
    render_kwargs.setdefault("show_reference_planes", show_reference_planes)
    render_kwargs.setdefault("reference_plane_scale", reference_plane_scale)
    render_kwargs.setdefault("reference_plane_opacity", reference_plane_opacity)
    render_kwargs.setdefault("reference_grid_opacity", reference_grid_opacity)
    render_kwargs.setdefault("reference_grid_resolution", reference_grid_resolution)
    render_kwargs.setdefault("reference_grid_spacing", reference_grid_spacing)
    render_kwargs.setdefault("reference_plane_color", reference_plane_color)
    render_kwargs.setdefault("show_bloch_lines", show_bloch_lines)
    render_kwargs.setdefault("bloch_line_color", bloch_line_color)
    render_kwargs.setdefault("bloch_line_opacity", bloch_line_opacity)
    render_kwargs.setdefault("bloch_line_radius", bloch_line_radius)
    render_kwargs.setdefault("bloch_line_surface_offset", bloch_line_surface_offset)
    render_kwargs.setdefault("bloch_line_radial_aspect", bloch_line_radial_aspect)
    render_kwargs.setdefault("bloch_line_project_to_surface", bloch_line_project_to_surface)
    render_kwargs.setdefault("bloch_line_smoothing_sigma", bloch_line_smoothing_sigma)
    render_kwargs.setdefault("bloch_line_spline_points", bloch_line_spline_points)
    if domain_id == 75:
        # Figure-specific correction for the layer-13 in/out label switch.
        layer_limits = dict(render_kwargs.get("bloch_line_layer_limits") or {})
        layer_limits.setdefault(148, (12, 12))
        render_kwargs["bloch_line_layer_limits"] = layer_limits
    render_kwargs.setdefault("show_bloch_points", show_bloch_points)
    render_kwargs.setdefault("bloch_point_radius", bloch_point_radius)
    render_kwargs.setdefault("bloch_point_outline", bloch_point_outline)
    render_kwargs.setdefault("bloch_point_outline_width", bloch_point_outline_width)
    render_kwargs.setdefault("bloch_hidden_opacity", bloch_hidden_opacity)
    render_kwargs.setdefault("surface_smoothing_iterations", surface_smoothing_iterations)
    render_kwargs.setdefault("surface_smoothing_pass_band", surface_smoothing_pass_band)
    render_kwargs.setdefault("surface_boundary_smoothing", surface_boundary_smoothing)
    render_kwargs.setdefault("ovf_directory", ovf_directory)
    render_kwargs.setdefault("ovf_pattern", ovf_pattern)
    render_kwargs.setdefault("show_magnetization_arrows", show_magnetization_arrows)
    render_kwargs.setdefault("magnetization_arrow_count", magnetization_arrow_count)
    render_kwargs.setdefault("magnetization_arrow_length", magnetization_arrow_length)
    render_kwargs.setdefault("magnetization_arrow_shaft_radius", magnetization_arrow_shaft_radius)
    render_kwargs.setdefault("magnetization_arrow_tip_radius", magnetization_arrow_tip_radius)
    render_kwargs.setdefault("magnetization_arrow_tip_length", magnetization_arrow_tip_length)
    render_kwargs.setdefault("magnetization_arrow_color", magnetization_arrow_color)
    render_kwargs.setdefault("magnetization_arrow_opacity", magnetization_arrow_opacity)
    render_kwargs.setdefault("magnetization_arrow_surface_offset", magnetization_arrow_surface_offset)
    render_kwargs.setdefault("magnetization_arrow_lighting", magnetization_arrow_lighting)
    render_kwargs.setdefault("magnetization_arrow_snap_to_shell", magnetization_arrow_snap_to_shell)
    render_kwargs.setdefault("magnetization_arrow_dw_to_ovf_axes", magnetization_arrow_dw_to_ovf_axes)
    render_kwargs.setdefault("magnetization_arrow_dw_to_pyvista_axes", magnetization_arrow_dw_to_pyvista_axes)
    render_kwargs.setdefault("magnetization_arrow_vector_to_pyvista_axes", magnetization_arrow_vector_to_pyvista_axes)
    screenshots, metadata = render_domain_transition_3d(
        domains_chron,
        domain_id,
        frame_indices=frame_indices,
        state_sequence=state_sequence,
        **render_kwargs,
    )
    n_structures = len(screenshots)
    if not 3 <= n_structures <= 5:
        raise ValueError("Figure 6 expects 3 to 5 rendered states")

    fig = plt.figure(figsize=figsize, dpi=dpi, constrained_layout=True)
    gs = fig.add_gridspec(2, 1, height_ratios=(1.1, 1.0))
    trace_grid = gs[1].subgridspec(1, 2)
    render_axes = _bubble_montage_axes(fig, gs[0], n_structures)
    orientation_ax = fig.add_subplot(trace_grid[0, 0])
    height_ax = fig.add_subplot(trace_grid[0, 1])
    state_names = {1: "Type I", 2: "Type II", 3: "Type III", 0: "Partial depth"}
    summary_absolute_time = bool(absolute_time) and not bool(summary_time_after_nucleation)
    selected_domain = domains_chron[domain_id]
    selected_domain_frames = np.asarray(getattr(selected_domain, "frames", []), dtype=int)
    nucleation_frame = int(selected_domain_frames[0]) if selected_domain_frames.size else 0
    if montage_time_decimals is None:
        montage_time_sigfigs = 3 if montage_time_sigfigs is None else montage_time_sigfigs
        montage_time_sigfigs = max(1, int(montage_time_sigfigs))
        time_format = f".{montage_time_sigfigs}g"

        def format_time_label(value):
            """Format a time value with configured significant figures."""

            return format(float(value), time_format)

    else:
        montage_time_decimals = max(0, int(montage_time_decimals))

        def format_time_label(value):
            """Format a time value with a fixed number of decimal places."""

            rounded = round(float(value), montage_time_decimals)
            if rounded == 0:
                rounded = 0.0
            return f"{rounded:.{montage_time_decimals}f}"

    for panel, (ax, image, info) in enumerate(zip(render_axes, screenshots, metadata)):
        ax.imshow(image)
        ax.axis("off")
        state_label = state_names.get(info["type"], f"Type {info['type']}")
        frame = int(info["frame"])
        if summary_absolute_time:
            time_label = rf"$t = {format_time_label(frame * frame_to_time)}\ \mathrm{{ns}}$"
        else:
            time_label = (
                rf"$t-t_{{\mathrm{{nuc}}}} = "
                rf"{format_time_label((frame - nucleation_frame) * frame_to_time)}\ \mathrm{{ns}}$"
            )
        ax.set_title(rf"{state_label} · {time_label}")
        ax.text(
            0.02, 0.97, f"({chr(97 + panel)})",
            transform=ax.transAxes, va="top", ha="left",
            fontweight="bold", zorder=1000,
        )

    colorbar = (_bubble_montage_colorbar(fig, render_axes)
                if show_colorbar else None)

    plot_bl_height_over_time(
        height_ax,
        domains_chron,
        absolute_time=summary_absolute_time,
        frame_to_time=frame_to_time,
        lw=bl_summary_lw,
        lw2=bl_summary_lw,
        a=bl_summary_alpha,
        a2=bl_extent_fill_alpha,
        a3=bl_extent_marker_alpha,
        s=bl_extent_marker_size,
        legend=False,
        highlight_domain_ids=domain_id,
        background_lw_scale=bl_summary_background_lw_scale,
        background_alpha_scale=bl_summary_background_alpha_scale,
        highlight_lw_scale=bl_summary_highlight_lw_scale,
        highlight_alpha=bl_summary_highlight_alpha,
        highlight_zorder=bl_extent_highlight_zorder,
        fill_alpha=bl_extent_fill_alpha,
        background_fill_alpha=bl_extent_background_fill_alpha,
        highlight_fill_alpha=bl_extent_highlight_fill_alpha,
        background_fill_alpha_scale=bl_extent_background_fill_alpha_scale,
        highlight_fill_alpha_scale=bl_extent_highlight_fill_alpha_scale,
    )
    plot_bl_angular_delta_over_time(
        orientation_ax,
        domains_chron,
        absolute_time=summary_absolute_time,
        frame_to_time=frame_to_time,
        a=bl_summary_alpha,
        lw=bl_summary_lw,
        legend=bl_delta_legend,
        highlight_domain_ids=domain_id,
        signed=bl_delta_signed,
        delta_ylim=bl_delta_ylim if bl_delta_ylim is not None else bl_orientation_ylim,
        background_lw_scale=bl_summary_background_lw_scale,
        background_alpha_scale=bl_summary_background_alpha_scale,
        highlight_lw_scale=bl_summary_highlight_lw_scale,
        highlight_alpha=bl_summary_highlight_alpha,
        legend_loc=bl_delta_legend_loc,
        append_type1_zero_endpoint=bl_delta_append_type1_zero_endpoint,
        type1_zero_endpoint=bl_delta_type1_zero_endpoint,
    )
    trace_panel = chr(97 + n_structures)
    summary_label_bbox = {"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 1.4}
    orientation_ax.text(0.02, 0.96, f"({trace_panel})", transform=orientation_ax.transAxes,
                        va="top", ha="left", fontweight="bold", zorder=1000,
                        bbox=summary_label_bbox)
    height_ax.text(0.02, 0.96, f"({chr(ord(trace_panel) + 1)})", transform=height_ax.transAxes,
                   va="top", ha="left", fontweight="bold", zorder=1000,
                   bbox=summary_label_bbox)
    extent_limits = bl_extent_xlim if bl_extent_xlim is not None else bl_xlim
    orientation_limits = bl_orientation_xlim if bl_orientation_xlim is not None else bl_xlim
    if extent_limits is not None:
        height_ax.set_xlim(*extent_limits)
    if orientation_limits is not None:
        orientation_ax.set_xlim(*orientation_limits)
    if show_selected_domain_text:
        for ax in (height_ax, orientation_ax):
            ax.text(0.98, 0.96, f"selected domain {domain_id}", transform=ax.transAxes,
                    va="top", ha="right", fontsize=7)
    return fig, {
        "structures": np.asarray(render_axes, dtype=object),
        "bl_extent": height_ax,
        "bl_delta": orientation_ax,
        "bl_orientation": orientation_ax,
        "render_metadata": metadata,
        "colorbar": colorbar,
    }


# TODO(refactor): Separate data selection/scaling from panel rendering and group
# the plotting options into a Figure 7 configuration object.
def make_figure7(
    domains_chron,
    stats,
    *,
    energy_terms=("Zeeman_dw", "exch_dw", "demag_dw"),
    energy_labels=("Zeeman", "Exchange", "Demagnetization"),
    orientation="vertical",
    figsize=None,
    dpi=600,
    transition=False,
    frame_offset=16,
    skipII=False,
    skip_list=None,
    allcolors=True,
    avg_std=False,
    z_step_nm=3.2,
    sII=10,
    sIII=10,
    lwII=1.2,
    lwIII=1.2,
    aII=0.5,
    aIII=0.25,
    legend_panel=2,
    legend_loc="lower center",
    legend_bbox_to_anchor=None,
    energy_scale_exponent="auto",
    energy_y_scale=None,
    energy_y_unit_label=None,
    sharex=True,
    sharey=False,
    share_energy_ylim=False,
    panel_labels=None,
    grid=True,
    hspace=0.05,
    wspace=0.35,
    ylims=None,
):
    """Assemble Figure 7: domain-wall energy profiles through film depth.

    The default panels are the DW-integrated Zeeman, exchange, and
    demagnetization energies, using the existing chronology/statistics
    categorization in :func:`plot_energy_ratio_vs_z`. ``frame_offset`` is kept
    at the value used in the analysis notebook so the plotted energies are
    sampled after the Type-II to Type-III transition by default.

    ``energy_scale_exponent="auto"`` uses one shared order-of-magnitude scale
    across all panels. For example, ``energy_scale_exponent=-19`` divides every
    plotted energy by ``10**-19`` and labels the y axes in units of
    ``10^{-19} J``. Set ``share_energy_ylim=True`` to force the three panels to
    use the same y limits after scaling. Set ``orientation="horizontal"`` for
    a one-row, PRB double-column figure.
    ``lwII`` and ``lwIII`` set line widths in points for Type-II-only domains
    and domains that pass through Type III, respectively; ``sII`` and ``sIII``
    independently control scatter marker areas.
    """

    orientation = str(orientation).lower()
    if orientation not in {"vertical", "horizontal"}:
        raise ValueError("orientation must be 'vertical' or 'horizontal'")
    if figsize is None:
        figsize = (
            (PRB_SINGLE_COLUMN, 5.0)
            if orientation == "vertical"
            else (PRB_DOUBLE_COLUMN, 2.2)
        )

    if skip_list is None:
        skip_list = []
    energy_terms = tuple(energy_terms)
    if not energy_terms:
        raise ValueError("energy_terms must contain at least one energy key")
    if energy_labels is not None and len(energy_labels) != len(energy_terms):
        raise ValueError("energy_labels must have the same length as energy_terms")
    if energy_y_scale is None:
        energy_y_scale = _figure7_energy_y_scale(
            domains_chron,
            stats,
            energy_terms,
            energy_scale_exponent,
            transition=transition,
            frame_offset=frame_offset,
            skipII=skipII,
            skip_list=skip_list,
        )

    n_panels = len(energy_terms)
    nrows, ncols = (
        (n_panels, 1)
        if orientation == "vertical"
        else (1, n_panels)
    )
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=figsize,
        dpi=dpi,
        sharex=sharex,
        sharey=sharey,
        squeeze=False,
        constrained_layout=False,
    )
    axes = axes.ravel()
    if panel_labels is None:
        panel_labels = tuple(f"({chr(97 + i)})" for i in range(n_panels))
    if len(panel_labels) != n_panels:
        raise ValueError("panel_labels must have the same length as energy_terms")

    for index, (ax, term, label) in enumerate(zip(axes, energy_terms, panel_labels)):
        plt.sca(ax)
        plot_energy_ratio_vs_z(
            ax,
            domains_chron,
            stats,
            Enum=term,
            Edenom=None,
            legend=False,
            sII=sII,
            sIII=sIII,
            lwII=lwII,
            lwIII=lwIII,
            aII=aII,
            aIII=aIII,
            transition=transition,
            frame_offset=frame_offset,
            allcolors=allcolors,
            skipII=skipII,
            avg_std=avg_std,
            z_step_nm=z_step_nm,
            skip_list=skip_list,
            y_scale=energy_y_scale,
            y_unit_label=energy_y_unit_label,
        )
        ax.text(
            0.02,
            0.96,
            label,
            transform=ax.transAxes,
            fontsize=8,
            fontweight="bold",
            va="top",
            ha="left",
            zorder=99,
        )
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        ax.yaxis.get_offset_text().set_visible(False)
        if legend_panel is not None and index == int(legend_panel):
            handles, legend_labels = ax.get_legend_handles_labels()
            if handles:
                legend_kwargs = {
                    "loc": legend_loc,
                    "frameon": True,
                    "fontsize": 7,
                    "title": "Bubble type transitions",
                    "title_fontsize": 7,
                }
                if legend_bbox_to_anchor is not None:
                    legend_kwargs["bbox_to_anchor"] = legend_bbox_to_anchor
                ax.legend(handles, legend_labels, **legend_kwargs)
        if ylims is not None:
            if isinstance(ylims, dict):
                if term in ylims:
                    ax.set_ylim(*ylims[term])
            elif len(ylims) == 2 and np.isscalar(ylims[0]):
                ax.set_ylim(*ylims)
            else:
                ax.set_ylim(*ylims[index])
        style_prb_axes(ax, grid=grid)
        if orientation == "vertical" and index < n_panels - 1:
            ax.set_xlabel("")

    if share_energy_ylim and ylims is None:
        finite_limits = [
            ax.get_ylim()
            for ax in axes
            if np.all(np.isfinite(ax.get_ylim()))
        ]
        if finite_limits:
            ymin = min(limit[0] for limit in finite_limits)
            ymax = max(limit[1] for limit in finite_limits)
            for ax in axes:
                ax.set_ylim(ymin, ymax)

    if orientation == "vertical":
        fig.subplots_adjust(
            left=0.23, right=0.985, bottom=0.085, top=0.965,
            wspace=wspace, hspace=hspace,
        )
    else:
        fig.subplots_adjust(
            left=0.08, right=0.985, bottom=0.22, top=0.94,
            wspace=wspace, hspace=hspace,
        )
    return fig, axes


def _figure7_energy_y_scale(
    domains_chron,
    stats,
    energy_terms,
    energy_scale_exponent,
    *,
    transition=False,
    frame_offset=0,
    skipII=False,
    skip_list=None,
):
    """Resolve the shared Figure 7 energy scale from an exponent option."""

    if energy_scale_exponent is None:
        return None
    if isinstance(energy_scale_exponent, str):
        if energy_scale_exponent != "auto":
            raise ValueError("energy_scale_exponent must be an integer, None, or 'auto'")
        skip_set = set([] if skip_list is None else skip_list)
        values = []
        for domain_id, domain in domains_chron.items():
            if domain_id in skip_set or filter_domains(domain, min_frames=3, skipII=skipII):
                continue
            sample_index = int(frame_offset)
            if transition:
                transition_info = stats.get("transition_dict", {}).get(domain_id, {})
                transition_index = transition_info.get("t1")
                if transition_index is not None:
                    sample_index = int(transition_index) + int(frame_offset)
            for term in energy_terms:
                energy_key = f"E_{term}_z"
                if energy_key not in getattr(domain, "energy", {}):
                    continue
                energy_series = domain.energy[energy_key]
                if sample_index < 0 or sample_index >= len(energy_series):
                    continue
                trace = np.asarray(energy_series[sample_index], dtype=float).ravel()
                if trace.size:
                    values.append(trace[np.isfinite(trace)])
        finite = np.concatenate([value for value in values if value.size]) if values else np.array([])
        if not finite.size:
            return None
        max_abs = float(np.nanmax(np.abs(finite)))
        if max_abs <= 0:
            return None
        energy_scale_exponent = int(np.floor(np.log10(max_abs)))
    return float(10.0 ** int(energy_scale_exponent))
