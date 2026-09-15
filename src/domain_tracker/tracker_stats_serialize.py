"""Serialization helpers for cached domain statistics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


_FORMAT = "domain_tracker.statistics"
_VERSION = 1


def _stats_path(path):
    """Return a statistics path with an ``.npz`` suffix."""

    path = Path(path)
    return path if path.suffix == ".npz" else path.with_suffix(".npz")


def _encode(value, arrays):
    """Encode nested statistics into a JSON manifest plus named arrays."""

    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise TypeError("Statistics containing object-dtype arrays cannot be saved safely")
        name = f"array_{len(arrays):04d}"
        arrays[name] = value
        return {"kind": "ndarray", "name": name}
    if isinstance(value, np.generic):
        return _encode(value.item(), arrays)
    if isinstance(value, dict):
        return {"kind": "dict", "items": [[_encode(key, arrays), _encode(item, arrays)] for key, item in value.items()]}
    if isinstance(value, tuple):
        return {"kind": "tuple", "items": [_encode(item, arrays) for item in value]}
    if isinstance(value, list):
        return {"kind": "list", "items": [_encode(item, arrays) for item in value]}
    if value is None or isinstance(value, (bool, int, float, str)):
        return {"kind": "scalar", "value": value}
    raise TypeError(f"Unsupported statistics value: {type(value).__name__}")


def _decode(value, archive):
    """Reconstruct one encoded statistics value from an NPZ archive."""

    kind = value["kind"]
    if kind == "ndarray":
        return np.array(archive[value["name"]], copy=True)
    if kind == "dict":
        return {_decode(key, archive): _decode(item, archive) for key, item in value["items"]}
    if kind == "tuple":
        return tuple(_decode(item, archive) for item in value["items"])
    if kind == "list":
        return [_decode(item, archive) for item in value["items"]]
    if kind == "scalar":
        return value["value"]
    raise ValueError(f"Unknown statistics value kind: {kind!r}")


def save_domain_statistics(stats, path):
    """Save a ``compute_domain_statistics`` result as a compressed NPZ file.

    The archive is pickle-free and preserves NumPy arrays, nested dictionaries,
    integer dictionary keys, lists, tuples, and scalar values.

    Returns
    -------
    pathlib.Path
        The actual output path, including an added ``.npz`` suffix if needed.
    """

    output_path = _stats_path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    payload = _encode(stats, arrays)
    manifest = json.dumps({"format": _FORMAT, "version": _VERSION, "payload": payload})
    np.savez_compressed(output_path, __manifest__=np.asarray(manifest), **arrays)
    return output_path


def load_domain_statistics(path):
    """Load statistics written by :func:`save_domain_statistics`."""

    input_path = _stats_path(path)
    with np.load(input_path, allow_pickle=False) as archive:
        manifest = json.loads(str(archive["__manifest__"]))
        if manifest.get("format") != _FORMAT:
            raise ValueError(f"Not a domain_tracker statistics archive: {input_path}")
        if manifest.get("version") != _VERSION:
            raise ValueError(f"Unsupported statistics archive version: {manifest.get('version')}")
        stats = _decode(manifest["payload"], archive)
    if not isinstance(stats, dict):
        raise ValueError("Statistics archive payload is not a dictionary")
    return stats
