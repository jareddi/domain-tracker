"""
HDF5-based serialization for DomainChron objects.
Version-independent alternative to pickle for saving/loading domain chronology.
"""

import h5py
import json
import numpy as np
import pickle
from .tracker_utils import pack_mask, unpack_mask


def save_domains_chron_hdf5(domains_chron, filepath, compression='gzip', compression_opts=4):
    """
    Save DomainChron dictionary to HDF5 file (version-independent format).
    
    Parameters
    ----------
    domains_chron : dict
        Dictionary mapping domain_id -> DomainChron object
    filepath : str
        Output HDF5 file path
    compression : str
        HDF5 compression algorithm ('gzip', 'lzf', None)
    compression_opts : int
        Compression level (0-9 for gzip)
    """
    with h5py.File(filepath, 'w') as f:
        # Global metadata
        f.attrs['format_version'] = '1.0'
        f.attrs['creator'] = 'domain_tracker'
        
        for domain_id, domain_chron in domains_chron.items():
            # Convert None to 'None' for HDF5 group naming
            group_name = f'domain_{domain_id}' if domain_id is not None else 'domain_None'
            grp = f.create_group(group_name)
            
            # Metadata as attributes/datasets
            grp.attrs['shape'] = domain_chron.shape
            grp.attrs['voxel'] = domain_chron.voxel
            grp.attrs['family_ids'] = json.dumps(domain_chron.family_ids)
            grp.attrs['parent_ids'] = json.dumps(domain_chron.parent_ids)
            grp.attrs['child_ids'] = json.dumps(domain_chron.child_ids)
            grp.attrs['tags'] = json.dumps(domain_chron.tags)
            grp.attrs['type'] = json.dumps(domain_chron.type)
            grp.attrs['is_stripe'] = json.dumps(domain_chron.is_stripe)
            grp.attrs['normal_frame_indices'] = json.dumps(getattr(domain_chron, 'normal_frame_indices', []))
            final_normal_index = getattr(domain_chron, 'final_normal_index', None)
            grp.attrs['final_normal_index'] = -1 if final_normal_index is None else int(final_normal_index)
            grp.attrs['domain_id'] = str(domain_id)  # Store original domain_id value
            
            # Frames list
            grp.create_dataset('frames', data=np.array(domain_chron.frames), 
                             compression=compression, compression_opts=compression_opts)
            
            # Save packed masks (preserve optimization)
            _save_packed_masks(grp, 'core', domain_chron.core, compression, compression_opts)
            _save_packed_masks(grp, 'dw', domain_chron.dw, compression, compression_opts)

            # save per-layer data with explicit structure metadata for robust loading
            FIELD_SCHEMA = {
                "gamma": "ragged_3d",
                "rho": "ragged_3d",
                "q": "ragged_3d",
                "dw_width": "ragged_3d",

                "ws": "layer_scalar",

                "sigma0": "scalar",
                "sigma1": "scalar",

                "sigma0_dw": "surface_ragged",
                "sigma1_dw": "surface_ragged",
            }

            for field, structure in FIELD_SCHEMA.items():
                if hasattr(domain_chron, field):
                    _save_per_layer_data(
                        grp,
                        field,
                        getattr(domain_chron, field),
                        structure,
                        compression=compression,
                        compression_opts=compression_opts
                    )
            
            # Orientation tracking (optional)
            if hasattr(domain_chron, 'bl_orientations') and domain_chron.bl_orientations:
                bl_ori_grp = grp.create_group('bl_orientations')
                bl_ori_grp.create_dataset('values', data=np.array(domain_chron.bl_orientations),
                                        compression=compression, compression_opts=compression_opts)
            if hasattr(domain_chron, 'bl_orientations_by_type') and domain_chron.bl_orientations_by_type:
                bl_type_grp = grp.create_group('bl_orientations_by_type')
                for bl_type in ('in', 'out'):
                    values = domain_chron.bl_orientations_by_type.get(bl_type, [])
                    bl_type_grp.create_dataset(
                        bl_type,
                        data=np.asarray(values, dtype=float),
                        compression=compression,
                        compression_opts=compression_opts,
                    )
            if hasattr(domain_chron, 'bl_orientations_all') and domain_chron.bl_orientations_all:
                _save_json_per_frame(grp, 'bl_orientations_all', domain_chron.bl_orientations_all)
            
            # Complex structures (BPs, BLs) - store as JSON strings per frame (optional)
            if hasattr(domain_chron, 'bps') and domain_chron.bps:
                _save_json_per_frame(grp, 'bps', domain_chron.bps)
            if hasattr(domain_chron, 'bls') and domain_chron.bls:
                _save_json_per_frame(grp, 'bls', domain_chron.bls)
            
            # Properties dictionary (lists of values) (optional)
            if hasattr(domain_chron, 'properties') and domain_chron.properties:
                _save_dict_of_lists(grp, 'properties', domain_chron.properties, 
                                  compression, compression_opts)
            
            # Energy dictionary (lists of values) (optional)
            if hasattr(domain_chron, 'energy') and domain_chron.energy:
                _save_dict_of_lists(grp, 'energy', domain_chron.energy, 
                                  compression, compression_opts)


def load_domains_chron_hdf5(filepath):
    """
    Load DomainChron objects from HDF5 file.
    
    Parameters
    ----------
    filepath : str
        Input HDF5 file path
        
    Returns
    -------
    dict
        Dictionary mapping domain_id -> DomainChron object
    """
    domains_chron = {}
    
    with h5py.File(filepath, 'r') as f:
        if f.attrs.get('format_version') != '1.0':
            raise ValueError("Unsupported HDF5 format version")
        
        for key in f.keys():
            if not key.startswith('domain_'):
                continue
            
            # Extract domain ID from key - handle 'domain_None' and numeric keys
            id_part = key.replace('domain_', '')
            if id_part == 'None':
                domain_id = None
            else:
                try:
                    domain_id = int(id_part)
                except ValueError:
                    continue  # Skip if not a valid domain group
            
            grp = f[key]
            
            # Reconstruct DomainChron object as simple namespace
            dc = type('DomainChron', (), {})()
            
            # Metadata
            dc.shape = tuple(grp.attrs['shape'])
            dc.voxel = tuple(grp.attrs['voxel'])
            dc.family_ids = json.loads(grp.attrs['family_ids'])
            dc.parent_ids = json.loads(grp.attrs['parent_ids'])
            dc.child_ids = json.loads(grp.attrs['child_ids'])
            dc.tags = json.loads(grp.attrs['tags'])
            dc.type = json.loads(grp.attrs['type'])
            dc.is_stripe = json.loads(grp.attrs['is_stripe'])
            dc.normal_frame_indices = json.loads(grp.attrs.get('normal_frame_indices', '[]'))
            final_normal_index = int(grp.attrs.get('final_normal_index', -1))
            dc.final_normal_index = None if final_normal_index < 0 else final_normal_index
            
            # Frames
            dc.frames = list(grp['frames'][()])
            
            # Packed masks - preserve optimization
            dc.core = _load_packed_masks(grp, 'core')
            dc.dw = _load_packed_masks(grp, 'dw')
            
            # Per-layer data
            dc.gamma = _load_per_layer_data(grp, 'gamma')
            dc.ws = _load_per_layer_data(grp, 'ws')
            dc.rho = _load_per_layer_data(grp, 'rho')
            dc.q = _load_per_layer_data(grp, 'q')
            dc.dw_width = _load_per_layer_data(grp, 'dw_width')
            
            # Surface properties
            dc.sigma0 = _load_per_layer_data(grp, 'sigma0')
            dc.sigma1 = _load_per_layer_data(grp, 'sigma1')
            
            dc.sigma0_dw = _load_per_layer_data(grp, 'sigma0_dw')
            dc.sigma1_dw = _load_per_layer_data(grp, 'sigma1_dw')
            
            # Orientations (backward compatible - may not exist in older files)
            try:
                dc.bl_orientations = [float(v) for v in grp['bl_orientations/values'][()]]
            except KeyError:
                dc.bl_orientations = []
            try:
                dc.bl_orientations_by_type = {
                    bl_type: [float(v) for v in grp[f'bl_orientations_by_type/{bl_type}'][()]]
                    for bl_type in ('in', 'out')
                }
                dc.bl_orientation_in = dc.bl_orientations_by_type['in']
                dc.bl_orientation_out = dc.bl_orientations_by_type['out']
            except KeyError:
                dc.bl_orientations_by_type = {'in': [], 'out': []}
                dc.bl_orientation_in = []
                dc.bl_orientation_out = []
            dc.bl_orientations_all = _load_json_per_frame(grp, 'bl_orientations_all')
            
            # Complex structures
            dc.bps = _load_json_per_frame(grp, 'bps')
            dc.bls = _load_json_per_frame(grp, 'bls')
            
            # Dictionaries
            dc.properties = _load_dict_of_lists(grp, 'properties')
            dc.energy = _load_dict_of_lists(grp, 'energy')
            
            domains_chron[domain_id] = dc
    
    return domains_chron


def load_domains_chron(filepath):
    """
    Auto-detect format and load domains_chron (supports HDF5 and legacy pickle).
    
    Parameters
    ----------
    filepath : str
        File path (.h5, .hdf5, or .pkl/.pickle for legacy)
        
    Returns
    -------
    dict
        Dictionary mapping domain_id -> DomainChron object
        
    Notes
    -----
    For pickle files, convert to HDF5 for version-independent storage:
        >>> domains = load_domains_chron('old_file.pkl')
        >>> save_domains_chron_hdf5(domains, 'new_file.h5')
    """
    if filepath.endswith('.h5') or filepath.endswith('.hdf5'):
        return load_domains_chron_hdf5(filepath)
    elif filepath.endswith('.pkl') or filepath.endswith('.pickle'):
        # Legacy pickle support - load and convert
        with open(filepath, 'rb') as f:
            domains_chron = pickle.load(f)
        print(f"⚠ Loaded from pickle (legacy format). Convert to HDF5 for version independence:")
        print(f"  save_domains_chron_hdf5(domains_chron, '{filepath.replace('.pkl', '.h5').replace('.pickle', '.h5')}')")
        return domains_chron
    else:
        raise ValueError(
            f"Unsupported file format: {filepath}\n"
            "Supported formats:\n"
            "  - .h5 / .hdf5 (recommended - version-independent)\n"
            "  - .pkl / .pickle (legacy - supported for conversion only)"
        )


# ============================================================================
# Helper functions
# ============================================================================

def _save_packed_masks(group, name, masks_list, compression, compression_opts):
    """Save list of packed mask arrays as single consolidated dataset."""
    grp = group.create_group(name)
    
    # Determine if masks are actually packed or raw
    if not masks_list:
        return
    
    first_mask = masks_list[0]
    is_packed = hasattr(first_mask, 'dtype') and first_mask.dtype == np.uint8 and len(first_mask.shape) == 1
    
    # Consolidate all frame masks into one array for efficient I/O
    # Handle variable-sized packed masks by storing them with frame boundary markers
    if is_packed:
        # Already packed: store sizes + concatenated data
        sizes = np.array([len(m) for m in masks_list], dtype=np.int32)
        concatenated = np.concatenate(masks_list)
        
        grp.create_dataset('sizes', data=sizes)
        grp.create_dataset('data', data=concatenated, 
                          compression=compression, compression_opts=compression_opts)
        grp.attrs['format'] = 'packed_concatenated'
    else:
        # Store as array of arrays (for backward compatibility)
        for i, mask in enumerate(masks_list):
            dset = grp.create_dataset(f'frame_{i:04d}', data=mask,
                              compression=compression, compression_opts=compression_opts)
            dset.attrs['packed'] = True
            dset.attrs['dtype'] = 'uint8'


def _load_packed_masks(group, name):
    """Load list of packed mask arrays efficiently."""
    try:
        grp = group[name]
    except KeyError:
        return []
    
    # Check for new consolidated format
    try:
        format_type = grp.attrs.get('format', 'old')
    except (AttributeError, KeyError):
        format_type = 'old'
    
    if format_type == 'packed_concatenated':
        # New format: sizes + concatenated data
        sizes = np.array(grp['sizes'])
        concatenated = np.array(grp['data'])
        
        masks = []
        start = 0
        for size in sizes:
            masks.append(concatenated[start:start + size])
            start += size
        return masks
    else:
        # Old format: per-frame datasets
        masks = []
        for key in sorted(grp.keys()):
            if key.startswith('frame_'):
                masks.append(np.array(grp[key]))
        return masks


def _save_per_layer_data(group, name, data_list, structure,
                         compression=None, compression_opts=None):
    """
    Save data using explicit structure definition.

    structure ∈ {
        'scalar',           # [frame]
        'layer_scalar',     # [frame][layer]
        'ragged_3d',        # [frame][layer][contour]
        'surface_ragged'    # [frame][contour]
    }
    """

    grp = group.create_group(name)
    grp.attrs['structure'] = structure

    if not data_list:
        return

    # =========================================================
    # SCALAR: [frame]
    # =========================================================
    if structure == 'scalar':
        grp.create_dataset('data', data=np.array(data_list))
        return

    # =========================================================
    # LAYER SCALAR: [frame][layer]
    # =========================================================
    if structure == 'layer_scalar':
        normalized = []
        for frame in data_list:
            if frame is None:
                normalized.append([])
                continue
            normalized.append([np.nan if value is None else value for value in frame])
        grp.create_dataset('data', data=np.array(normalized))
        return

    # =========================================================
    # RAGGED 3D: [frame][layer][contour]
    # =========================================================
    if structure == 'ragged_3d':
        for fidx, frame in enumerate(data_list):
            fgrp = grp.create_group(f'frame_{fidx:04d}')
            if frame is None:
                continue
            for lidx, layer in enumerate(frame):
                if layer is None:
                    arr = np.array([], dtype=float)
                    fgrp.create_dataset(
                        f'layer_{lidx:03d}',
                        data=arr,
                        compression=compression,
                        compression_opts=compression_opts
                    )
                    continue
                arr = np.asarray(layer)
                if arr.ndim == 0:
                    raise ValueError(
                        f"{name} must be saved as ragged per-layer arrays, but "
                        f"frame {fidx}, layer {lidx} is scalar. Full gamma arrays "
                        "are required for point-weighted chirality ratios."
                    )
                fgrp.create_dataset(
                    f'layer_{lidx:03d}',
                    data=arr,
                    compression=compression,
                    compression_opts=compression_opts
                )
        return

    # =========================================================
    # SURFACE RAGGED: [frame][contour]
    # =========================================================
    if structure == 'surface_ragged':
        for fidx, frame in enumerate(data_list):
            if frame is None:
                frame = np.array([], dtype=float)
            grp.create_dataset(
                f'frame_{fidx:04d}',
                data=np.asarray(frame),
                compression=compression,
                compression_opts=compression_opts
            )
        return

    raise ValueError(f"Unknown structure type: {structure}")


def _load_per_layer_data(group, name):
    """
    Load data using stored structure metadata.
    """

    try:
        grp = group[name]
    except KeyError:
        return []

    if isinstance(grp, h5py.Dataset):
        data = np.array(grp)
        return list(data) if data.ndim > 0 else [data.item()]

    structure = grp.attrs.get('structure')
    if isinstance(structure, bytes):
        structure = structure.decode('utf-8')

    # Backward-compatible legacy layout: frame_*/layer_* groups without
    # explicit structure metadata.
    if structure is None and any(key.startswith('frame_') for key in grp.keys()):
        structure = 'ragged_3d'

    # =========================================================
    # SCALAR
    # =========================================================
    if structure == 'scalar':
        if 'data' not in grp:
            return []
        return list(np.array(grp['data']))

    # =========================================================
    # LAYER SCALAR
    # =========================================================
    if structure == 'layer_scalar':
        if 'data' not in grp:
            return []
        arr = np.array(grp['data'])
        return [list(arr[i]) for i in range(arr.shape[0])]

    # =========================================================
    # MULTILAYER
    # =========================================================
    # Backward-compatible optimized layout: [frame][layer] values
    # stored as one dense dataset.
    if structure == 'multilayer':
        if 'data' not in grp:
            return []
        arr = np.array(grp['data'])
        return [list(arr[i]) for i in range(arr.shape[0])]

    # =========================================================
    # SURFACE RAGGED
    # =========================================================
    if structure == 'surface_ragged':
        data_list = []
        for key in sorted(grp.keys()):
            data_list.append(np.array(grp[key]))
        return data_list

    # =========================================================
    # RAGGED 3D
    # =========================================================
    if structure == 'ragged_3d':
        data_list = []

        for fkey in sorted(grp.keys()):
            fgrp = grp[fkey]

            frame_data = []
            for lkey in sorted(fgrp.keys()):
                frame_data.append(np.array(fgrp[lkey]))

            data_list.append(frame_data)

        return data_list

    return []


def _save_json_per_frame(group, name, data_list):
    """Save complex structures (bps, bls) as JSON strings per frame."""
    grp = group.create_group(name)
    for frame_idx, data in enumerate(data_list):
        json_str = json.dumps(data, default=str)
        grp.create_dataset(f'frame_{frame_idx:04d}', data=json_str, 
                          dtype=h5py.string_dtype(encoding='utf-8'))


def _load_json_per_frame(group, name):
    """Load complex structures from JSON strings. Return empty list if group doesn't exist."""
    try:
        grp = group[name]
    except KeyError:
        return []
    
    data_list = []
    for key in sorted(grp.keys()):
        json_bytes = grp[key][()]
        json_str = json_bytes.decode('utf-8') if isinstance(json_bytes, bytes) else json_bytes
        data_list.append(json.loads(json_str))
    return data_list


def _save_dict_of_lists(group, name, dict_data, compression, compression_opts):
    """Save dictionary of lists (properties, energy)."""
    grp = group.create_group(name)
    for key, values in dict_data.items():
        grp.create_dataset(key, data=np.array(values),
                          compression=compression, compression_opts=compression_opts)


def _load_dict_of_lists(group, name):
    """Load dictionary of lists. Return empty dict if group doesn't exist."""
    try:
        grp = group[name]
    except KeyError:
        return {}
    
    dict_data = {}
    for key in grp.keys():
        dict_data[key] = list(np.array(grp[key]))
    return dict_data


def convert_pickle_to_hdf5(pkl_filepath, h5_filepath=None, compression='gzip', compression_opts=4):
    """
    Convert legacy pickle domains_chron file to HDF5 format.
    
    Parameters
    ----------
    pkl_filepath : str
        Path to pickle file (.pkl or .pickle)
    h5_filepath : str, optional
        Output HDF5 path. If None, replaces .pkl with .h5
    compression : str
        HDF5 compression algorithm ('gzip', 'lzf', None)
    compression_opts : int
        Compression level (0-9 for gzip)
        
    Returns
    -------
    str
        Path to created HDF5 file
        
    Examples
    --------
    >>> convert_pickle_to_hdf5('domains_chron.pkl')
    'domains_chron.h5'
    
    >>> convert_pickle_to_hdf5('old.pkl', 'new.h5')
    'new.h5'
    """
    # Load pickle file
    print(f"Loading pickle file: {pkl_filepath}")
    domains_chron = load_domains_chron(pkl_filepath)
    
    # Determine output path
    if h5_filepath is None:
        h5_filepath = pkl_filepath.replace('.pkl', '.h5').replace('.pickle', '.h5')
    
    # Save as HDF5
    print(f"Saving to HDF5: {h5_filepath}")
    save_domains_chron_hdf5(domains_chron, h5_filepath, compression, compression_opts)
    
    print(f"✓ Conversion complete: {pkl_filepath} → {h5_filepath}")
    return h5_filepath
