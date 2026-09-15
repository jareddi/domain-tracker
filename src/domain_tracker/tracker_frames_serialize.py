"""
Frame-based HDF5 serialization for Domain objects.
Saves per-frame domains before chronological sorting/tracking.
"""

import h5py
import json
import numpy as np
from .tracker_utils import pack_mask, unpack_mask

def _json_default(value):
    """Convert NumPy values to JSON-compatible Python values.

    TODO(doc): Confirm whether falling back to ``str`` is intentionally
    loss-tolerant or should reject unsupported values.
    """

    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return str(value)

def _restore_json_value(value):
    """Decode a JSON attribute and restore simple numeric lists as arrays.

    TODO(doc): Document which original container types are intentionally not
    preserved by the frame format.
    """

    try:
        restored = json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return value
    if isinstance(restored, list) and all(isinstance(x, (int, float)) for x in restored):
        return np.array(restored)
    return restored


# TODO(refactor): Extract frame metadata, domain metadata, masks, per-layer
# fields, and mapping fields into paired writer/reader helpers.
def save_domains_frames_hdf5(frames, filepath, compression='gzip', compression_opts=4):
    """
    Save per-frame Domain objects to HDF5 file (before tracking/chronology).
    
    Parameters
    ----------
    frames : dict
        Dictionary mapping frame_number -> frame_dict with 'domains' key
        Output of find_domains()
    filepath : str
        Output HDF5 file path
    compression : str
        HDF5 compression algorithm ('gzip', 'lzf', None)
    compression_opts : int
        Compression level (0-9 for gzip)
    
    Notes
    -----
    This saves the intermediate frame data BEFORE track_domains_across_frames()
    and generate_domain_chronology(). Useful to avoid reprocessing OVF files.
    """
    with h5py.File(filepath, 'w') as f:
        f.attrs['format_version'] = '1.0'
        f.attrs['creator'] = 'domain_tracker'
        f.attrs['content_type'] = 'frames'
        
        # Save metadata
        n_frames = len(frames)
        f.attrs['n_frames'] = n_frames
        
        for frame_num, frame_data in frames.items():
            frame_grp = f.create_group(f'frame_{frame_num:06d}')
            
            # Save frame metadata
            if 'voxel' in frame_data:
                frame_grp.attrs['voxel'] = frame_data['voxel']
            if 'shape' in frame_data:
                frame_grp.attrs['shape'] = frame_data['shape']
            if 'proj_shape' in frame_data:
                frame_grp.attrs['proj_shape'] = frame_data['proj_shape']
            
            # Save domains in this frame
            domains = frame_data.get('domains', {})
            domains_grp = frame_grp.create_group('domains')
            
            for domain_id, domain in domains.items():
                domain_grp = domains_grp.create_group(f'domain_{domain_id}')
                
                # Domain metadata
                domain_grp.attrs['id'] = domain.id
                domain_grp.attrs['global_id'] = domain.global_id if domain.global_id is not None else -1
                domain_grp.attrs['frame'] = domain.frame
                domain_grp.attrs['shape'] = domain.shape
                domain_grp.attrs['voxel'] = domain.voxel
                domain_grp.attrs['family_ids'] = json.dumps(domain.family_ids)
                domain_grp.attrs['parent_ids'] = json.dumps(domain.parent_ids)
                domain_grp.attrs['child_ids'] = json.dumps(domain.child_ids)

                if hasattr(domain, 'proj') and domain.proj:
                    proj_grp = domain_grp.create_group('proj')
                    if 'core' in domain.proj:
                        proj_core = domain.proj['core']
                        proj_core = pack_mask(proj_core) if getattr(proj_core, 'dtype', None) == bool else proj_core
                        proj_grp.create_dataset('core', data=proj_core,
                                                compression=compression, compression_opts=compression_opts)
                    if 'properties' in domain.proj:
                        props_grp = proj_grp.create_group('properties')
                        for key, val in domain.proj['properties'].items():
                            props_grp.attrs[key] = json.dumps(val, default=_json_default)
                
                # Masks (packed)
                if hasattr(domain, 'core') and domain.core is not None:
                    core_packed = pack_mask(domain.core) if domain.core.dtype == bool else domain.core
                    domain_grp.create_dataset('core', data=core_packed,
                                            compression=compression, compression_opts=compression_opts)
                
                if hasattr(domain, 'dw') and domain.dw is not None:
                    dw_packed = pack_mask(domain.dw) if domain.dw.dtype == bool else domain.dw
                    domain_grp.create_dataset('dw', data=dw_packed,
                                            compression=compression, compression_opts=compression_opts)
                
                # Per-layer properties (lists of floats)
                for prop_name in ['gamma', 'ws', 'rho', 'q', 'dw_width', 'sigma0_dw', 'sigma1_dw']:
                    if hasattr(domain, prop_name):
                        prop_list = getattr(domain, prop_name, [])
                        if prop_list is not None and len(prop_list) > 0:
                            prop_grp = domain_grp.create_group(prop_name)
                            for layer_idx, layer_val in enumerate(prop_list):
                                if layer_val is None:
                                    if prop_name == 'ws':
                                        prop_grp.create_dataset(f'layer_{layer_idx}', data=np.nan)
                                    else:
                                        prop_grp.create_dataset(f'layer_{layer_idx}', data=np.array([], dtype=float))
                                    continue
                                if isinstance(layer_val, np.ndarray):
                                    prop_grp.create_dataset(f'layer_{layer_idx}', data=layer_val,
                                                           compression=compression, compression_opts=compression_opts)
                                else:
                                    prop_grp.create_dataset(f'layer_{layer_idx}', data=float(layer_val))
                
                # Scalars per domain
                if hasattr(domain, 'sigma0'):
                    domain_grp.attrs['sigma0'] = float(domain.sigma0)
                if hasattr(domain, 'sigma1'):
                    domain_grp.attrs['sigma1'] = float(domain.sigma1)
                
                # Complex structures (BPS, BLS) as JSON
                if hasattr(domain, 'bps') and domain.bps:
                    domain_grp.attrs['bps'] = json.dumps(domain.bps, default=str)
                if hasattr(domain, 'bls') and domain.bls:
                    domain_grp.attrs['bls'] = json.dumps(domain.bls, default=str)
                
                # Properties dict
                if hasattr(domain, 'properties') and domain.properties:
                    props_grp = domain_grp.create_group('properties')
                    for key, val in domain.properties.items():
                        props_grp.attrs[key] = json.dumps(val, default=_json_default)

                if hasattr(domain, 'energy') and domain.energy:
                    energy_grp = domain_grp.create_group('energy')
                    for key, val in domain.energy.items():
                        arr = np.asarray(val)
                        if arr.ndim == 0:
                            energy_grp.create_dataset(key, data=arr)
                        else:
                            energy_grp.create_dataset(key, data=arr,
                                                      compression=compression, compression_opts=compression_opts)


def load_domains_frames_hdf5(filepath):
    """
    Load per-frame Domain objects from HDF5 file.
    
    Returns
    -------
    dict
        Dictionary mapping frame_number -> frame_dict matching find_domains() output
        
    Notes
    -----
    Reconstructs Domain objects from saved HDF5 structure.
    Does NOT load tracking information (global_id will be reset to None).

    TODO(doc): The implementation currently restores a saved ``global_id``;
    reconcile that behavior with the statement above.
    """
    from .tracker import Domain
    
    frames = {}
    
    with h5py.File(filepath, 'r') as f:
        if f.attrs.get('content_type') != 'frames':
            raise ValueError("HDF5 file is not frames format (use .h5 files created by save_domains_frames_hdf5())")
        
        # Load all frames
        for frame_key in sorted(f.keys()):
            if not frame_key.startswith('frame_'):
                continue
            
            frame_num = int(frame_key.split('_')[1])
            frame_grp = f[frame_key]
            
            # Reconstruct frame dict
            frame_data = {
                'voxel': tuple(frame_grp.attrs.get('voxel', (1, 1, 1))),
                'shape': tuple(frame_grp.attrs.get('shape', (0, 0, 0))),
                'proj_shape': tuple(frame_grp.attrs.get('proj_shape', (0, 0))),
                'domains': {}
            }
            
            # Load domains in this frame
            if 'domains' in frame_grp:
                domains_grp = frame_grp['domains']
                for domain_key in sorted(domains_grp.keys()):
                    domain_id = int(domain_key.split('_')[1])
                    domain_h5 = domains_grp[domain_key]
                    
                    # Reconstruct Domain object
                    proj = None
                    if 'proj' in domain_h5:
                        proj_h5 = domain_h5['proj']
                        proj = {}
                        if 'core' in proj_h5:
                            proj['core'] = np.array(proj_h5['core'])
                        if 'properties' in proj_h5:
                            proj['properties'] = {
                                key: _restore_json_value(val)
                                for key, val in proj_h5['properties'].attrs.items()
                            }

                    domain = Domain(
                        id=domain_h5.attrs['id'],
                        frame=domain_h5.attrs['frame'],
                        shape=tuple(domain_h5.attrs['shape']),
                        voxel=tuple(domain_h5.attrs['voxel']),
                        proj=proj
                    )
                    
                    # Metadata
                    domain.family_ids = json.loads(domain_h5.attrs.get('family_ids', '[]'))
                    domain.parent_ids = json.loads(domain_h5.attrs.get('parent_ids', '[]'))
                    domain.child_ids = json.loads(domain_h5.attrs.get('child_ids', '[]'))
                    global_id = int(domain_h5.attrs.get('global_id', -1))
                    domain.global_id = None if global_id == -1 else global_id
                    
                    # Load masks (packed - keep as uint8)
                    if 'core' in domain_h5:
                        domain.core = np.array(domain_h5['core'])
                    if 'dw' in domain_h5:
                        domain.dw = np.array(domain_h5['dw'])
                    
                    # Load per-layer properties
                    for prop_name in ['gamma', 'ws', 'rho', 'q', 'dw_width', 'sigma0_dw', 'sigma1_dw']:
                        if prop_name in domain_h5:
                            prop_grp = domain_h5[prop_name]
                            prop_list = []
                            for layer_key in sorted(prop_grp.keys()):
                                prop_list.append(np.array(prop_grp[layer_key]))
                            setattr(domain, prop_name, prop_list)
                    
                    # Load scalars
                    if 'sigma0' in domain_h5.attrs:
                        domain.sigma0 = float(domain_h5.attrs['sigma0'])
                    if 'sigma1' in domain_h5.attrs:
                        domain.sigma1 = float(domain_h5.attrs['sigma1'])
                    
                    # Load complex structures
                    if 'bps' in domain_h5.attrs:
                        domain.bps = json.loads(domain_h5.attrs['bps'])
                    if 'bls' in domain_h5.attrs:
                        domain.bls = json.loads(domain_h5.attrs['bls'])
                    
                    # Load properties
                    if 'properties' in domain_h5:
                        domain.properties = {
                            key: _restore_json_value(val)
                            for key, val in domain_h5['properties'].attrs.items()
                        }

                    if 'energy' in domain_h5:
                        domain.energy = {
                            key: np.array(domain_h5['energy'][key])
                            for key in domain_h5['energy'].keys()
                        }
                    
                    frame_data['domains'][domain_id] = domain
            
            frames[frame_num] = frame_data
    
    return frames
