"""Magnetization-derived angles, charges, Bloch features, and wall widths.

TODO(doc): Establish one authoritative array-axis convention. Some existing
docstrings describe ``(z, y, x)`` while callers and comments appear to use
``(x, y, z)``.

TODO(doc): State physical units and normalization conventions for charge
densities and domain-wall widths.
"""

from .tracker_utils import *


# Field derivatives and densities


def periodic_gradient(arr, spacing=1.0, axes=(0, 1, 2), periodic_axes=(0, 1)):
    """Return centered gradients, using periodic differences on selected axes.

    TODO(doc): Specify whether ``spacing`` may vary by axis.
    """

    grads = []
    for axis in axes:
        if axis in periodic_axes:
            grad = (np.roll(arr, -1, axis=axis) - np.roll(arr, 1, axis=axis)) / (2 * spacing)
        else:
            grad = np.gradient(arr, spacing, axis=axis)
        grads.append(grad)
    return grads

def topological_charge_density(mx, my, mz, pbc_x=True, pbc_y=True):
    """
    Compute topological charge density (skyrmion number density)
    for a 3D magnetization field.

    Parameters
    ----------
    mx, my, mz : 3D np.ndarray
        Magnetization components, shape (Nz, Ny, Nx)
    pbc_x : bool
        Apply periodic boundary conditions along x-axis
    pbc_y : bool
        Apply periodic boundary conditions along y-axis

    Returns
    -------
    q : 3D np.ndarray
        Local topological charge density at each (z, y, x)
    """
    Nz, Ny, Nx = mx.shape
    q = np.zeros_like(mx)

    # Shift along x
    if pbc_x:
        mx_xp = np.roll(mx, -1, axis=2)
        my_xp = np.roll(my, -1, axis=2)
        mz_xp = np.roll(mz, -1, axis=2)
    else:
        mx_xp = np.pad(mx[:, :, 1:], ((0, 0), (0, 0), (0, 1)), mode='edge')
        my_xp = np.pad(my[:, :, 1:], ((0, 0), (0, 0), (0, 1)), mode='edge')
        mz_xp = np.pad(mz[:, :, 1:], ((0, 0), (0, 0), (0, 1)), mode='edge')

    # Shift along y
    if pbc_y:
        mx_yp = np.roll(mx, -1, axis=1)
        my_yp = np.roll(my, -1, axis=1)
        mz_yp = np.roll(mz, -1, axis=1)
    else:
        mx_yp = np.pad(mx[:, 1:, :], ((0, 0), (0, 1), (0, 0)), mode='edge')
        my_yp = np.pad(my[:, 1:, :], ((0, 0), (0, 1), (0, 0)), mode='edge')
        mz_yp = np.pad(mz[:, 1:, :], ((0, 0), (0, 1), (0, 0)), mode='edge')

    # Finite differences
    dmx_dx = mx_xp - mx
    dmy_dx = my_xp - my
    dmz_dx = mz_xp - mz

    dmx_dy = mx_yp - mx
    dmy_dy = my_yp - my
    dmz_dy = mz_yp - mz

    # Cross product of derivatives
    cx = dmy_dx * dmz_dy - dmz_dx * dmy_dy
    cy = dmz_dx * dmx_dy - dmx_dx * dmz_dy
    cz = dmx_dx * dmy_dy - dmy_dx * dmx_dy

    # Topological charge density
    q = mx * cx + my * cy + mz * cz
    q /= 4 * np.pi  # normalization

    return q

def magnetic_charge_density_z(Mx, My, Mz, voxel):
    """Return minus the divergence of a 3D magnetization field.

    TODO(doc): Confirm the expected component/axis mapping and output units.
    """

    dx, dy, dz = voxel
    dMx_dx = np.gradient(Mx, dx, axis=0)
    dMy_dy = np.gradient(My, dy, axis=1)
    dMz_dz = np.gradient(Mz, dz, axis=2)
    rho = -(dMx_dx + dMy_dy + dMz_dz)
    return rho  # units: A/m²

def find_theta_gamma_rho(mx, my, mz, voxel, degrees=False):
    """
    Computes:
      - the in-plane magnetization angle (mx, my)
      - the angle between magnetization and the domain wall normal (from ∇mz)
    """
    # Compute in-plane magnetization angle
    theta = np.arctan2(my, mx)

    # Compute gradient of mz and get the negative x-y gradient (i.e., from +mz to -mz)
    grad = periodic_gradient(mz)
    dy, dx = [-grad[1], -grad[0]]  # y = axis 1, x = axis 0 for shape (nx, ny, nz)

    theta_wall = np.arctan2(dy, dx)

    # Angle difference, wrapped to (-pi, pi)
    gamma = (theta - theta_wall + np.pi) % (2 * np.pi) - np.pi

    # find magnetic_charge_density
    rho = magnetic_charge_density_z(mx, my, mz, voxel)

    if degrees:
        theta = np.degrees(theta)
        gamma = np.degrees(gamma)

    return theta, gamma, rho

def winding_number(thetas):
    """
    Calculate winding number from in-plane magnetization angles along a closed contour.
    """
    unwrapped = np.unwrap(thetas)  # unwrap angle discontinuities
    dtheta = np.diff(unwrapped)
    total_change = np.sum(dtheta)
    w = int(np.round(total_change / (2*np.pi)))
    return w

def discard_false_swaps(swaps):
    """
    Removes swaps which do not actually correspond to a topological structure.
    """
    if len(swaps) < 3:
        return swaps

    swaps = list(swaps)
    keep_mask = [True] * len(swaps)

    # Group indices by flip type
    type_to_indices = defaultdict(list)
    for idx, (_, _, ftype) in enumerate(swaps):
        type_to_indices[ftype].append(idx)

    for ftype, group in type_to_indices.items():
        if len(group) < 3:
            continue

        to_remove = set()
        # Use sliding window of size 3
        for i0, i1, i2 in zip(group[:-2], group[1:-1], group[2:]):
            x0, x1, x2 = swaps[i0][0], swaps[i1][0], swaps[i2][0]

            # Distances between swap positions
            d01 = abs(x0 - x1)
            d12 = abs(x1 - x2)
            d02 = abs(x0 - x2)

            # Mark the closest pair for removal
            if d01 <= d12 and d01 <= d02:
                to_remove.update([i0, i1])
            elif d12 <= d01 and d12 <= d02:
                to_remove.update([i1, i2])
            else:
                to_remove.update([i0, i2])

        # Apply removal
        for idx in to_remove:
            keep_mask[idx] = False

    return [swap for keep, swap in zip(keep_mask, swaps) if keep]

def detect_chirality_swaps(gammas, angle_threshold=np.pi/3):
    """
    Efficiently detect chirality swaps in a 1D angle array (range [-π, π]).

    Returns:
        List of tuples: (center_index, width, chirality_type)
    """
    N = len(gammas)

    # Precompute signs and differences
    signs = np.sign(gammas)
    sign_change = signs[:-1] != signs[1:]
    flip_type = np.where(np.abs(gammas) > np.pi/2, 'in', 'out')

    # Precompute transition zone masks
    pi_flip_zone = (gammas > (np.pi - angle_threshold)) | (gammas < (-np.pi + angle_threshold))
    zero_flip_zone = np.abs(gammas) > angle_threshold

    swaps = []

    # Loop only over actual sign changes
    flip_indices = np.nonzero(sign_change)[0] + 1  # +1 since diff is shifted left

    for idx in flip_indices:
        center = idx
        if flip_type[idx] == 'in':
            zone = pi_flip_zone
        else:
            zone = zero_flip_zone
        # Walk left and right efficiently
        l = center - 1
        while l > 0 and zone[l]:
            l -= 1
        r = center
        while r < N - 1 and zone[r]:
            r += 1
        width = r - l
        swaps.append((center, width, flip_type[idx]))

    return discard_false_swaps(swaps)

# TODO(refactor): Consolidate these three segment extractors behind one private
# implementation with explicit options for theta, gamma, and Bloch points.
def segment_thetas_gammas_bps(segment,theta_arr,gamma_arr,layer,image_shape):
    """
    Extract a single segment's domain wall angle information including Bloch Points.
    """
    thetas = get_values_along_contour(theta_arr,segment,layer)
    gammas = get_values_along_contour(gamma_arr,segment,layer)

    gammas_unwrapped = np.unwrap(gammas)
    dg = int(np.round((gammas_unwrapped[0] - gammas_unwrapped[-1])/(2*np.pi)))
    if dg == 0:
        bps = []
    else:
        bps_raw = detect_chirality_swaps(gammas)
        bps = []
        for bp_index, width, chirality_type in bps_raw:
            xy_coord = tuple([int(segment[bp_index,0,0]%image_shape[0]),int(segment[bp_index,0,1]%image_shape[1]),layer])  # OpenCV contour indexing
            bps.append((xy_coord, int(width), str(chirality_type)))
    
    return thetas,gammas,bps

def segment_gammas_bps(segment,gamma_arr,layer,image_shape):
    """
    Extract a single segment's domain wall angle information including Bloch Points.
    """
    gammas = get_values_along_contour(gamma_arr,segment,layer)
    gammas_unwrapped = np.unwrap(gammas)
    dg = int(np.round((gammas_unwrapped[0] - gammas_unwrapped[-1])/(2*np.pi)))
    if dg == 0:
        bps = []
    else:
        bps_raw = detect_chirality_swaps(gammas)
        bps = []
        for bp_index, width, chirality_type in bps_raw:
            xy_coord = tuple([int(segment[bp_index,0,0]%image_shape[0]),int(segment[bp_index,0,1]%image_shape[1]),layer])  # OpenCV contour indexing
            bps.append((xy_coord, int(width), str(chirality_type)))
    
    return gammas,bps

def segment_bps(segment,gamma_arr,layer,image_shape):
    """
    Extract a single segment's domain wall angle information including Bloch Points.
    """
    gammas = get_values_along_contour(gamma_arr,segment,layer)
    gammas_unwrapped = np.unwrap(gammas)
    dg = int(np.round((gammas_unwrapped[0] - gammas_unwrapped[-1])/(2*np.pi)))
    if dg == 0:
        bps = []
    else:
        bps_raw = detect_chirality_swaps(gammas)
        bps = []
        for bp_index, width, chirality_type in bps_raw:
            xy_coord = tuple([int(segment[bp_index,0,0]%image_shape[0]),int(segment[bp_index,0,1]%image_shape[1]),layer])  # OpenCV contour indexing
            bps.append((xy_coord, int(width), str(chirality_type)))
    
    return bps

def find_bls(bps, distance_threshold=5.0):
    """
    Group BPs (Bloch points) into BLs (Bloch lines) by proximity and type.

    Parameters:
        bps: List of (x, y, z, type) tuples
        distance_threshold: max 3D distance for BPs to be considered connected

    Returns:
        Dictionary of BL dictionaries:
    """
    if not bps:
        return {}

    # Extract components from bps
    positions = [bp[0] for bp in bps]
    widths = [bp[1] for bp in bps]
    types = [bp[2] for bp in bps]

    visited = [False] * len(bps)
    bls = {}
    bl_id = 0

    for i in range(len(bps)):
        if visited[i]:
            continue

        visited[i] = True
        queue = [i]
        current_bl = [i]

        while queue:
            current = queue.pop()
            x0, y0, z0 = positions[current]
            type0 = types[current]

            for j in range(len(bps)):
                if visited[j] or types[j] != type0:
                    continue

                x1, y1, z1 = positions[j]
                if abs(round(z1) - round(z0)) > 1:
                    continue  # Only connect to adjacent z-layers

                dist_xy = np.hypot(x1 - x0, y1 - y0)
                if dist_xy <= distance_threshold or distance_threshold <= 0:
                    visited[j] = True
                    queue.append(j)
                    current_bl.append(j)

        # Compute BL properties
        bl_positions = [positions[idx] for idx in current_bl]
        bl_widths = [widths[idx] for idx in current_bl]
        x_avg = np.mean([p[0] for p in bl_positions])
        y_avg = np.mean([p[1] for p in bl_positions])
        z_vals = [p[2] for p in bl_positions]
        z_extent = (min(z_vals), max(z_vals))

        bls[bl_id] = {
            'bp_indices': current_bl,
            'type': types[i],
            'position': (x_avg, y_avg),
            'z_extent': z_extent,
            'widths': bl_widths
        }
        bl_id += 1
    return bls

# TODO(refactor): Separate normal estimation, bidirectional threshold searches,
# and width conversion so edge/PBC behavior can be tested independently.
def calculate_dw_width_mz(mz_layer, contour, voxel, threshold=0.866, max_dist=30):
    """
    Calculate domain wall width at each dw contour point using normal direction from mz gradient.
    For each point in the DW mask, computes the gradient of mz to find the local
    normal direction. Steps along this normal in both directions to find where
    |mz| crosses the threshold (0.866 ≈ 60°). Width is the distance between crossings.

    Parameters
    ----------
    mz_layer : 2D array (nx, ny)
        Magnetization z-component at a single z-layer
    contour : 2D boolean array (nx, ny)
        Domain wall mask at this layer (True where DW exists)
    voxel : tuple (dx, dy, dz)
        Voxel dimensions in physical units
    threshold : float
        |mz| threshold for edge detection (default 0.866 ≈ 60°)
    max_dist : float
        Maximum distance (in voxels) to step along normal (default 30)

    Returns
    -------
    widths : 1D array
        Width at each True point in dw_mask (NaN if unable to compute)
    """
    dx, dy, _ = voxel
    nx, ny = mz_layer.shape  # nx = rows (y), ny = cols (x)

    # ---------------------------------------------------------
    # Normalize contour shape (OpenCV → (N,2))
    # ---------------------------------------------------------
    contour = np.asarray(contour).reshape(-1, 2)
    if len(contour) == 0:
        return np.array([])

    # ---------------------------------------------------------
    # Gradient (central difference with periodic BC)
    # ---------------------------------------------------------
    grad_y = (np.roll(mz_layer, -1, axis=0) - np.roll(mz_layer, 1, axis=0)) / (2 * dx)
    grad_x = (np.roll(mz_layer, -1, axis=1) - np.roll(mz_layer, 1, axis=1)) / (2 * dy)

    grad_mag = np.sqrt(grad_x**2 + grad_y**2)
    grad_mag = np.where(grad_mag > 1e-6, grad_mag, 1.0)

    norm_x = grad_x / grad_mag
    norm_y = grad_y / grad_mag

    # ---------------------------------------------------------
    # Sampling setup
    # ---------------------------------------------------------
    widths = []
    max_steps = int(np.ceil(max_dist))
    steps = np.arange(-max_steps, max_steps + 1, dtype=float)

    # ---------------------------------------------------------
    # Loop over contour points
    # ---------------------------------------------------------
    for pt in contour:
        x0, y0 = pt  # OpenCV: (x, y) = (col, row)

        # Convert to array indices
        iy = int(np.round(y0)) % nx   # row
        ix = int(np.round(x0)) % ny   # col

        nx_val = norm_x[iy, ix]
        ny_val = norm_y[iy, ix]

        # Skip if gradient is too small
        if np.abs(nx_val) < 1e-6 and np.abs(ny_val) < 1e-6:
            widths.append(np.nan)
            continue

        mz_samples = []

        for step in steps:
            x_sample = x0 + step * nx_val
            y_sample = y0 + step * ny_val

            # periodic BC
            x_sample %= ny
            y_sample %= nx

            # bilinear interpolation (NOTE: row = y, col = x)
            iy_low = int(np.floor(y_sample)) % nx
            ix_low = int(np.floor(x_sample)) % ny
            iy_high = (iy_low + 1) % nx
            ix_high = (ix_low + 1) % ny

            fx = x_sample - np.floor(x_sample)
            fy = y_sample - np.floor(y_sample)

            mz_val = (
                mz_layer[iy_low, ix_low] * (1 - fx) * (1 - fy) +
                mz_layer[iy_low, ix_high] * fx * (1 - fy) +
                mz_layer[iy_high, ix_low] * (1 - fx) * fy +
                mz_layer[iy_high, ix_high] * fx * fy
            )

            mz_samples.append(mz_val)

        mz_samples = np.array(mz_samples)

        # -----------------------------------------------------
        # Threshold crossing
        # -----------------------------------------------------
        mz_abs = np.abs(mz_samples)
        above = mz_abs > threshold

        transitions = np.where(np.diff(above.astype(int)) != 0)[0]

        if len(transitions) >= 2:
            width = (transitions[-1] - transitions[0]) * 1.0
            widths.append(width)
        else:
            widths.append(np.nan)

    return np.array(widths)
