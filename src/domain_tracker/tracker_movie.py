"""PyVista rendering and movie generation for detected magnetic domains.

TODO(doc): Document the required frame-dictionary schema and whether movie
rendering is supported in headless environments.
"""

from .tracker_utils import *
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import pyvista as pv

# Importing this module changes PyVista's process-wide notebook backend.
# TODO(doc): Confirm whether this side effect is required for non-notebook use.
pv.set_jupyter_backend('trame')

# Color and camera helpers


def angle_to_rgb(angles,mask=None):
    """
    Convert a 3D array of angles in radians (-π to π) to an RGB image
    using HSV color mapping (hue = angle).
    """
    # Normalize angles to [0, 1] for hue (HSV)
    hue = (angles + np.pi) / (2 * np.pi)  # map from [-π, π] to [0, 1]
    
    # Create HSV array: hue varies, saturation and value fixed at 1
    hsv = np.zeros(angles.shape + (3,))
    hsv[..., 0] = hue           # Hue ([0,1])
    hsv[..., 1] = 1.0           # Saturation
    hsv[..., 2] = 1.0           # Value (brightness)

    # Convert to RGB (mcolors or cv2 conversion)
    rgb = mcolors.hsv_to_rgb(hsv)
    rgb = (rgb * 255).astype(np.uint8)

    if mask is not None:
        rgb[~mask] = [0, 0, 0]

    return rgb

def angle_to_hsv_colorwheel(res=512):
    """
    Generates an HSV colorwheel image where hue corresponds to angle from -π to π.
    """
    radius = res // 2
    y, x = np.ogrid[-radius:radius, -radius:radius]
    r = np.sqrt(x**2 + y**2)
    theta = np.arctan2(y, x)  # flip y to match image coordinates
    mask = r <= radius

    hsv = np.zeros((res, res, 3), dtype=np.float32)
    hsv[..., 0] = (theta + np.pi) / (2 * np.pi)  # hue: 0 to 1
    hsv[..., 1] = 1.0
    hsv[..., 2] = 1.0
    hsv[~mask] = 0  # outside circle set to black

    rgb = mcolors.hsv_to_rgb(hsv)
    rgb = (rgb * 255).astype(np.uint8)
    
    return rgb

def spherical_camera_pos(radius, elevation_deg, azimuth_deg, focal_point):
    """Return a PyVista camera-position tuple on a sphere around a focal point.

    TODO(doc): Confirm the azimuth handedness and elevation convention.
    """

    elevation_rad = np.radians(elevation_deg)
    azimuth_rad = np.radians(azimuth_deg)

    x = radius * np.cos(elevation_rad) * np.cos(azimuth_rad)
    y = radius * np.cos(elevation_rad) * np.sin(azimuth_rad)
    z = radius * np.sin(elevation_rad)

    pos = np.array([x, y, z]) + focal_point
    return pos.tolist(), focal_point.tolist(), [0, 0, 1]  # camera_position tuple

def filter_frames(frames, domain_to_track=None, frame_buffer=[0,0]):
    """Select movie frames around the lifetime of one tracked domain.

    Returns the selected frames, lifetime bounds, endpoint centers, and count.

    TODO(doc): Define whether lifetime bounds are frame keys or positions in
    insertion order. Replace the mutable ``frame_buffer`` default during the
    function-layout refactor.
    """

    # find frames to iterate over
    filtered_frames = []
    com0 = np.array(frames[0]['domains'][0].shape)/2
    com1 = np.array(frames[0]['domains'][0].shape)/2
    frame_items = list(frames.items())  # keeps order and allows indexing
    
    if domain_to_track:
        print(f"Identifying frames with domain {domain_to_track}...")
        first_index = None
        last_index = None

        # Step 1: find first and last frames where the domain appears
        for i, (frame_idx, f) in enumerate(frame_items):
            for d in f['domains'].values():
                if d.global_id == domain_to_track:
                    if first_index is None:
                        first_index = i
                        com0[:2] = d.properties['center'][:2]
                    last_index = i
                    com1[:2] = d.properties['center'][:2]
                    break  # no need to check more domains in this frame

        # Step 2: include buffers
        if first_index is not None:
            start = max(0, first_index - frame_buffer[0])
            end = min(len(frame_items), last_index + frame_buffer[1] + 1)
            filtered_frames = [f for _, f in frame_items[start:end]]
            print(
                f"Domain {domain_to_track} found from frame {first_index} "
                f"to {last_index} (including buffer: {start}–{end - 1})."
            )
        else:
            first_index = 0
            print(f"Domain {domain_to_track} not found in any frame.")
        if last_index is None:
            last_index = len(frames)
    else:
        first_index = 0
        last_index = len(frames)
        start = max(0,-frame_buffer[0])
        end = min(len(frame_items),len(frame_items)+frame_buffer[1])
        filtered_frames = [f for _, f in frame_items[start:end]]

    print("Done filtering frames.")
    steps_to_go = len(filtered_frames)
    print(f"Processing {steps_to_go} frames...")

    return filtered_frames, first_index, com0, last_index, com1, steps_to_go

# Frame rendering


# TODO(refactor): Split domain selection, mesh construction, color handling,
# annotation, and focal-point selection into focused helpers.
def pyvista_draw_frame(plotter, frames, color, init_shape,
                       domain_to_track = None,
                       hide_others = True,
                       plot_bps = True,
                       label_domains = True,
                       font = 'times', fontsize = 10):
    """Draw one processed frame into an existing PyVista plotter.

    TODO(doc): Document accepted ``color`` values and whether the function
    replaces or accumulates actors on ``plotter``.
    """

    # initialize theme
    theme = pv.themes.DocumentProTheme()
    theme.font.family = font
    theme.font.size = fontsize
    plotter.theme = theme

    # import domains
    domains, values_arr = frames['domains'], frames[color]
    any_domains = len(domains) > 0
    mask = np.zeros(init_shape).astype(bool)
    bps = []
    coms = []
    domain_id = []
    parents = []
    children = []
    i, key_to_track = 0, 0
    for key in domains.keys():
        if domains[key].global_id == domain_to_track:
            key_to_track = i
            parents = domains[key].parent_ids
            children = domains[key].child_ids
        i += 1
    for key in domains.keys():
        if isinstance(key,int):
            global_id = domains[key].global_id
            if not hide_others or ((global_id in parents) or (global_id in children) or global_id == domain_to_track):
                mask |= domains[key].unpack_mask()
                bps += domains[key].bps
                coms.append(domains[key].properties['center'])
                domain_id.append(str(global_id))

    if any_domains:
        coms = np.array(coms)
        coms[:,0] = coms[:,0] % domains[0].shape[0]
        coms[:,1] = coms[:,1] % domains[0].shape[1]

    # Convert mask to float for scalar field
    mask = np.transpose(mask,(2,0,1))
    mask_for_contour = mask.astype(float)

    # format values to be used for cmap
    values_to_plot = blosc2.unpack_array(values_arr)
    values = np.transpose(values_to_plot,(2,1,0))

    # Create PyVista grid (ImageData expects (X, Y, Z) shape)
    grid = pv.ImageData(dimensions=mask.shape[::-1],spacing=(1,1,1),origin=(0,0,0))
    grid.point_data["mask"] = mask_for_contour.flatten()
    grid.point_data["values"] = values.flatten()
    if color == "gamma":
        rgb = angle_to_rgb(values)  # Should return (nx, ny, nz, 3)
        rgb_flat = rgb.reshape(-1, 3)
        grid.point_data["R"] = rgb_flat[:,0]
        grid.point_data["G"] = rgb_flat[:,1]
        grid.point_data["B"] = rgb_flat[:,2]
    contour = grid.contour(isosurfaces=[0.5], scalars="mask")
    contour = contour.sample(grid)

    # handle colormap specific mesh plotting
    label = 'Helicity'
    if not any_domains:
        cmap = 'magma'  # perceptually uniform and consistent with PRB heatmaps
    elif color == 'gamma':
        # create rgb colors array from angles
        colors = np.c_[contour["R"], contour["G"], contour["B"]]
        contour.point_data["colors"] = colors
        cmap = 'hsv'
        plotter.add_mesh(contour, scalars="colors", rgb=True, show_scalar_bar=False,
                         opacity=1, lighting=False, reset_camera=False)
    else:
        if color == 'rho':
            label = 'Magnetic Charge Density'
        elif color == 'q':
            label = 'Topological Charge Density'
        cmap = 'magma'
        plotter.add_mesh(contour, scalars="values", rgb=False, show_scalar_bar=False, cmap=cmap,
                         opacity=1, lighting=False, reset_camera=False)
    
    # Add labels for each domain
    if label_domains and any_domains:
        plotter.add_point_labels(
            coms,
            domain_id,
            font_size=24,
            point_color=None,      # No point marker
            text_color='black',
            shape=None,            # No shape background
            always_visible=True    # Optional: keeps label visible even if occluded
        )

    # Add a small black sphere at each Bloch point
    radius = 1
    if bps and plot_bps:
        centers = np.array([bp[0] for bp in bps], dtype=np.float32)
        point_cloud = pv.PolyData(centers)
        glyphs = point_cloud.glyph(scale=False, geom=pv.Sphere(radius=radius), orient=False)
        plotter.add_mesh(glyphs, color='black', show_edges=False, lighting=False, reset_camera=False)

    # Dummy scalar range to show full colormap
    scalar_bar_args = {
        'title': 'Domain Wall ' + label,
        'position_x': 0.05,  # From 0 (left) to 1 (right)
        'position_y': 0.05,  # From 0 (bottom) to 1 (top)
        'vertical': False,   # Set to horizontal for typical bottom layout
        'width': 0.3,        # Optional: bar width
        'height': 0.05,      # Optional: bar height
    }
    points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    cloud = pv.PolyData(points)
    if values_arr == 'gamma':
        cloud["values"] = np.array([-np.pi, np.pi])
    else:
        cloud["values"] = np.array([np.min(values_to_plot), np.max(values_to_plot)])
    plotter.add_mesh(cloud, scalars="values", cmap=cmap, point_size=0.0001, opacity=0, lighting=False, reset_camera=False,
                     show_scalar_bar=True, scalar_bar_args=scalar_bar_args)
    
    # Add title text
    plotter.add_text("Domain Shell (Mz = 0) " + label, position='upper_edge', font=font, font_size=fontsize)

    # Return coords of domain of interest
    if domain_to_track and any_domains:
        return np.append(coms[key_to_track,:2],(init_shape[2]/2)) # type: ignore
    else:
        return np.array(init_shape) / 2

def pyvista_generate_movie(frames, filename, color = 'gamma',
                           framerate = 6, zoom = 1, elevation = 30, azimuth = -60,
                           domain_to_track = None,
                           frame_buffer = [0,0],
                           hide_others = False,
                           plot_bps = True,
                           label_domains = True,
                           window_size = (720,720), off_screen = True):
    """Render processed domain frames to a movie file.

    TODO(doc): Document supported filename/container formats and overwrite
    behavior. Replace the mutable ``frame_buffer`` default during refactoring.
    """

    plotter = pv.Plotter(window_size=window_size, off_screen=off_screen)
    plotter.open_movie(filename, framerate=framerate)

    # Precompute camera position
    init_shape = frames[0]['domains'][0].shape
    shape = np.array(init_shape, dtype=np.float32)
    radius = np.sqrt(np.sum(shape**2))
    camera = pv.Camera()
    camera.enable_parallel_projection()
    camera.parallel_scale = max(shape)/(2*zoom)
    camera.clipping_range = (0, 3000)

    filtered_frames, first_index, com0, last_index, com1, steps_to_go = filter_frames(frames, domain_to_track, frame_buffer)

    # iterate over frames
    print(f"Progress: 0.00%")
    for i, frame in enumerate(filtered_frames):
        absolute_index = i + (first_index - frame_buffer[0])
        n_domains = len(frame['domains'])
        print(f"Frame {i} of {steps_to_go} with {n_domains} domains")
        plotter.clear()  # removes previous frame's actors
        if absolute_index < first_index:
            # buffered frame before domain exists
            _ = pyvista_draw_frame(plotter, frame, color, init_shape=init_shape, plot_bps=plot_bps, hide_others=hide_others, label_domains=label_domains)
            focal_point = com0
        elif absolute_index > last_index:
            # buffered frame after domain exists
            _ = pyvista_draw_frame(plotter, frame, color, init_shape=init_shape, plot_bps=plot_bps, hide_others=hide_others, label_domains=label_domains)
            focal_point = com1
        else:
            # frame where domain actually exists
            focal_point = pyvista_draw_frame(plotter, frame, color, init_shape=init_shape, domain_to_track=domain_to_track, hide_others=hide_others, plot_bps=plot_bps, label_domains=label_domains)
        camera.position, camera.focal_point, camera.up = spherical_camera_pos(radius, elevation, azimuth, focal_point)
        plotter.camera = camera
        plotter.write_frame()
        print(f"Progress: {100 * (i+1) // steps_to_go:.2f}%")

    plotter.close()
