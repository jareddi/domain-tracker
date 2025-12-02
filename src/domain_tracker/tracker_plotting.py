from .tracker_utils import *
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import pyvista as pv

pv.set_jupyter_backend('trame')

"""
%%%%%%%%%%%%%%%%%%%%%%%
-----------------------
  Plotting Functions
-----------------------
%%%%%%%%%%%%%%%%%%%%%%%
"""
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

def plot_domains_z(domains_z, image_shape, color='lime',properties=True,size=0.5,figsize=(6,6)):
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
    plt.gca().invert_yaxis()  # OpenCV uses (0,0) top-left; matplotlib uses bottom-left
    plt.title(f"Contours")
    return fig, ax

def plot_avg_var_vs_z(domains, var, collapse_method = 'avg', scatter=False, size=1, label=None, title=False, skipII=True, transition=False, frame_offset=0, z_step_nm=3.2):
    """
    Plot average helicity γ(z) across all domains, grouped by final type:
      - Type-II (green)
      - Type-I CW (blue)
      - Type-I CCW (red)

    Parameters
    ----------
    domains : dict
        Dictionary of domain objects.
        Each domain.gamma[-1] should be a list or array vs z.
    z_step_nm : float, optional
        z step in nm for labeling the z-axis.
    """

    # Storage for helicity profiles
    var_II = []
    var_II_always = []
    var_I_CW = []
    var_I_CCW = []

    for domain in domains.values():
        if domain.frames[0] == 0:
            continue  # skip domains starting at frame 0
        if len(domain.frames) <= abs(frame_offset):
            continue  # skip domains without enough frames
        if not domain.parent_ids:
            continue  # skip domains without parent IDs
        if domain.child_ids:
            continue  # skip domains with child IDs
        if all(x == 2 for x in domain.type) and not 'rotates' in domain.tags:
            continue
        if all(x == 2 for x in domain.type) and skipII:
            continue  # skip domains that are always type-II if specified

        Nz = domain.shape[2]
        vars_z = np.zeros(Nz)
        final_type = domain.type[-1]

        # determine frame of transition
        if transition == 1:
            frame_offset = next((i for i in range(len(domain.type)-1) if domain.type[i] == 2 and domain.type[i+1] == 3), frame_offset)
        if transition == 2:
            frame_offset = next((i for i in range(len(domain.type)-1) if domain.type[i] == 3 and domain.type[i+1] != 3), frame_offset)

        var_list = getattr(domain, var)[0+frame_offset]
        if not var_list:
            var_list = domain.properties[var][0+frame_offset]
        if len(var_list) != Nz:
            continue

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

        # Categorize by final domain type
        if final_type == 2:
            if 3 not in domain.type:
                var_II_always.append(vars_z)
            else:
                var_II.append(vars_z)
        elif final_type == 1:
            # Average gamma over z-slices in final frame
            gammas = [np.mean(z) for z in domain.gammas[-1]]

            if np.mean(gammas) < 0:
                var_I_CW.append(vars_z)
            else:
                var_I_CCW.append(vars_z)

    # Compute average and std
    def avg_std(arr_list):
        if len(arr_list) == 0:
            return None, None
        stacked = np.vstack(arr_list)
        return np.mean(stacked, axis=0), np.std(stacked, axis=0)

    avg_II, std_II = avg_std(var_II)
    avg_II_always, std_II_always = avg_std(var_II_always)
    avg_CW, std_CW = avg_std(var_I_CW)
    avg_CCW, std_CCW = avg_std(var_I_CCW)

    z = np.arange(Nz) * z_step_nm #type: ignore

    # --- PRB-style plotting ---
    fig, ax = plt.subplots(1,1, figsize=(3.3, 3), dpi=600)

    if avg_II is not None:
        if scatter:
            for var in var_II:
                ax.scatter(z, var, color='green', s=size, alpha=0.2)
        else:
            ax.plot(z, avg_II, color='green', lw=1.8, label='II→III→II')
            ax.fill_between(z, avg_II - std_II, avg_II + std_II, color='green', alpha=0.2)
    if avg_II_always is not None:
        if scatter:
            for var in var_II:
                ax.scatter(z, var, color='orange', s=size, alpha=0.2)
        else:
            ax.plot(z, avg_II_always, color='orange', lw=1.8, label='II')
            ax.fill_between(z, avg_II_always - std_II_always, avg_II_always + std_II_always, color='orange', alpha=0.2)
    if avg_CW is not None:
        if scatter:
            for var in var_I_CW:
                ax.scatter(z, var, color='blue', s=size, alpha=0.2)
        else:
            ax.plot(z, avg_CW, color='blue', lw=1.8, label='II→III→I, CW')
            ax.fill_between(z, avg_CW - std_CW, avg_CW + std_CW, color='blue', alpha=0.2)
    if avg_CCW is not None:
        if scatter:
            for var in var_I_CCW:
                ax.scatter(z, var, color='red', s=size, alpha=0.2)
        else:
            ax.plot(z, avg_CCW, color='red', lw=1.8, label='II→III→I, CCW')
            ax.fill_between(z, avg_CCW - std_CCW, avg_CCW + std_CCW, color='red', alpha=0.2)

    if title:
        ax.set_title(f"Average {label} vs z", pad=3)
    ax.set_xlabel("z (nm)")
    ax.set_ylabel(f"Average {label}")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.6)

    return fig, ax

def plot_energy_ratio_vs_z(ax, domains, Enum='Zeeman', Edenom='demag', transition=False, frame_offset=0, sII=5, sIII=1, legend=False, skipII=True, plot_lines=True, z_step_nm=3.2):
    """
    Plot the relative strength of Enum to Edenom energy vs z, categorized by final domain type.

    The ratio is computed as:
        ratio(z) = E_{Enum}_z[0][z] / E_{Enum}_z[0][z]

    Categories:
    1) Ends as Type-II (green)
    2) Ends as Type-I, γ < 0 (blue)
    3) Ends as Type-I, γ > 0 (red)
    """

    ratios_II = []
    ratios_II_always = []
    ratios_III_ever = []
    ratios_I_neg = []
    ratios_I_pos = []

    for domain_id, domain in domains.items():
        if domain.frames[0] == 0:
            continue  # skip domains starting at frame 0
        if len(domain.frames) <= abs(frame_offset):
            continue  # skip domains without enough frames
        if not domain.parent_ids:
            continue  # skip domains without parent IDs
        if domain.child_ids:
            continue  # skip domains without child IDs
        if all(x == 2 for x in domain.type) and not 'rotates' in domain.tags:
            continue

        # Check energy data availability
        if ((Enum and f'E_{Enum}_z' not in domain.energy) or (Edenom and f'E_{Edenom}_z' not in domain.energy)):
            continue

                # determine frame of transition
        if transition:
            frame_offset = next((i for i in range(len(domain.type)-1) if domain.type[i] == 2 and domain.type[i+1] == 3), frame_offset)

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

        final_type = domain.type[-1]

        # Categorize based on final type and helicity
        if final_type == 2:
            if 3 not in domain.type:
                if skipII:
                    continue
                ratios_II_always.append(ratio)
            else:
                ratios_II.append(ratio)
                ratios_III_ever.append(ratio)
        elif final_type == 1:
            ratios_III_ever.append(ratio)
            gammas = []
            for z in domain.gammas[-1]:
                gammas.append(np.mean(z))
            mean_gamma = np.mean(gammas)
            if mean_gamma < 0:
                ratios_I_neg.append(ratio)
            else:
                ratios_I_pos.append(ratio)

    Nz = domain.shape[2] #type: ignore

    mean_II, std_II = safe_mean_std(ratios_II)
    mean_II_always, std_II_always = safe_mean_std(ratios_II_always)
    mean_I_neg, std_I_neg = safe_mean_std(ratios_I_neg)
    mean_I_pos, std_I_pos = safe_mean_std(ratios_I_pos)

    # Plot (PRB style)
    if plot_lines:
        if mean_II_always is not None:
            ax.plot(z_step_nm*np.arange(Nz), mean_II_always, color='orange', lw=1.2, label='II')
            ax.fill_between(z_step_nm*np.arange(Nz), mean_II_always - std_II_always, mean_II_always + std_II_always, color='orange', alpha=0.2)
        if mean_II is not None:
            ax.plot(z_step_nm*np.arange(Nz), mean_II, color='green', lw=1.2, label='II→III→II')
            ax.fill_between(z_step_nm*np.arange(Nz), mean_II - std_II, mean_II + std_II, color='green', alpha=0.2)
        if mean_I_neg is not None:
            ax.plot(z_step_nm*np.arange(Nz), mean_I_neg, color='blue', lw=1.2, label='II→III→I, CW')
            ax.fill_between(z_step_nm*np.arange(Nz), mean_I_neg - std_I_neg, mean_I_neg + std_I_neg, color='blue', alpha=0.2)
        if mean_I_pos is not None:
            ax.plot(z_step_nm*np.arange(Nz), mean_I_pos, color='red', lw=1.2, label='II→III→I, CCW')
            ax.fill_between(z_step_nm*np.arange(Nz), mean_I_pos - std_I_pos, mean_I_pos + std_I_pos, color='red', alpha=0.2)
    else:
        labelII = True
        labelIII = True
        for ratio in ratios_II_always:
            if labelII:
                ax.scatter(z_step_nm*np.arange(Nz), ratio, color='orange', s=sII, marker='s', label='Type-II', alpha=0.2)
                labelII = False
            else:
                ax.scatter(z_step_nm*np.arange(Nz), ratio, color='orange', s=sII, marker='s', alpha=0.2)
        for ratio in ratios_III_ever:
            if labelIII:
                ax.scatter(z_step_nm*np.arange(Nz), ratio, color='green', s=sIII, label='Type-III', alpha=0.2)
                labelIII = False
            else:
                ax.scatter(z_step_nm*np.arange(Nz), ratio, color='green', s=sIII, alpha=0.2)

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
        ylabel = rf"$E^{{\mathrm{{{Enum_label}}}}}_{{\mathrm{{{Enum_region}}}}}$ (J)"
    ax.set_ylabel(ylabel, fontsize=8)
    if legend:
        ax.legend(frameon=True, fontsize=8)
    #ax.set_xticks(fontsize=8)
    #ax.set_yticks(fontsize=8)

    # PRB-style border
    for spine in plt.gca().spines.values():
        spine.set_linewidth(0.8)
    ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.6)

    return

def spherical_camera_pos(radius, elevation_deg, azimuth_deg, focal_point):
    elevation_rad = np.radians(elevation_deg)
    azimuth_rad = np.radians(azimuth_deg)

    x = radius * np.cos(elevation_rad) * np.cos(azimuth_rad)
    y = radius * np.cos(elevation_rad) * np.sin(azimuth_rad)
    z = radius * np.sin(elevation_rad)

    pos = np.array([x, y, z]) + focal_point
    return pos.tolist(), focal_point.tolist(), [0, 0, 1]  # camera_position tuple

def filter_frames(frames, domain_to_track=None, frame_buffer=[0,0]):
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

def pyvista_draw_frame(plotter, frames, color,
                       domain_to_track = None,
                       hide_others = True,
                       plot_bps = True,
                       label_domains = True,
                       font = 'arial', fontsize = 10):
    # initialize theme
    theme = pv.themes.DocumentProTheme()
    theme.font.family = font
    theme.font.size = fontsize
    plotter.theme = theme

    # import domains
    domains, values_arr = frames['domains'], frames[color]
    shape = domains[0].shape
    mask = np.zeros(shape).astype(bool)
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
    if color == 'gamma':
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
        cmap = 'viridis'
        plotter.add_mesh(contour, scalars="values", rgb=False, show_scalar_bar=False, cmap=cmap,
                         opacity=1, lighting=False, reset_camera=False)
    
    # Add labels for each domain
    if label_domains:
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
    if domain_to_track:
        return np.append(coms[key_to_track,:2],(shape[2]/2))
    else:
        return np.array(shape) / 2

def pyvista_generate_movie(frames, filename, color = 'gamma',
                           framerate = 6, zoom = 1, elevation = 30, azimuth = -60,
                           domain_to_track = None,
                           frame_buffer = [0,0],
                           hide_others = False,
                           plot_bps = True,
                           label_domains = True,
                           window_size = (720,720), off_screen = True):
    plotter = pv.Plotter(window_size=window_size, off_screen=off_screen)
    plotter.open_movie(filename, framerate=framerate)

    # Precompute camera position
    shape = np.array(frames[0]['domains'][0].shape, dtype=np.float32)
    radius = np.sqrt(np.sum(shape**2))
    camera = pv.Camera()
    camera.enable_parallel_projection()
    camera.parallel_scale = max(shape)/(2*zoom)
    camera.clipping_range = (0, 3000)

    filtered_frames, first_index, com0, last_index, com1, steps_to_go = filter_frames(frames, domain_to_track, frame_buffer)

    # iterate over frames
    for i, frame in enumerate(filtered_frames):
        absolute_index = i + (first_index - frame_buffer[0])
        print(f"Progress: {100 * i // steps_to_go:.0f}%")
        plotter.clear()  # removes previous frame's actors
        if absolute_index < first_index:
            # buffered frame before domain exists
            _ = pyvista_draw_frame(plotter, frame, color, plot_bps=plot_bps, hide_others=hide_others, label_domains=label_domains)
            focal_point = com0
        elif absolute_index > last_index:
            # buffered frame after domain exists
            _ = pyvista_draw_frame(plotter, frame, color, plot_bps=plot_bps, hide_others=hide_others, label_domains=label_domains)
            focal_point = com1
        else:
            # frame where domain actually exists
            focal_point = pyvista_draw_frame(plotter, frame, color, domain_to_track=domain_to_track, hide_others=hide_others, plot_bps=plot_bps, label_domains=label_domains)
        camera.position, camera.focal_point, camera.up = spherical_camera_pos(radius, elevation, azimuth, focal_point)
        plotter.camera = camera
        plotter.write_frame()
    print(f"Progress: 100%")

    plotter.close()


