"""Exploratory analysis helpers used by local notebooks.

This file overlaps substantially with :mod:`domain_tracker.tracker_analysis`
and should not be treated as a second public implementation.

TODO(refactor): Migrate any unique, still-used helpers into the package module,
update notebooks to import them there, and then remove this duplicate module.
"""

from domain_tracker import *
from domain_tracker import load_domains_chron_hdf5, save_domains_chron_hdf5
from domain_tracker.tracker_utils import cumulative_rotation, pack_mask, unpack_mask
from domain_tracker.tracker_movie import (
    plot_bl_height_over_time, 
    plot_bl_orientation_over_time,
    plot_energy_ratio_vs_z
)
from matplotlib.patheffects import withStroke
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.transforms import blended_transform_factory
from matplotlib.gridspec import GridSpec
import seaborn as sns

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
    'II':        'tab:orange',
    'II→III→II':      'tab:green',
    'II→III→I (CW)':  'tab:blue',
    'II→III→I (CCW)': 'tab:red',
}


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


# ============================================================================
# STATISTICS & DATA GENERATION
# ============================================================================

# TODO(refactor): Do not refactor this duplicate independently; consolidate it
# with ``domain_tracker.tracker_analysis.compute_domain_statistics``.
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
    
    # Volume arrays
    v_typeI_stripe = np.zeros(n_frames)
    v_typeII_stripe = np.zeros(n_frames)
    v_typeIII_stripe = np.zeros(n_frames)
    v_typeI = np.zeros(n_frames)
    v_typeII = np.zeros(n_frames)
    v_typeIII = np.zeros(n_frames)
    
    total_vol = domains_chron[0].shape[0] * domains_chron[0].shape[1] * domains_chron[0].shape[2] * (3.2e-9)**3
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
        if hasattr(domain, 'bl_orientations'):
            _, crossing_index = cumulative_rotation(domain.bl_orientations)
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
    transition_dict = {}
    
    for domain_idx, domain in domains_chron.items():
        transition_dict[domain_idx] = {}
        types = domain.type
        
        if types[0] == 1:
            idx_I.append(domain_idx)
            first_idx = 0
            last_idx = -1
        elif types[0] == 2:
            if all(x == 2 for x in types) and 'rotates' not in domain.tags:
                continue
            if all(x == 2 for x in types) and 'rotates' in domain.tags:
                idx_II.append(domain_idx)
                first_idx = 0
                last_idx = -1
            elif all(x in (2, 3) for x in types):
                idx_II_III_II.append(domain_idx)
                first_idx = next((i for i in range(len(types)-1) if types[i] == 2 and types[i+1] == 3), None)
                last_idx = max((i for i in range(len(types)-1) if types[i] == 3 and types[i+1] == 2), default=None)
            elif types[-1] == 1:
                try:
                    gammas = [np.mean(z) for z in domain.gamma[-1]]
                    if np.mean(gammas) < 0:
                        idx_II_III_I_CW.append(domain_idx)
                    else:
                        idx_II_III_I_CCW.append(domain_idx)
                except (TypeError, AttributeError):
                    idx_II_III_I_CCW.append(domain_idx)
                
                first_idx = next((i for i in range(len(types)-1) if types[i] == 2 and types[i+1] == 3), None)
                last_idx = max((i for i in range(len(types)-1) if types[i] == 3 and types[i+1] == 1), default=None)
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
        'v_typeI_stripe': v_typeI_stripe, 'v_typeII_stripe': v_typeII_stripe, 'v_typeIII_stripe': v_typeIII_stripe,
        'v_typeI': v_typeI, 'v_typeII': v_typeII, 'v_typeIII': v_typeIII,
        'bg_vol': bg_vol, 'total_vol': total_vol,
        'tr_stripe_II': tr_stripe_II, 'tr_I_III': tr_I_III, 'tr_II_III': tr_II_III,
        'tr_III_I_norot': tr_III_I_norot, 'tr_III_I_rot': tr_III_I_rot,
        'tr_III_II_norot': tr_III_II_norot, 'tr_III_II_rot': tr_III_II_rot,
        'rotations': rotations,
        'transition_dict': transition_dict,
        'idx_I': idx_I, 'idx_II': idx_II, 'idx_II_III_I_CW': idx_II_III_I_CW, 
        'idx_II_III_I_CCW': idx_II_III_I_CCW, 'idx_II_III_II': idx_II_III_II,
    }


# ============================================================================
# PLOT: Stripe domain collapse energy evolution
# ============================================================================

def plot_stripe_collapse(domains_chron, n_frames=400, simulation_duration=100, mag0=200, use_mag=True,
                        figsize=(3.3, 2.6), dpi=600, xmax=45, max_families=12, skip_domains=None):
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
        'Zeeman': '#d62728',        # red
        'Anis.': '#1f77b4',    # blue
        'Demag.': '#ff7f0e', # orange
        'Exch.': '#2ca02c',      # green
        'Total': '#9467bd'          # purple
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
    
    # Find all stripe domains
    stripe_domain_idxs = []
    for domain_idx, domain in domains_chron.items():
        if domain_idx not in skip_domains and np.any(domain.is_stripe, where=True):
            stripe_domain_idxs.append(domain_idx)
    
    # Create figure and axes
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    
    # Plot each stripe domain family
    for family_idx, domain_idx in enumerate(stripe_domain_idxs):
        if family_idx >= max_families:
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
                if family_idx == 0:
                    line, = ax.plot(time, stripe_energy, label=labels[e_cut],
                                   color=colors[labels[e_cut]], linewidth=1.2, alpha=0.7)
                    ax.plot(time[-1], stripe_energy[-1], color=colors[labels[e_cut]],
                           marker=markers[family_idx], markersize=4)
                else:
                    ax.plot(time, stripe_energy, color=colors[labels[e_cut]],
                           linewidth=1.2, alpha=0.7)
                    ax.plot(time[-1], stripe_energy[-1], color=colors[labels[e_cut]],
                           marker=markers[family_idx], markersize=4)
    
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
    
    # Transition arrays (5 main transitions)
    counts_hist = [
        stats['tr_stripe_II'], stats['tr_I_III'], stats['tr_II_III'],
        stats['tr_III_I_norot'], stats['tr_III_I_rot'],
        stats['tr_III_II_norot'], stats['tr_III_II_rot'],
        stats['rotations']
    ]
    labels_hist = [
        'Stripe → II', 'I → III', 'II → III',
        'III → I', 'III → I, >90° rot.',
        'III → II', 'III → II, >90° rot.', '180° rotation'
    ]
    colors_hist = ["#d62728", "#1f77b4", "#ff7f0e", "#2ca02c", "#71d671", "#9467bd", "#c3a1e0", "gray"]
    
    # Binning
    bins = np.arange(xs[0], xs[-1] + bin_width, bin_width)
    x_positions = bins[:-1]
    all_binned_counts = [np.histogram(xs, bins=bins, weights=c)[0] for c in counts_hist]
    
    # Stacked bars
    bottom = np.zeros_like(x_positions)
    bar_handles = []
    for binned_counts, color, label in zip(all_binned_counts, colors_hist, labels_hist):
        bars = ax.bar(x_positions, binned_counts, bottom=bottom, width=bin_width,
                      align='edge', color=color, label=label, edgecolor='black', linewidth=0.5)
        bottom += binned_counts
        bar_handles.append(bars[0])
    
    # Line plot overlay (domain counts)
    effect = withStroke(linewidth=1.5, foreground="white")
    lines = [stats['n_typeII_stripe'], stats['n_typeI'], stats['n_typeII'], stats['n_typeIII']]
    labels_line = ['Stripe', 'Type-I', 'Type-II', 'Type-III']
    line_handles = []
    colors_line = ["#d62728", "#1f77b4", "#ff7f0e", "#2ca02c"]
    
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
    colors_hist = ["#d62728", "#1f77b4", "#ff7f0e", "#2ca02c", "#71d671", "#9467bd", "#c3a1e0"]
    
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
    colors_line = ["#d62728", "#1f77b4", "#ff7f0e", "#2ca02c"]
    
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
    
    colors_area = ["#d62728", "#1f77b4", "#ff7f0e", "#2ca02c"]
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
    
    cmap = plt.cm.plasma.copy()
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
        dom_types = domains_chron[d_idx].type
        if all(t == 2 for t in dom_types):
            type_label = 'II'
        elif all(t in (2, 3) for t in dom_types):
            type_label = 'II→III→II'
        elif dom_types[-1] == 1 and 3 in dom_types:
            try:
                gammas = [np.mean(z) for z in domains_chron[d_idx].gamma[-1]]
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


# TODO(refactor): Consolidate with the package implementation before modifying
# this long plotting function.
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
    
    cmap = plt.cm.plasma.copy()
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
        dom_types = domains_chron[d_idx].type
        if all(t == 2 for t in dom_types):
            type_label = 'II'
        elif all(t in (2, 3) for t in dom_types):
            type_label = 'II→III→II'
        elif dom_types[-1] == 1 and 3 in dom_types:
            try:
                gammas = [np.mean(z) for z in domains_chron[d_idx].gamma[-1]]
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
# PLOT: Depth-dependent energy (z-profiles)
# ============================================================================

def plot_energy_depth_profiles(domains_chron, stats=None, frame_key='t1', frame_offset=0,
                              contributions=None, figsize=(7, 3), dpi=600, show_std=True, y_depth_ticks=None):
    """
    Plot energy as function of depth for domains grouped by type category.
    
    Automatically categorizes domains by type using stats or domain.type fallback,
    with consistent coloring via TYPE_COLOR_MAP across all energy plots.
    
    Parameters
    ----------
    domains_chron : dict
        Domain chronology dictionary
    stats : dict or None
        Statistics dict (from compute_domain_statistics). Contains transition_dict and category indices.
    frame_key : str
        Key in transition_dict to use (e.g., 't1', 't2', etc.)
    frame_offset : int
        Offset to apply to the frame index
    contributions : list or None
        Energy terms to plot (e.g., ['E_Zeeman_z', 'E_anis_z', 'E_demag_z', 'E_exch_z'])
    show_std : bool
        Whether to show std dev bands for averaged categories
    y_depth_ticks : array-like or None
        Optional tick values for depth axis. If provided, overrides auto-generated ticks.
    
    Returns
    -------
    fig, axes : Figure and axes array
    """
    # Extract transition_dict from stats
    if stats is None:
        raise ValueError("stats dict is required to access transition_dict")
    transition_dict = stats.get('transition_dict', {})
    if contributions is None:
        contributions = ['E_Zeeman_z', 'E_anis_z', 'E_demag_z', 'E_exch_z']
    
    # Extract voxel size from reference domain
    ref_dom = next(iter(domains_chron.values()))
    n_depth = ref_dom.shape[2]
    _, _, dz = ref_dom.voxel
    dV = np.prod(ref_dom.voxel)
    
    n_cols = len(contributions)
    
    # Build domain_id → (color, type_label) mapping from stats
    id_to_type = {}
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
    
    # Group domains by type_label
    categories = {}
    for d_idx, (color, type_label) in id_to_type.items():
        if type_label not in categories:
            categories[type_label] = []
        categories[type_label].append(d_idx)
    
    # Build energy data per category
    category_data = {}
    cat_names = list(categories.keys())
    
    # Map category names to colors using TYPE_COLOR_MAP
    cat_colors = {}
    for cat_name in cat_names:
        cat_colors[cat_name] = TYPE_COLOR_MAP.get(cat_name, 'gray')
    
    for cat_idx, (cat_name, domain_ids) in enumerate(categories.items()):
        category_data[cat_name] = {}
        for contrib in contributions:
            # Shape: (n_domains, n_depth)
            data = np.zeros((len(domain_ids), n_depth))
            for row, d_idx in enumerate(domain_ids):
                if d_idx not in domains_chron:
                    continue
                dom = domains_chron[d_idx]
                if d_idx not in transition_dict or frame_key not in transition_dict[d_idx]:
                    continue
                frame_idx = transition_dict[d_idx][frame_key] + frame_offset
                if contrib in dom.energy and frame_idx < len(dom.energy[contrib]):
                    data[row, :] = dV * np.array(dom.energy[contrib][frame_idx])
            
            category_data[cat_name][contrib] = data
    
    # Create figure
    fig, axes = plt.subplots(1, n_cols, figsize=figsize, sharex='col', sharey='row',
                            constrained_layout=True, dpi=dpi)
    fig.subplots_adjust(top=0.92, bottom=0.08, left=0.06, right=0.98, wspace=0.05)
    
    if n_cols == 1:
        axes = np.array([axes])
    
    # Plot depth profiles
    for col, contrib in enumerate(contributions):
        ax = axes[col]
        ax.axhline(0, color='0.6', linestyle='-', linewidth=0.8)
        ax.set_axisbelow(True)
        ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.6)
        ax.set_title(contrib, fontsize=8)
        
        # Depth coordinates (in nm)
        zs_nm = dz * 1e9 * np.arange(n_depth)
        
        # Plot each category
        for cat_name in cat_names:
            if cat_name not in category_data or contrib not in category_data[cat_name]:
                continue
            
            data = category_data[cat_name][contrib]
            avg = np.average(data, axis=0) if data.shape[0] > 0 else np.zeros(n_depth)
            std = np.std(data, axis=0) if data.shape[0] > 0 else np.zeros(n_depth)
            
            color = cat_colors.get(cat_name, 'gray')
            ax.plot(zs_nm, avg, lw=1.0, color=color, label=cat_name)
            
            if show_std:
                ax.fill_between(zs_nm, avg - std, avg + std, color=color, alpha=0.3)
        
        # Depth axis
        ax.set_xlabel("Depth (nm)", fontsize=8)
        ax.set_xlim(0, dz * 1e9 * (n_depth - 1))
        if y_depth_ticks is None:
            default_ticks = dz * 1e9 * np.linspace(0, n_depth, 5)
            ax.set_xticks(default_ticks)
            ax.set_xticklabels([f"{t:.0f}" for t in default_ticks], fontsize=7)
        else:
            ax.set_xticks(y_depth_ticks)
            ax.set_xticklabels([f"{t:.0f}" for t in y_depth_ticks], fontsize=7)
        
        if col == 0:
            ax.set_ylabel(f"Energy (J)", fontsize=8)
        
        ax.tick_params(labelsize=7)
        
        if col == 0:
            ax.legend(frameon=True, fontsize=7, loc='lower center', 
                     facecolor="white", edgecolor="black", framealpha=1.0, fancybox=False)
    
    return fig, axes


def plot_energy_depth_heatmap(domains_chron, stats=None, frame_key='t1', frame_offset=0,
                             contributions=None, figsize=(7, 3), dpi=600):
    """
    Plot energy heatmap as function of depth (z-coordinate) for all domains.
    
    Parameters
    ----------
    domains_chron : dict
        Domain chronology dictionary
    stats : dict or None
        Statistics dict (from compute_domain_statistics). Contains transition_dict.
    frame_key : str
        Key in transition_dict to use
    frame_offset : int
        Offset to apply to frame index
    contributions : list or None
        Energy terms to plot
    
    Returns
    -------
    fig, axes : Figure and axes array
    """
    # Extract transition_dict from stats
    if stats is None:
        raise ValueError("stats dict is required to access transition_dict")
    transition_dict = stats.get('transition_dict', {})
    
    # Extract voxel size from reference domain
    ref_dom = next(iter(domains_chron.values()))
    n_depth = ref_dom.shape[2]
    _, _, dz = ref_dom.voxel
    dV = np.prod(ref_dom.voxel)
    
    if contributions is None:
        contributions = ['E_Zeeman_z', 'E_anis_z', 'E_demag_z', 'E_exch_z']
    
    # Build domain_id → type_label mapping from stats
    id_to_type = {}
    _type_cats = [
        ('II',        stats.get('idx_II', [])),
        ('II→III→II',      stats.get('idx_II_III_II', [])),
        ('II→III→I (CW)',  stats.get('idx_II_III_I_CW', [])),
        ('II→III→I (CCW)', stats.get('idx_II_III_I_CCW', [])),
    ]
    for type_label, ids in _type_cats:
        for d_idx in ids:
            id_to_type[d_idx] = type_label
    
    # Group domains and build categories
    categories = {}
    for d_idx, type_label in id_to_type.items():
        if type_label not in categories:
            categories[type_label] = []
        categories[type_label].append(d_idx)
    
    n_cols = len(contributions)
    
    # Sort domains by category
    sorted_indices = []
    category_bounds = []
    cat_names = []
    for cat_name, inds in categories.items():
        inds_sorted = sorted(inds, key=lambda i: domains_chron[i].frames[0] if i in domains_chron else 10**9)
        sorted_indices.extend(inds_sorted)
        category_bounds.append(len(sorted_indices))
        cat_names.append(cat_name)
    
    n_domains = len(sorted_indices)
    ref_dom = next(iter(domains_chron.values()))
    n_depth = ref_dom.shape[2]
    
    # Build energy matrices
    energy_data = {}
    for contrib in contributions:
        data = np.zeros((n_domains, n_depth))
        for row, d_idx in enumerate(sorted_indices):
            if d_idx not in domains_chron:
                continue
            dom = domains_chron[d_idx]
            if d_idx not in transition_dict or frame_key not in transition_dict[d_idx]:
                continue
            frame_idx = transition_dict[d_idx][frame_key] + frame_offset
            if contrib in dom.energy and frame_idx < len(dom.energy[contrib]):
                data[row, :] = dV * np.array(dom.energy[contrib][frame_idx])
        energy_data[contrib] = data
    
    # Global color scaling
    all_vals = np.concatenate([energy_data[c].ravel() for c in contributions])
    all_vals = all_vals[~np.isnan(all_vals)]
    vmin, vmax = all_vals.min(), all_vals.max()
    
    # Create figure
    fig, axes = plt.subplots(1, n_cols, figsize=figsize, sharex='col', sharey='row',
                            constrained_layout=True, dpi=dpi)
    fig.subplots_adjust(top=0.92, bottom=0.08, left=0.06, right=0.98, wspace=0.05)
    
    if n_cols == 1:
        axes = np.array([axes]).reshape(1, 1)
    else:
        axes = axes.reshape(1, n_cols)
    
    cmap = plt.cm.plasma.copy()
    cmap.set_bad(color="lightgray")
    
    zs_nm = dz * 1e9 * np.arange(n_depth)
    z_extent = [zs_nm[0], zs_nm[-1], 0, n_domains]
    
    im = None
    for col, contrib in enumerate(contributions):
        ax = axes[0, col]
        im = ax.imshow(energy_data[contrib], aspect='auto', interpolation='none',
                       cmap=cmap, vmin=vmin, vmax=vmax, origin='lower',
                       extent=z_extent)
        ax.set_title(contrib, fontsize=8)
        ax.set_yticks([])
        
        if col == 0:
            ax.set_ylabel("Domains", fontsize=8)
        
        # Category separators
        prev = 0
        for bound, cname in zip(category_bounds, cat_names):
            ax.axhline(bound, color='white', linestyle='--', lw=0.6, alpha=0.9)
            y_center = (prev + bound) / 2.0
            trans = blended_transform_factory(ax.transAxes, ax.transData)
            ax.text(0.98, y_center, cname, transform=trans, ha='right', va='center',
                   fontsize=7, color='black', bbox=dict(facecolor='white', alpha=0.8, pad=2, lw=0))
            prev = bound
        
        ax.set_xlabel("Depth (nm)", fontsize=8)
        ax.set_xticks(dz * 1e9 * np.linspace(0, n_depth, 5))
        ax.set_xticklabels([f"{t:.0f}" for t in dz * 1e9 * np.linspace(0, n_depth, 5)], fontsize=7)
        ax.tick_params(labelsize=7)
    
    # Colorbar
    cbar = fig.colorbar(im, ax=axes, location='bottom', fraction=0.025, pad=0.01, aspect=35)
    cbar.set_label("Energy (J)", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    
    return fig, axes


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

        if domain.type[-1] != 1:
            continue

        try:
            chirality_ratio = _chirality_ratio_from_gamma_frame(domain.gamma[0], use_helicity=use_helicity)
            final_gamma = _mean_gamma_frame(domain.gamma[-1])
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
        (ratio_I_neg, 'Type-I, CW', "blue"),
        (ratio_I_pos, 'Type-I, CCW', "red"),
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
        if domain.type[-1] != 2:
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
        ax.hist(ratio_II, bins=bins, color="orange", alpha=1, label='Type-II')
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

## Surface Charge Analysis

def filter_domains(domain, frame_offset=0, skipII=False):
    """
    Filter domains based on criteria.
    
    Parameters
    ----------
    domain : DomainChron
        Domain to filter
    frame_offset : int
        Frame offset (unused for now, for future filtering)
    skipII : bool
        If True, skip Type-II domains that never became Type-III
    
    Returns
    -------
    bool
        True if domain should be SKIPPED, False if it should be processed
    """
    if skipII:
        # Skip if final type is Type-II and never became Type-III
        if 2 in domain.type and 3 not in domain.type:
            return True
    return False


# TODO(refactor): Consolidate with the package implementation before separating
# aggregation from plotting.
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
        final_type = domain.type[-1]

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
                gamma_final = domain.gamma[-1]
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
        colors = ['#2ca02c', '#1f77b4', '#CC3311']
    else:
        data0 = [sigma0_II_always, sigma0_II, sigma0_I_CW, sigma0_I_CCW]
        data1 = [sigma1_II_always, sigma1_II, sigma1_I_CW, sigma1_I_CCW]
        data_ratio = [ratio_II_always, ratio_II, ratio_I_CW, ratio_I_CCW]
        xticks = [0, 1, 2, 3]
        labels = ['II', 'II→III→II', 'II→III→I, CW', 'II→III→I, CCW']
        colors = ['#ff7f0e', '#2ca02c', '#1f77b4', '#CC3311']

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
