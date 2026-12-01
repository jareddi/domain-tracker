"""Public API for domain detection, tracking, analysis, and visualization.

Importing :mod:`domain_tracker` currently applies the package's Matplotlib
style globally.

TODO(doc): Confirm that the global plotting-style side effect is part of the
supported public API rather than behavior that should become opt-in.
"""

# Import tracker as a module object first (needed for __all__ unpacking)
from . import tracker
from .plot_style import (
    DOMAIN_TYPE_COLORS,
    PRB_COLORS,
    PRB_DOUBLE_COLUMN,
    PRB_RCPARAMS,
    PRB_SINGLE_COLUMN,
    prb_figsize,
    style_prb_axes,
    use_prb_style,
)

# Plotting is a first-class part of the package; give every package/notebook
# figure the same publication defaults unless the caller overrides them.
use_prb_style()

# Import symbols from submodules
from .tracker import (
    find_domains,
    track_domains_across_frames,
    generate_domain_chronology,
)
from .tracker_serialize import (
    save_domains_chron_hdf5,
    load_domains_chron_hdf5,
    load_domains_chron,
    convert_pickle_to_hdf5,
)
from .tracker_frames_serialize import (
    save_domains_frames_hdf5,
    load_domains_frames_hdf5,
)
from .tracker_stats_serialize import (
    load_domain_statistics,
    save_domain_statistics,
)
from .tracker_movie import pyvista_generate_movie
from .tracker_analysis import (
    compute_domain_statistics,
    harvest_bloch_line_orientations,
    repair_bloch_lines_from_local_swaps,
    plot_domains_z,
    plot_bl_height_over_time,
    plot_bl_angular_delta_over_time,
    plot_bl_orientation_over_time,
    plot_avg_var_vs_z,
    plot_energy_ratio_vs_z,
    plot_stripe_collapse,
    plot_transition_histogram,
    plot_transitions_and_domain_counts,
    plot_transitions_and_volumes,
    plot_energy_heatmap,
    plot_energy_representatives,
    plot_energy_heatmap_with_representatives,
    plot_typeI_initial_chirality_ratio,
    plot_typeII_initial_chirality_ratio,
    plot_surface_charge,
)
from .tracker_figures import (
    make_figure1,
    make_figure5,
    make_figure6,
    make_figure7,
    plot_domain_populations,
    plot_stripe_collapse_montage,
    plot_transition_counts,
    render_domain_transition_3d,
    transition_count_matrix,
)

# Define what is exported when using "from domain_tracker import *"
__all__ = [
    # Physical Review B plotting style
    'DOMAIN_TYPE_COLORS',
    'PRB_COLORS',
    'PRB_DOUBLE_COLUMN',
    'PRB_RCPARAMS',
    'PRB_SINGLE_COLUMN',
    'prb_figsize',
    'style_prb_axes',
    'use_prb_style',

    # tracker submodule symbols
    'find_domains',
    'track_domains_across_frames',
    'generate_domain_chronology',

    # tracker_serialize
    'save_domains_chron_hdf5',
    'load_domains_chron_hdf5',
    'load_domains_chron',
    'convert_pickle_to_hdf5',

    # tracker_frames_serialize
    'save_domains_frames_hdf5',
    'load_domains_frames_hdf5',

    # computed statistics cache
    'load_domain_statistics',
    'save_domain_statistics',

    # tracker_plotting
    'pyvista_generate_movie',

    # tracker_analysis
    'compute_domain_statistics',
    'harvest_bloch_line_orientations',
    'repair_bloch_lines_from_local_swaps',
    'plot_domains_z',
    'plot_bl_height_over_time',
    'plot_bl_angular_delta_over_time',
    'plot_bl_orientation_over_time',
    'plot_avg_var_vs_z',
    'plot_energy_ratio_vs_z',
    'plot_stripe_collapse',
    'plot_transition_histogram',
    'plot_transitions_and_domain_counts',
    'plot_transitions_and_volumes',
    'plot_energy_heatmap',
    'plot_energy_representatives',
    'plot_energy_heatmap_with_representatives',
    'plot_typeI_initial_chirality_ratio',
    'plot_typeII_initial_chirality_ratio',
    'plot_surface_charge',

    # manuscript figures
    'make_figure1',
    'make_figure5',
    'make_figure6',
    'make_figure7',
    'plot_domain_populations',
    'plot_stripe_collapse_montage',
    'plot_transition_counts',
    'render_domain_transition_3d',
    'transition_count_matrix',
]
