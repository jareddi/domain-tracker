# domain-tracker

A Python package built for detecting, tracking, and analyzing perpendicular
magnetic domains in **MuMax3 simulation output stored as OVF files**.

The package extracts domain geometry and magnetization-derived properties,
follows domains across simulation frames, and provides statistics, plots,
and 3D movies.

## Features

- Detect domains and stitch contours across periodic boundaries.
- Calculate geometric properties, winding values, helicity, Bloch-line
  information, and domain-wall widths.
- Track domain continuations and parent/child relationships across frames.
- Categorize domain histories and summarize populations, volumes, and transitions.
- Integrate available energy-density fields over domain cores and walls.
- Save intermediate frames and domain chronologies to HDF5.
- Generate Matplotlib plots, manuscript figures, and PyVista movies.

## Environment

The repository includes [environment.yml](environment.yml), which defines the
`domaintracker` Conda environment, and [pyproject.toml](pyproject.toml), which
contains package metadata and dependencies.

Installation instructions are being finalized. Some functionality requires
additional dependencies: magnetic-induction panels use `ltempy`, and movie
generation uses PyVista and FFmpeg.

## Input files

The current filename parser expects MuMax3 magnetization files named with the
prefix `m` and a six-digit frame index:

```text
m000000.ovf
m000001.ovf
m000002.ovf
```

Pass filenames as `pathlib.Path` objects. When energy processing is enabled,
corresponding energy-density files must have compatible indexed filenames
and field names.

## Quick start

The basic workflow is detection → tracking → chronology assembly →
categorization → statistics.

```python
from pathlib import Path

from domain_tracker import (
    compute_domain_statistics,
    find_domains,
    generate_domain_chronology,
    save_domains_chron_hdf5,
    track_domains_across_frames,
)

ovf_directory = Path("/path/to/simulation")
filenames = sorted(ovf_directory.glob("m*.ovf"))

# Detect domains without requiring energy-density files.
frames = find_domains(filenames, energy=False)

# Matching modifies tracking IDs and lineage information in place.
track_domains_across_frames(
    frames,
    reset=True,
    iou_thresh=0.8,
    con_thresh=0.8,
)

domains_chron = generate_domain_chronology(frames)

# Categorize live chronology objects before type-based analysis or saving.
for domain in domains_chron.values():
    domain.categorize(
        thresh=0.99,
        partial_lifetime_thresh=5,
    )

stats = compute_domain_statistics(domains_chron)
save_domains_chron_hdf5(domains_chron, "domains_chron.h5")
```

Tracking and classification thresholds affect the resulting identities,
relationships, and categories. Record the values used for each analysis.

## Saving and loading

Use HDF5 to retain processed results without repeatedly reading the OVF files.

```python
from domain_tracker import (
    load_domains_chron_hdf5,
    save_domain_statistics,
    save_domains_frames_hdf5,
)

# Intermediate per-frame domain data.
save_domains_frames_hdf5(frames, "domains_frames.h5")

# Categorized domain histories.
loaded_domains = load_domains_chron_hdf5("domains_chron.h5")

# Cached aggregate statistics.
save_domain_statistics(stats, "domain_stats.npz")
```

HDF5-loaded chronologies expose saved attributes but are not live `DomainChron`
instances. They do not retain methods such as `categorize()`: categorize before
saving.

Legacy pickle input is supported for migration. Only load pickle files from
trusted sources.

## Plot style

Importing `domain_tracker` applies its Physical Review B-oriented defaults
globally to new Matplotlib figures. Defaults include APS column widths,
sans-serif text, inward four-sided ticks, thin line weights, a colorblind-safe
palette, and 600 dpi export.

```python
import matplotlib.pyplot as plt

from domain_tracker import PRB_COLORS, prb_figsize, use_prb_style

use_prb_style()
fig, ax = plt.subplots(figsize=prb_figsize(columns=1))
ax.plot(x, y, color=PRB_COLORS["blue"])
```

Package plotting functions cover domain populations, transitions, Bloch-line
behavior, energy evolution, depth profiles, and surface charge.
`pyvista_generate_movie` provides 3D movie rendering.

## Source organization

The reusable Python implementation lives in `src/domain_tracker/`.

The included Jupyter notebooks were used for analysis supporting an in-progress
paper on mixed-topology magnetic domains. They document the paper-specific
workflows and exploratory analyses.

- `tracker.py`: domain models, detection, tracking, and chronologies.
- `tracker_contours.py`, `tracker_properties.py`, `tracker_mag.py`: contour
  processing and property calculations.
- `tracker_analysis.py`: aggregate statistics and analytical plots.
- `tracker_figures.py`: composite manuscript figures and 3D rendering.
- `tracker_movie.py`: movie generation.
- `tracker_serialize.py`, `tracker_frames_serialize.py`,
  `tracker_stats_serialize.py`: persistence.
- `plot_style.py`: shared Matplotlib styling.
- `tracker_utils.py`, `tracker_dilate.py`: supporting utilities.

## Interpretation notes

- Simulation frame identifiers and chronology-list positions are not
  interchangeable.
- Supply an explicit frame interval or field schedule before converting frame
  numbers to time or magnetic field.
- Type `0` denotes a partial-depth state; distinguish it from normal
  Type-I/II/III comparisons.
- Recompute statistics after changing categorization or chronology data.
- Statistics currently expect chronology key `0` to provide simulation shape
  and voxel metadata.
- Notebook outputs may reflect older executions; rerun examples against the
  current source.

## License

MIT. See [LICENSE](LICENSE).
