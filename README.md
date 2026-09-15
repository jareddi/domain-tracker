# domain-tracker
Takes micromagnetic simulation output (.ovf files) and scrapes for perpendicular domains and their properties.

## Plot style

Importing `domain_tracker` applies its Physical Review B plotting defaults to
new Matplotlib figures. The style uses APS column widths, STIX text and math,
inward four-sided ticks, print-safe line weights, 600 dpi export, and a
colorblind-safe palette.

```python
import matplotlib.pyplot as plt

from domain_tracker import PRB_COLORS, prb_figsize, use_prb_style

use_prb_style()  # useful after another library has changed rcParams
fig, ax = plt.subplots(figsize=prb_figsize(columns=1))
ax.plot(x, y, color=PRB_COLORS["blue"])
```
