"""plot_nox_accumulation.py — NOx/HOx accumulation and NO₃⁻ sink during a nighttime SPE.

Demonstrates the new physics in SICReducedSolver that is absent from the
4-species GPI and 6-species models:

  1. NOx (NO) is produced at a rate αNOx × q ≈ 1.25 × q per ionisation event.
  2. At night (polar darkness), there is no Lyman-α photolysis to remove NO
     → NOx accumulates monotonically, growing over hours.
  3. Accumulated NOx converts CO₃⁻ → NO₃⁻ (terminal sink with no photodetachment),
     gradually sequestering negative charge into NO₃⁻.
  4. The combined effect is a reduction in effective negative-ion fraction λ
     compared to a model without NOx chemistry — meaning the GPI and 6-species
     models would overestimate λ and underestimate Ne during prolonged SPEs.

Figure layout
-------------
Panel (a): Nnox(h, t) heatmap — NOx altitude–time evolution
Panel (b): Nm_NO3(h, t) heatmap — NO₃⁻ terminal sink altitude–time
Panel (c): Nm_total comparison GPI vs SIC at 65 km — negative ion loading
Panel (d): Ne comparison GPI vs SIC at 65 km — electron density

Usage
-----
    python examples/plot_nox_accumulation.py

Output: nox_accumulation.png (300 dpi)
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from raidpy.chemistry.gpi import GPISolver
from raidpy.chemistry.sic_reduced import SICReducedSolver
from raidpy.plotter import (
    FS_LABEL,
    FS_LEGEND,
    FS_TITLE,
    create_comparison_figure,
    get_chemistry_palette,
    plot_altitude_time_heatmap,
    save_figure,
)

# ---------------------------------------------------------------------------
# Setup: altitude grid, 2-hour nighttime SPE
# ---------------------------------------------------------------------------

alts_km = np.arange(60.0, 91.0, 1.0)
nalt = len(alts_km)
ntime = 120
t_eval = np.arange(ntime) * 60.0
t_min = t_eval / 60.0


def baro(n0, H_km):
    return n0 * np.exp(-alts_km / H_km)


nn_bg = {
    "N2": baro(1.5e23, 7.0),
    "O2": baro(4.0e22, 7.0),
    "O": baro(5.0e20, 15.0),
    "He": baro(5.0e15, 50.0),
    "H": baro(1.0e14, 100.0),
    "nn": baro(1.9e23, 7.0),
    "NO": np.full(nalt, 5e15),
}
Tn_bg = np.maximum(250.0 - 50.0 * np.exp(-((alts_km - 85.0) ** 2) / 200.0), 150.0)
Te_bg = 200.0 + 1300.0 * (alts_km - 60.0) / 30.0
ne_iri = np.maximum(5e9 * np.exp(-0.5 * ((alts_km - 90.0) / 10.0) ** 2), 1e6)

q_profile = 2e7 * np.exp(-0.5 * ((alts_km - 65.0) / 6.0) ** 2)
q_nt = np.tile(q_profile, (ntime, 1))

_common = dict(
    q_nt=q_nt,
    Ne_iri=ne_iri,
    Tn=Tn_bg,
    Te=Te_bg,
    nn=nn_bg,
    alts_km=alts_km,
    t_eval=t_eval,
)

# ---------------------------------------------------------------------------
# Run solvers (nighttime: jNO = 0, γ = 0 → maximum NOx accumulation)
# ---------------------------------------------------------------------------

print("Running GPISolver (no NOx chemistry) …")
gpi_r = GPISolver(**_common).solve()

print("Running SICReducedSolver (nighttime, nox_bg=0) …")
sic_r = SICReducedSolver(**_common, daytime=False, nox_bg=0.0).solve()
sic_gpi = sic_r.to_gpi_result()

idx_65 = np.argmin(np.abs(alts_km - 65.0))
nm_sic_total = sic_r.Nm_O2 + sic_r.Nm_O3 + sic_r.Nm_CO3 + sic_r.Nm_NO3

# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

pal = get_chemistry_palette()
lw = 2.0

fig, axes = create_comparison_figure(
    suptitle=(
        "NOx Accumulation and NO₃⁻ Sink — Nighttime Polar SPE\n"
        "SICReducedSolver: constant q = 2×10⁷ m⁻³ s⁻¹ at 65 km, 2-hour run"
    ),
)

# ------ Panel (a): NOx(h, t) heatmap ------
ax = axes[0, 0]
plot_altitude_time_heatmap(
    ax,
    t_min,
    alts_km,
    sic_r.Nnox,
    cmap="YlOrRd",
    vmin=6,
    vmax=10,
    floor=1e3,
    colorbar_label=r"$\log_{10}(N_\mathrm{NOx}\ [\mathrm{m}^{-3}])$",
)
ax.axhline(65, color="white", lw=1.0, ls="--", alpha=0.7)
ax.text(5, 66, "q peak (65 km)", fontsize=9, color="white")
ax.set_ylim(60, 90)
ax.set_title(
    r"(a) $N_\mathrm{NOx}(h, t)$ — NOx accumulation (no photolysis)", fontsize=FS_TITLE
)

# ------ Panel (b): NO₃⁻(h, t) heatmap ------
ax2 = axes[0, 1]
plot_altitude_time_heatmap(
    ax2,
    t_min,
    alts_km,
    sic_r.Nm_NO3,
    cmap="PuBuGn",
    vmin=0,
    vmax=8,
    floor=1.0,
    colorbar_label=r"$\log_{10}(N_{\mathrm{NO_3^-}}\ [\mathrm{m}^{-3}])$",
)
ax2.axhline(65, color="white", lw=1.0, ls="--", alpha=0.7)
ax2.set_ylim(60, 90)
ax2.set_title(
    r"(b) $N_{\mathrm{NO_3^-}}(h, t)$ — terminal negative-ion sink", fontsize=FS_TITLE
)

# ------ Panel (c): Nm_total at 65 km — GPI vs SIC ------
ax3 = axes[1, 0]
ax3.plot(
    t_min, gpi_r.Nm[:, idx_65], color=pal["GPI"], lw=lw, label="GPI — Nm (4-species)"
)
ax3.plot(
    t_min,
    nm_sic_total[:, idx_65],
    color=pal["PolarGPI"],
    lw=lw,
    ls="--",
    label=r"SIC — $\Sigma N_{m}$ (O₂⁻+O₃⁻+CO₃⁻+NO₃⁻)",
)
ax3.plot(
    t_min,
    sic_r.Nm_NO3[:, idx_65],
    color=pal["SIC-reduced"],
    lw=1.5,
    ls=":",
    label=r"SIC — $N_{\mathrm{NO_3^-}}$ only",
)
ax3.set_xlabel("Time [min]", fontsize=FS_LABEL)
ax3.set_ylabel(r"$N_m$ [m⁻³] at 65 km", fontsize=FS_LABEL)
ax3.legend(fontsize=FS_LEGEND, loc="upper left")
ax3.grid(True, alpha=0.3)
ax3.set_title("(c) Total negative ions at h = 65 km", fontsize=FS_TITLE)

# ------ Panel (d): Ne at 65 km — GPI vs SIC ------
ax4 = axes[1, 1]
ax4.plot(t_min, gpi_r.Ne[:, idx_65], color=pal["GPI"], lw=lw, label="GPISolver $N_e$")
ax4.plot(
    t_min,
    sic_gpi.Ne[:, idx_65],
    color=pal["PolarGPI"],
    lw=lw,
    ls="--",
    label="SICReducedSolver $N_e$",
)
ax4.set_xlabel("Time [min]", fontsize=FS_LABEL)
ax4.set_ylabel(r"$N_e$ [m⁻³] at 65 km", fontsize=FS_LABEL)
ax4.legend(fontsize=FS_LEGEND)
ax4.grid(True, alpha=0.3)
ax4.set_title(
    "(d) Electron density at h = 65 km\n"
    "(SIC Ne differs from GPI due to NO₃⁻ sink changing λ_eff)",
    fontsize=FS_TITLE,
)

save_figure(fig, "nox_accumulation.png")
plt.show()
