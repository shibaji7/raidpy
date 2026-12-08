"""plot_chemistry_comparison.py — Compare all four D-region chemistry solvers.

Runs the same synthetic SPE-like particle ionisation rate through all four
solvers (GPISolver, PolarGPISolver, SixSpeciesSolver, SICReducedSolver) and
compares their Ne(h, t) output as:

  Panel (a): Ne(h) vertical profiles at flare peak (t = 20 min)
  Panel (b): Ne(t) time series at 70 km for each solver
  Panel (c): λ_eff(h) = Nm_total / Ne at peak, showing negative-ion regime
  Panel (d): Positive-ion breakdown for SixSpecies at peak (NO⁺, O₂⁺, cluster)

Physical context
----------------
The four models differ most significantly below 80 km where cluster-ion
chemistry dominates and the negative-ion fraction λ can exceed 10.  The
SIC-reduced model additionally tracks NOx / HOx production, which matters for
long-duration events but is minor over the 60-minute window shown here.

Usage
-----
    python examples/plot_chemistry_comparison.py

Output: chemistry_comparison.png (300 dpi)
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from raidpy.chemistry.gpi import GPISolver
from raidpy.chemistry.polar_gpi import PolarGPISolver
from raidpy.chemistry.sic_reduced import SICReducedSolver
from raidpy.chemistry.six_species import SixSpeciesSolver
from raidpy.plotter import (
    FS_ANNOT,
    FS_LABEL,
    FS_LEGEND,
    FS_TITLE,
    add_altitude_marker,
    create_comparison_figure,
    get_chemistry_palette,
    plot_altitude_profile,
    save_figure,
)

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

alts_km = np.arange(60.0, 91.0, 1.0)
nalt = len(alts_km)
ntime = 60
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

t_peak = 20.0
rise = np.exp(-0.5 * ((t_min - t_peak) / 3.0) ** 2)
decay = np.exp(-0.04 * np.maximum(t_min - t_peak, 0.0))
t_factor = np.where(t_min < t_peak, rise, decay * rise.max())
q_nt = np.outer(t_factor, 1e8 * np.exp(-0.5 * ((alts_km - 70.0) / 5.0) ** 2))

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
# Run solvers
# ---------------------------------------------------------------------------

print("Running GPISolver …")
gpi_r = GPISolver(**_common).solve()

print("Running PolarGPISolver (MLAT=72°, polar day) …")
pol_r = PolarGPISolver(**_common, mlat=72.0, polar_night=False).solve()

print("Running SixSpeciesSolver (daytime) …")
six_r = SixSpeciesSolver(**_common, daytime=True).solve()

print("Running SICReducedSolver (daytime, nox_bg=0) …")
sic_r = SICReducedSolver(**_common, daytime=True, nox_bg=0.0).solve()

six_gpi = six_r.to_gpi_result()
sic_gpi = sic_r.to_gpi_result()

t_idx_peak = 20
idx_70 = np.argmin(np.abs(alts_km - 70.0))


def lam_eff(r, t):
    return np.maximum(r.Nm[t], 0.0) / np.maximum(r.Ne[t], 1e-10)


lam_gpi = lam_eff(gpi_r, t_idx_peak)
lam_pol = lam_eff(pol_r, t_idx_peak)
lam_six = lam_eff(six_gpi, t_idx_peak)
lam_sic = lam_eff(sic_gpi, t_idx_peak)

# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

pal = get_chemistry_palette()
lw = 2.0

fig, axes = create_comparison_figure(
    suptitle=(
        "D-region Chemistry Solver Comparison\n"
        "Synthetic SPE ionisation: 10⁸ m⁻³ s⁻¹ peak at 70 km, onset t = 20 min"
    ),
)

# ------ Panel (a): Ne(h) at peak ------
ax_a = axes[0, 0]
plot_altitude_profile(
    ax_a,
    gpi_r.Ne[t_idx_peak],
    alts_km,
    color=pal["GPI"],
    lw=lw,
    label="GPISolver (mid-lat)",
)
plot_altitude_profile(
    ax_a,
    pol_r.Ne[t_idx_peak],
    alts_km,
    color=pal["PolarGPI"],
    lw=lw,
    ls="--",
    label="PolarGPISolver (72°N)",
)
plot_altitude_profile(
    ax_a,
    six_gpi.Ne[t_idx_peak],
    alts_km,
    color=pal["6-species"],
    lw=lw,
    ls="-.",
    label="SixSpeciesSolver",
)
plot_altitude_profile(
    ax_a,
    sic_gpi.Ne[t_idx_peak],
    alts_km,
    color=pal["SIC-reduced"],
    lw=lw,
    ls=":",
    label="SICReducedSolver",
)
ax_a.semilogx(ne_iri, alts_km, "k--", lw=1.0, alpha=0.5, label="IRI background")
ax_a.set_xlabel(r"$N_e$ [m⁻³]", fontsize=FS_LABEL)
ax_a.set_ylabel("Altitude [km]", fontsize=FS_LABEL)
ax_a.set_xlim(1e6, 1e12)
ax_a.set_ylim(60, 90)
add_altitude_marker(ax_a, 70, text_x=1.2e6)
ax_a.legend(fontsize=FS_LEGEND, loc="upper right")
ax_a.grid(True, which="both", alpha=0.3, lw=0.5)
ax_a.set_title("(a) $N_e(h)$ at peak (t = 20 min)", fontsize=FS_TITLE)

# ------ Panel (b): Ne(t) at 70 km ------
ax_b = axes[0, 1]
ax_b.plot(t_min, gpi_r.Ne[:, idx_70], color=pal["GPI"], lw=lw, label="GPISolver")
ax_b.plot(
    t_min,
    pol_r.Ne[:, idx_70],
    color=pal["PolarGPI"],
    lw=lw,
    ls="--",
    label="PolarGPISolver",
)
ax_b.plot(
    t_min,
    six_gpi.Ne[:, idx_70],
    color=pal["6-species"],
    lw=lw,
    ls="-.",
    label="SixSpeciesSolver",
)
ax_b.plot(
    t_min,
    sic_gpi.Ne[:, idx_70],
    color=pal["SIC-reduced"],
    lw=lw,
    ls=":",
    label="SICReducedSolver",
)
ax_b.axvline(t_peak, color="gray", lw=1.0, ls="--", alpha=0.6, label="SPE peak")
ax_b.set_xlabel("Time [min]", fontsize=FS_LABEL)
ax_b.set_ylabel(r"$N_e$ [m⁻³] at 70 km", fontsize=FS_LABEL)
ax_b.legend(fontsize=FS_LEGEND, loc="upper right")
ax_b.grid(True, alpha=0.3, lw=0.5)
ax_b.set_title("(b) $N_e(t)$ at h = 70 km", fontsize=FS_TITLE)

# ------ Panel (c): λ_eff(h) at peak ------
ax_c = axes[1, 0]
ax_c.semilogx(lam_gpi, alts_km, color=pal["GPI"], lw=lw)
ax_c.semilogx(lam_pol, alts_km, color=pal["PolarGPI"], lw=lw, ls="--")
ax_c.semilogx(lam_six, alts_km, color=pal["6-species"], lw=lw, ls="-.")
ax_c.semilogx(lam_sic, alts_km, color=pal["SIC-reduced"], lw=lw, ls=":")
ax_c.axvline(1.0, color="black", lw=1.0, ls=":", alpha=0.5)
ax_c.text(1.2, 61, "λ = 1\n(equal e⁻ and N⁻)", fontsize=FS_ANNOT, va="bottom")
ax_c.set_xlabel(r"$\lambda_\mathrm{eff} = N_m / N_e$", fontsize=FS_LABEL)
ax_c.set_ylabel("Altitude [km]", fontsize=FS_LABEL)
ax_c.set_xlim(1e-3, 1e3)
ax_c.set_ylim(60, 90)
ax_c.grid(True, which="both", alpha=0.3, lw=0.5)
ax_c.set_title("(c) Negative-ion fraction λ at peak", fontsize=FS_TITLE)

# ------ Panel (d): SixSpecies ion breakdown at peak ------
ax_d = axes[1, 1]
ax_d.semilogx(
    six_r.Np_NO[t_idx_peak],
    alts_km,
    color=pal["PolarGPI"],
    lw=lw,
    label="NO⁺ (primary)",
)
ax_d.semilogx(
    six_r.Np_O2[t_idx_peak],
    alts_km,
    color=pal["GPI"],
    lw=lw,
    ls="--",
    label="O₂⁺ (primary)",
)
ax_d.semilogx(
    six_r.Np_cl[t_idx_peak],
    alts_km,
    color=pal["6-species"],
    lw=lw,
    ls="-.",
    label="H₃O⁺·(H₂O)n (cluster)",
)
ax_d.semilogx(
    six_r.Nm_O2[t_idx_peak], alts_km, color="#AA3377", lw=lw, ls=":", label="O₂⁻"
)
ax_d.semilogx(
    six_r.Nm_CO3[t_idx_peak],
    alts_km,
    color="#7A6A00",
    lw=lw,
    ls=(0, (5, 2)),
    label="CO₃⁻",
)
ax_d.set_xlabel("Ion density [m⁻³]", fontsize=FS_LABEL)
ax_d.set_xlim(1e4, 1e12)
ax_d.set_ylim(60, 90)
ax_d.legend(fontsize=FS_LEGEND, loc="upper right")
ax_d.grid(True, which="both", alpha=0.3, lw=0.5)
ax_d.set_title("(d) Ion species breakdown — SixSpeciesSolver at peak", fontsize=FS_TITLE)

save_figure(fig, "chemistry_comparison.png")
plt.show()
