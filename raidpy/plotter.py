"""plotter.py — Shared matplotlib utilities for raidpy figures.

All functions follow the same conventions used across the raidpy example
gallery: Paul Tol's muted colour palette, publication-quality defaults
(300 dpi, bbox_inches="tight"), and D-region altitude limits (60–120 km).

Font size constants
-------------------
FS_LABEL  = 12   axis labels
FS_TITLE  = 11   panel sub-titles  "(a) …"
FS_SUPER  = 13   figure suptitle
FS_LEGEND =  9   legend entries
FS_ANNOT  =  9   in-axes text annotations

Typical import
--------------
::

    from raidpy.plotter import (
        create_comparison_figure,
        plot_altitude_time_heatmap,
        plot_altitude_profile,
        add_altitude_marker,
        get_chemistry_palette,
        save_figure,
    )
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

try:
    import matplotlib.gridspec as gridspec
    import matplotlib.pyplot as plt
    from matplotlib.axes import Axes
    from matplotlib.colorbar import Colorbar
    from matplotlib.figure import Figure

    _MPL_AVAILABLE = True
except ImportError:  # pragma: no cover
    _MPL_AVAILABLE = False

# ---------------------------------------------------------------------------
# Font-size constants
# ---------------------------------------------------------------------------

FS_LABEL = 12
FS_TITLE = 11
FS_SUPER = 13
FS_LEGEND = 9
FS_ANNOT = 9

# ---------------------------------------------------------------------------
# Colour palette
# ---------------------------------------------------------------------------

_CHEMISTRY_PALETTE: dict[str, str] = {
    "GPI": "#4477AA",  # blue
    "PolarGPI": "#CC6677",  # red
    "6-species": "#228833",  # green
    "SIC-reduced": "#CCBB44",  # yellow
}

_COLLISION_PALETTE: dict[str, str] = {
    "FT": "#CC6677",  # red
    "SN": "#4477AA",  # blue
    "CC": "#228833",  # green
    "MB": "#CCBB44",  # yellow
}


def get_chemistry_palette() -> dict[str, str]:
    """Paul Tol muted colours for the four D-region chemistry solvers.

    Returns
    -------
    palette :
        Dict mapping solver name to hex colour string.
        Keys: ``"GPI"``, ``"PolarGPI"``, ``"6-species"``, ``"SIC-reduced"``.

    Examples
    --------
    ::

        pal = get_chemistry_palette()
        ax.plot(t, ne, color=pal["GPI"], label="GPI")
    """
    return dict(_CHEMISTRY_PALETTE)


def get_collision_palette() -> dict[str, str]:
    """Paul Tol muted colours for the four collision-frequency formulations.

    Returns
    -------
    palette :
        Dict mapping formulation name to hex colour string.
        Keys: ``"FT"``, ``"SN"``, ``"CC"``, ``"MB"``.
    """
    return dict(_COLLISION_PALETTE)


# ---------------------------------------------------------------------------
# Figure factory
# ---------------------------------------------------------------------------


def create_comparison_figure(
    n_rows: int = 2,
    n_cols: int = 2,
    figsize: tuple[float, float] | None = None,
    hspace: float = 0.38,
    wspace: float = 0.32,
    suptitle: str | None = None,
) -> tuple[Figure, np.ndarray]:
    """Create a GridSpec comparison figure with standard spacing.

    Parameters
    ----------
    n_rows :
        Number of subplot rows.
    n_cols :
        Number of subplot columns.
    figsize :
        Figure size ``(width, height)`` in inches.  Defaults to
        ``(7.5*n_cols, 5*n_rows)``.
    hspace :
        Vertical spacing between rows (GridSpec ``hspace``).
    wspace :
        Horizontal spacing between columns (GridSpec ``wspace``).
    suptitle :
        Optional figure suptitle (bold, ``FS_SUPER`` font size).

    Returns
    -------
    fig :
        Matplotlib Figure.
    axes :
        2-D NumPy array of Axes, shape ``(n_rows, n_cols)``.

    Examples
    --------
    ::

        fig, axes = create_comparison_figure(suptitle="My comparison")
        ax = axes[0, 0]
    """
    if not _MPL_AVAILABLE:
        raise ImportError("matplotlib is required for raidpy.plotter")

    if figsize is None:
        figsize = (7.5 * n_cols, 5 * n_rows)

    fig = plt.figure(figsize=figsize)
    if suptitle:
        fig.suptitle(suptitle, fontsize=FS_SUPER, fontweight="bold")

    gs = gridspec.GridSpec(n_rows, n_cols, hspace=hspace, wspace=wspace)
    axes = np.array(
        [[fig.add_subplot(gs[r, c]) for c in range(n_cols)] for r in range(n_rows)]
    )
    return fig, axes


# ---------------------------------------------------------------------------
# Heatmap helper
# ---------------------------------------------------------------------------


def plot_altitude_time_heatmap(
    ax: Axes,
    t_min: np.ndarray,
    alts_km: np.ndarray,
    data_2d: np.ndarray,
    *,
    cmap: str = "plasma",
    vmin: float | None = None,
    vmax: float | None = None,
    log_scale: bool = True,
    floor: float = 1.0,
    colorbar_label: str | None = None,
    shading: str = "auto",
) -> Colorbar:
    """Plot a 2-D altitude-time heatmap with a colourbar.

    Parameters
    ----------
    ax :
        Target Axes.
    t_min :
        Time axis in minutes, shape ``(ntime,)``.
    alts_km :
        Altitude grid in km, shape ``(nalt,)``.
    data_2d :
        Data to display, shape ``(ntime, nalt)``.  Transposed internally.
    cmap :
        Colormap name (default ``"plasma"``).
    vmin, vmax :
        Colour scale limits.  Applied to ``log10(data)`` when ``log_scale=True``.
    log_scale :
        If ``True`` (default), plot log10(max(data, floor)).
    floor :
        Minimum value before log; prevents ``log(0)`` (default 1.0 m⁻³).
    colorbar_label :
        Colourbar axis label (supports LaTeX).
    shading :
        pcolormesh shading mode (default ``"auto"``).

    Returns
    -------
    cbar :
        The created Colorbar object.

    Examples
    --------
    ::

        cbar = plot_altitude_time_heatmap(
            ax, t_min, alts_km, Ne,
            cmap="plasma", vmin=8, vmax=11.5,
            colorbar_label="log10(Ne [m-3])",
        )
    """
    T, H = np.meshgrid(t_min, alts_km)
    display = np.log10(np.maximum(data_2d.T, floor)) if log_scale else data_2d.T

    im = ax.pcolormesh(T, H, display, cmap=cmap, vmin=vmin, vmax=vmax, shading=shading)
    cbar = plt.colorbar(im, ax=ax)
    if colorbar_label:
        cbar.set_label(colorbar_label, fontsize=FS_LABEL - 1)

    ax.set_xlabel("Time [min]", fontsize=FS_LABEL)
    ax.set_ylabel("Altitude [km]", fontsize=FS_LABEL)
    return cbar


# ---------------------------------------------------------------------------
# Altitude profile helper
# ---------------------------------------------------------------------------


def plot_altitude_profile(
    ax: Axes,
    data_1d: np.ndarray,
    alts_km: np.ndarray,
    *,
    color: str | None = None,
    lw: float = 2.0,
    ls: str = "-",
    label: str | None = None,
    log_x: bool = True,
) -> None:
    """Plot a single altitude profile (semilogx or linear).

    Parameters
    ----------
    ax :
        Target Axes.
    data_1d :
        Profile values, shape ``(nalt,)``.
    alts_km :
        Altitude grid in km, shape ``(nalt,)``.
    color :
        Line colour (hex or named colour).
    lw :
        Line width (default 2.0).
    ls :
        Line style (default ``"-"``).
    label :
        Legend label.
    log_x :
        If ``True`` (default), use a log x-axis (``semilogx``); otherwise
        linear ``plot``.

    Examples
    --------
    ::

        plot_altitude_profile(ax, Ne[20], alts_km,
                              color="#4477AA", label="GPI at peak")
    """
    kwargs: dict = dict(lw=lw, ls=ls)
    if color is not None:
        kwargs["color"] = color
    if label is not None:
        kwargs["label"] = label

    if log_x:
        ax.semilogx(data_1d, alts_km, **kwargs)
    else:
        ax.plot(data_1d, alts_km, **kwargs)


# ---------------------------------------------------------------------------
# Reference altitude marker
# ---------------------------------------------------------------------------


def add_altitude_marker(
    ax: Axes,
    alt_km: float = 70.0,
    text: str | None = None,
    *,
    color: str = "gray",
    lw: float = 0.8,
    ls: str = "--",
    alpha: float = 0.6,
    text_x: float | None = None,
    fontsize: int = FS_ANNOT,
) -> None:
    """Add a horizontal reference line at a given altitude with optional label.

    Parameters
    ----------
    ax :
        Target Axes.
    alt_km :
        Altitude of the reference line in km (default 70 km).
    text :
        Annotation text placed just above the line.  If ``None``, defaults to
        ``"{alt_km:.0f} km"``.
    color :
        Line and text colour (default ``"gray"``).
    lw :
        Line width (default 0.8).
    ls :
        Line style (default ``"--"``).
    alpha :
        Line opacity (default 0.6).
    text_x :
        x-coordinate for the annotation.  If ``None``, uses the left-axis
        limit × 1.05 for log axes or the x minimum for linear axes.
    fontsize :
        Annotation font size (default ``FS_ANNOT``).

    Examples
    --------
    ::

        add_altitude_marker(ax, 70, "D-region peak")
    """
    ax.axhline(alt_km, color=color, lw=lw, ls=ls, alpha=alpha)

    label_text = text if text is not None else f"{alt_km:.0f} km"
    xlim = ax.get_xlim()
    if text_x is None:
        text_x = xlim[0] * 1.05 if xlim[0] > 0 else xlim[0]
    ax.text(text_x, alt_km + 1, label_text, fontsize=fontsize, color=color)


# ---------------------------------------------------------------------------
# Figure export
# ---------------------------------------------------------------------------


def save_figure(
    fig: Figure,
    filename: str,
    dpi: int = 300,
) -> None:
    """Save a figure with publication defaults and print the output path.

    Parameters
    ----------
    fig :
        Matplotlib Figure to save.
    filename :
        Output file name (e.g. ``"ne_profiles.png"``).
    dpi :
        Resolution in dots per inch (default 300).

    Examples
    --------
    ::

        save_figure(fig, "chemistry_comparison.png")
    """
    repo_root = Path(__file__).resolve().parents[1]
    path = Path(filename)
    if not path.is_absolute() and path.parent == Path("."):
        path = repo_root / ".figures" / path.name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    print(f"Saved: {path}")
