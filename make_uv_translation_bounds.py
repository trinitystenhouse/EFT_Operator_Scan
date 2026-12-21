r"""
Fig 6: UV-completion parameter-space bounds.

Translates the halo-derived $(\Lambda, m_\chi)$ bounds of Sec.~IV onto the
native parameter spaces of the two illustrative UV completions considered in
Sec.~V:

* **Dark-Higgs portal** — the fermionic Rayleigh operator is generated at
  low energy by integrating out a heavy dark scalar $h'$ that mixes with the
  SM Higgs. The Wilson coefficient is
      c_r/\Lambda^3 ~ (alpha/pi v) * y_{chi H} / m_h^2 * F_loop,
  with y_{chi H} = (m_chi/v') * sin(theta). This maps the halo $\Lambda$
  bound onto the (sin theta, m_{h'}) plane at a fiducial m_chi.

* **Kinetically-mixed dark photon** — anapole/charge-radius operators are
  generated at low energy by integrating out a heavy dark photon A' with
  kinetic mixing epsilon. The Wilson coefficient is
      c_{r,a}/\Lambda^2 ~ epsilon * g_chi / M_{A'}^2,
  which maps the halo $\Lambda$ bound onto the (epsilon, M_{A'}) plane at
  fiducial g_chi.

Every existing constraint region on both planes is overlaid: for the dark
Higgs, LHC signal-strength limits on |sin theta| and the LEP mass-mixing
ceiling; for the dark photon, BaBar / NA64 / LHCb visible-mode limits and the
SN1987A energy-loss bound. The halo curve is drawn as a solid black line on
top so the "novel channel, non-competitive bound" story of the paper is
visually obvious.

Usage
-----
    python make_uv_translation_bounds.py --style paper \
        --fig-width 7.05 --fig-height 3.4 --base-fontsize 10 --linewidth 1.4

Runs standalone; the master orchestrator (make_paper_results_figures.py)
adds a --only 6 dispatch that just forwards its geometry args.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_HERE))

from helpers.trinity_plotting import (  # noqa: E402
    current_style, save_figure, set_paper_style, style_sizing,
    theme_accent as _accent, theme_ink as _ink, theme_legend_kw,
)


OUTPUT_DIR = _HERE / "plots"
BOUNDARY_DIR = _HERE / "constraint_boundaries"

# Colour palette — mirrors make_paper_style_operator_overlays so the
# translation plot reads as part of the same set.
#
# COL_THIS and COL_GUIDE are the two entries chosen against a WHITE page
# (black ink, a mid-dark grey band), so they are resolved through the theme
# helpers at DRAW time rather than frozen here at import: as module constants
# they would stay black-on-black when a caller selects a dark style. The named
# accents below are bright in every theme and need no remapping.
_COL_THIS_PRINT  = "black"
_COL_GUIDE_PRINT = "#666666"   # neutral grey for reference bands / guides
COL_COLLIDER = "#FF7AC6"
COL_BEAMDUMP = "#FFD25E"
COL_ASTRO    = "#71D6FF"
COL_PERTURB  = "#B18CFF"


def _theme_palette():
    """Resolve the background-dependent palette entries for the active style."""
    return _ink(_COL_THIS_PRINT), _accent(_COL_GUIDE_PRINT)


def _resolve_sizing(base_fs, linewidth):
    """Fill in type size / line width from the active style when not given.

    The panel drawing routines derive every size from these two numbers, so
    defaulting them to the active style is what lets one call render at print
    scale for the paper and at projection scale for a talk. An explicit
    argument always wins, which is how the master figure script pins the
    published paper sizing.
    """
    sizing = style_sizing(current_style())
    return (sizing["fontsize"] if base_fs is None else base_fs,
            sizing["linewidth"] if linewidth is None else linewidth)

# Physical constants
V_EW    = 246.0          # SM Higgs vev [GeV]
ALPHA   = 1.0 / 137.036
M_H_GEV = 125.25         # SM-like Higgs mass [GeV]; sets where the
                         # dark-Higgs matching bracket (1/m_h^2 - 1/m_h'^2)
                         # vanishes and the required coupling diverges
G_STAR  = 1.0            # generic dark-sector gauge coupling for the translation


# =============================================================================
# Halo-derived scattering bound → Λ_R (fermionic Rayleigh, even) and Λ_a (anapole)
# =============================================================================

# Tag inserted before "_90cl" when locating boundary files. Mirrors
# make_paper_results_figures.EFT_BOUNDARY_SUFFIX and is overwritten by that
# driver alongside the sensitivity-map / overlay / multi-dataset modules.
#
# This module previously hard-coded the bare name and so silently kept reading
# the published grids while the other figures were rebuilt from a corrected
# generation -- Fig. 5 came out byte-identical and that looked like "Fig. 5
# does not use the boundary grids" rather than "the suffix was ignored".
BOUNDARY_SUFFIX = "_profnorm"
# Optional separate location, tag and arm for the halo contour that Fig. 5 (left)
# and (right) read (defaults: the same directory and tag, raw_attenuation).
HALO_BOUNDARY_DIR = None
HALO_BOUNDARY_SUFFIX = None
HALO_MODEL_KIND = "raw_attenuation"


def _load_halo_lambda(operator_key: str, dm_type: str,
                       profile: str = "pixelwise_global_rho2",
                       majorana: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Return the (m_chi, Lambda) 90 %CL boundary produced by the pixelwise
    halo pipeline for the named operator."""
    tag_maj = "_majorana" if majorana else ""
    suffix = BOUNDARY_SUFFIX if HALO_BOUNDARY_SUFFIX is None else HALO_BOUNDARY_SUFFIX
    folder = BOUNDARY_DIR if HALO_BOUNDARY_DIR is None else Path(HALO_BOUNDARY_DIR)
    fname = (f"mcmc_{profile}_halo_{HALO_MODEL_KIND}_"
             f"{dm_type}_{operator_key}{tag_maj}{suffix}_90cl.npz")
    path = folder / fname
    if not path.exists():
        raise FileNotFoundError(f"boundary file not found: {path}")
    d = np.load(path, allow_pickle=True)
    m = np.asarray(d["mchi_GeV"], dtype=float)
    L = np.asarray(d["lambda_plot_GeV"], dtype=float)
    order = np.argsort(m)
    m, L = m[order], L[order]
    finite = np.isfinite(m) & np.isfinite(L) & (m > 0) & (L > 0)
    return m[finite], L[finite]


# Halo contour that Lambda_R is read from in dark_higgs_bound(). Keys are
# (operator_key, dm_type, majorana) for _load_halo_lambda().
#
# The portal is matched (Eq. dh_to_rayleigh, Sec. VI A) onto the dimension-7
# fermionic Rayleigh operator c_s/Lambda^3 chibar chi F F: CP-even h and h'
# exchange between chibar chi and the h -> gamma gamma loop gives the
# parity-even structure, and the paper uses one squared amplitude for Dirac and
# Majorana at equal Wilson coefficient, so Fig. 5 (left) inverts the rho^2
# rayleigh_even (majorana) contour. "scalar_rayleigh" selects the dimension-6
# scalar Rayleigh contour (phi^2 F F / Lambda^2) instead, as an alternative
# reading kept available for comparison.
DARK_HIGGS_LAMBDA_SOURCES = {
    "rayleigh_even":   ("rayleigh_even", "fermionic", True),    # default, used in Fig. 5
    "scalar_rayleigh": ("scalar_rayleigh", "scalar", False),    # dimension-6 scalar contour
}


def dark_higgs_lambda_R(m_chi_GeV: float, operator: str = "rayleigh_even") -> float:
    """Halo 90% CL Lambda_R [GeV] at m_chi, from the selected rho^2 contour.

    The fermionic Rayleigh contour is NOT flat in mass (Lambda_R rises by
    ~0.33 dex between 10 MeV and 1 GeV), so it is interpolated linearly in
    (log m, log Lambda) rather than read off the nearest grid point.
    """
    key, dm, maj = DARK_HIGGS_LAMBDA_SOURCES[operator]
    m_grid, lam_grid = _load_halo_lambda(key, dm, majorana=maj)
    if not (m_grid[0] <= m_chi_GeV <= m_grid[-1]):
        raise ValueError(f"m_chi = {m_chi_GeV} GeV outside the {key} contour "
                         f"[{m_grid[0]:.3g}, {m_grid[-1]:.3g}] GeV")
    return float(np.exp(np.interp(np.log(m_chi_GeV), np.log(m_grid), np.log(lam_grid))))


def dark_higgs_bound(m_hprime_GeV: np.ndarray,
                       m_chi_GeV: float = 500.0,
                       vp_GeV: float = 246.0,
                       operator: str = "rayleigh_even") -> np.ndarray:
    """Halo-required |sin theta| as a function of m_h', at fixed m_chi.

    Lambda_R is the rho^2 halo 90% CL scale of the fermionic parity-even
    Rayleigh operator (rayleigh_even, majorana grid) at m_chi, interpolated in
    log-log; operator="scalar_rayleigh" reads the dimension-6 scalar contour.
    With vp = v the returned B times (m_chi / v) is independent of m_chi except
    through Lambda_R(m_chi), which is not flat, so each scatterer mass gives its
    own curve.

    The caller multiplies by (m_chi / v_EW) to obtain the required portal
    coupling y_chi H = y_chi sin(theta), which is what Fig. 5 (left) plots.
    This is a REQUIRED coupling, not an excluded one: values above the
    LHC (x) perturbativity ceiling y_chi H <= 1.2 mean the portal cannot
    generate a halo-detectable Rayleigh coefficient at all.

    MATCHING (corrected 2026-08-07)
    -------------------------------
    Photons couple to the doublet component H, the scatterer to the singlet H'.
    With H = h cos(theta) - h' sin(theta) and H' = h sin(theta) + h' cos(theta),
    the two t-channel exchanges give, in the contact limit,

        c_r / Lambda^3 = (alpha / pi v) * y_chi * sin(theta) cos(theta)
                         * F_loop * (1/m_h^2 - 1/m_h'^2)

    Three features of this the previous implementation did not have:

      * the bracket is a DIFFERENCE, not `1/m_h'^2` alone. It vanishes as
        m_h' -> m_h, as it must: two mass-degenerate scalars can be rotated
        into one another, so the mixing angle is unphysical there and the
        portal generates no Rayleigh coupling at any coupling strength. The
        required coupling therefore DIVERGES at m_h' = m_h = 125.25 GeV.
      * it carries sin(theta)cos(theta), not sin(theta).
      * above degeneracy the bracket tends to 1/m_h^2, so the required
        coupling PLATEAUS rather than growing as m_h'^2 without limit. The
        old form overstated it by ~570x at m_h' = 3 TeV.

    The cos(theta) enters only through the exact inversion
    sin(2 theta)/2 = B, theta = arcsin(2B)/2, which has a solution only for
    2B <= 1. Over the LHC-allowed range sin(theta) <= 0.33 one has
    cos(theta) >= 0.944, so where a solution exists the correction is at most
    5.6%; where none exists the required sin(theta) exceeds unity and the
    portal is excluded outright, which is the regime this figure is in.
    arcsin's principal branch also enforces theta <= pi/4 automatically, which
    is the physically correct root: sin(theta)cos(theta) peaks at pi/4 = 0.785,
    while the LHC bound restricts theta <= 0.336 rad, so the upper root is
    already excluded by the constraint overlaid on this panel.
    """
    lam_R = dark_higgs_lambda_R(m_chi_GeV, operator)
    F_loop = 1.0  # O(1) loop factor; absorbed into the definition of the ceiling.
    m_hp = np.asarray(m_hprime_GeV, dtype=float)

    # |1/m_h^2 - 1/m_h'^2|; only the magnitude is observable since tau ~ (c_r/Lambda^3)^2.
    with np.errstate(divide="ignore", invalid="ignore"):
        bracket = np.abs(1.0 / M_H_GEV**2 - 1.0 / m_hp**2)
        # B = required sin(theta)cos(theta) = required sin(2 theta)/2
        B = (np.pi * V_EW * vp_GeV) / (ALPHA * F_loop * m_chi_GeV) / (lam_R**3 * bracket)

    # B is the REQUIRED sin(theta)cos(theta). We return it directly rather than
    # inverting to sin(theta), because over this whole panel B >~ 3e2 (1 GeV benchmark at m_h' = 1 MeV), so
    # 2B >= 1 everywhere and no mixing angle solves the matching at all. The
    # exact inversion would therefore return NaN/inf at every point and blank
    # the figure, discarding the very quantity it exists to show: how far the
    # required coupling sits above the achievable ceiling. Where a solution does
    # exist (B < 1/2) the difference between B and sin(theta) is at most 5.6%,
    # since cos(theta) >= 0.944 over the LHC-allowed range.
    #
    # The only genuine singularity is at m_h' = m_h, where bracket = 0 and the
    # required coupling is infinite: the portal generates no Rayleigh coupling
    # at degeneracy. np.errstate lets that pass through as +inf, so the curve
    # runs off the top of the panel there rather than being masked, which would
    # read as missing data rather than as a physical null.
    return B


def dark_photon_bound(M_Aprime_GeV: np.ndarray,
                        m_chi_GeV: float = 500.0,
                        g_chi: float = 1.0) -> np.ndarray:
    """Return the halo 90 %CL upper bound on |epsilon| as a function of M_A'.

    The Dirac anapole / charge radius Wilson coefficient generated by a
    kinetically-mixed dark photon (Eq. darkphoton_to_dim6 of the paper) is
        c_{r,a} / Lambda^2 ~ epsilon * g_chi / M_A'^2.
    Inverting for epsilon:
        |epsilon|_max = (M_A'^2 / g_chi) / Lambda_a^2.
    """
    raise RuntimeError(
        "RETIRED 2026-07-17: the anapole/charge-radius operators couple through "
        "d^nu F_nu_mu, whose on-shell photon vertex vanishes identically -- the "
        "tree-level gamma chi -> gamma chi cross section is exactly zero, so halo "
        "attenuation places NO bound on (epsilon, M_A'). "
        "See VERIFICATION_eft_realphoton_fix.md and the revised Sec. V.C."
    )


# =============================================================================
# External-limits envelopes (analytic approximations, from published fits)
# =============================================================================

def lhc_higgs_signal_strength() -> float:
    """LHC combined signal-strength constraint on the Higgs-portal mixing angle,
    |sin theta| <= 0.33 at 95 %CL — ATLAS + CMS Run-2 (Refs. ATLASHiggs2022,
    CMSHiggs2022)."""
    return 0.33


# =============================================================================
# Mass-dependent bounds on the mixing of a light CP-even scalar with the Higgs
# =============================================================================
#
# sin(theta) below is the mixing of the dark-Higgs matching: the light state h'
# couples to SM fermions and gauge bosons as sin(theta) times the SM Higgs. Every
# source is mapped onto that convention in its file header (Winkler's s_theta of
# his Eq. 2; the BC4 theta of Beacham et al. Eqs. 2.5 and 9.1 for NA62; LEP's
# xi^2 = sin^2 theta). Which searches apply depends on how h' decays:
#
#   "visible"    h' decays to SM particles only (true when h' -> chi chi is closed,
#                m_h' < 2 m_chi): rare meson decays with visible or displaced
#                final states, beam dumps, LEP with SM-like decays.
#   "invisible"  h' -> chi chi dominates (m_h' > 2 m_chi and y_chi >> sin(theta) m_f/v):
#                missing-energy searches only, K+ -> pi+ + inv, B+ -> K+ + inv and
#                the decay-mode-independent LEP search.
#
# Both are combined with the LHC signal-strength bound 0.33 as a union of
# excluded sin(theta) intervals; light_scalar_sin_theta_max() returns the largest
# sin(theta) not inside any of them.

LIGHT_SCALAR_DIR = _HERE / "constraints_data" / "light_scalar"

# B+ -> K+ + invisible: BaBar (arXiv:1303.7465) Eq. (4), hadronic tag, 90% CL,
# signal region 0 < s_B = q^2/m_B^2 < 0.3, so it is applied for m_h' < sqrt(0.3) m_B.
BR_BKNUNU_MAX = 1.6e-5
SB_MAX_BKNUNU = 0.3
# Decay-mode-independent OPAL search (arXiv:hep-ex/0206022, page 14 and conclusions):
# k = sigma/sigma_SM < 0.1 for 1 keV < m < 19 GeV, any decay of the scalar.
OPAL_DMI_K_MAX, OPAL_DMI_M_MAX = 0.1, 19.0
# ATLAS Run 1+2 combination, B(H -> inv) < 0.107 at 95% CL (arXiv:2301.10731,
# Table 1, page 9). Gamma_h^SM = 4.07 MeV (PDG 2020 Higgs review, Table 11.3).
BR_H_INV_MAX = 0.107
GAMMA_H_SM_GEV = 4.07e-3

# Rare-decay inputs for the B -> K h' and K -> pi h' rates (Winkler, arXiv:1809.01876,
# Eqs. A2-A6, A8, A9). M_TOP_LOOP is the running top mass in the W-t loop; with it
# the K+ -> pi+ h' rate reproduces the NA62 conversion between their HEPData Tables 1
# and 3 (BR/sin^2 theta = 1.380e-3 at m -> 0) to 3%.
G_FERMI = 1.1663787e-5
M_TOP_LOOP = 163.0
V_TS, V_TB, V_TD = 0.0404, 0.999, 0.0086
M_B_QUARK, M_S_QUARK, M_D_QUARK = 4.18, 0.093, 0.00467
M_BPLUS, M_KPLUS, M_PIPLUS = 5.27934, 0.493677, 0.13957
GAMMA_BPLUS = 6.582119e-25 / 1.638e-12   # hbar / tau(B+) [GeV]
GAMMA_KPLUS = 5.317e-17                  # [GeV]


def _lam(mx, my, mz):
    """Winkler Eq. (A4): dimensionless two-body phase-space function."""
    return (mx**2 - (my - mz) ** 2) * (mx**2 - (my + mz) ** 2) / mx**4


def br_bplus_to_kplus_scalar(m_GeV, sin_theta=1.0):
    """B(B+ -> K+ h') for a scalar with mixing sin(theta) (Winkler Eqs. A2-A6)."""
    m = np.asarray(m_GeV, dtype=float)
    g = (sin_theta * M_B_QUARK * 3.0 * np.sqrt(2.0) * G_FERMI * M_TOP_LOOP**2 * V_TS * V_TB
         / (V_EW * 16.0 * np.pi**2))
    f0 = 0.33 / (1.0 - m**2 / 37.5)
    me2 = 0.25 * (M_BPLUS**2 - M_KPLUS**2) ** 2 / (M_B_QUARK - M_S_QUARK) ** 2 * f0**2
    with np.errstate(invalid="ignore"):
        lam = np.clip(_lam(M_BPLUS, M_KPLUS, m), 0.0, None)
    return g**2 * me2 * np.sqrt(lam) / (16.0 * np.pi * M_BPLUS) / GAMMA_BPLUS


def br_kplus_to_piplus_scalar(m_GeV, sin_theta=1.0):
    """B(K+ -> pi+ h') for a scalar with mixing sin(theta) (Winkler Eqs. A8, A9)."""
    m = np.asarray(m_GeV, dtype=float)
    g = (sin_theta * M_S_QUARK * 3.0 * np.sqrt(2.0) * G_FERMI * M_TOP_LOOP**2 * V_TD * V_TS
         / (V_EW * 16.0 * np.pi**2))
    me = 0.5 * (M_KPLUS**2 - M_PIPLUS**2) / (M_S_QUARK - M_D_QUARK)
    with np.errstate(invalid="ignore"):
        lam = np.clip(_lam(M_KPLUS, M_PIPLUS, m), 0.0, None)
    return g**2 * me**2 * np.sqrt(lam) / (16.0 * np.pi * M_KPLUS) / GAMMA_KPLUS


def _read_columns(name, ncols, dtype=float):
    rows = [l.split() for l in (LIGHT_SCALAR_DIR / name).read_text().splitlines()
            if l.strip() and not l.startswith("#")]
    return [np.array([r[i] for r in rows], dtype=dtype) for i in range(ncols)]


def _light_scalar_tables():
    """Load the five tables once."""
    if not hasattr(_light_scalar_tables, "cache"):
        t = {}
        t["winkler_ceiling"] = _read_columns("winkler2019_visible_ceiling.txt", 2)
        t["winkler_bbn"] = _read_columns("winkler2019_bbn_floor.txt", 2)
        t["lep"] = _read_columns("lep2003_fig10a_xi2.txt", 2)
        t["na62"] = _read_columns("na62_2021_kpix_sin2theta.txt", 3)
        t["na62_2025"] = _read_columns("na62_2025_kpix_sin2theta.txt", 3)
        t["na62_2025_kpimumu"] = _read_columns("na62_2025_kpimumu_sin2theta.txt", 2)
        t["belle2"] = _read_columns("belle2_2023_bks_sintheta.txt", 3)
        _light_scalar_tables.cache = t
    return _light_scalar_tables.cache


def _interp_tab(m, mt, yt, max_step=None):
    """Log-log interpolation of a tabulated edge; NaN outside the table, across a
    gap wider than max_step [GeV], or next to a NaN entry."""
    m = np.atleast_1d(np.asarray(m, dtype=float))
    out = np.full(m.shape, np.nan)
    j = np.searchsorted(mt, m)
    for k, (mm, jj) in enumerate(zip(m, j)):
        if jj < len(mt) and mt[jj] == mm:
            out[k] = yt[jj]
            continue
        if jj == 0 or jj == len(mt):
            continue
        a, b = jj - 1, jj
        if max_step is not None and mt[b] - mt[a] > max_step:
            continue
        if not (np.isfinite(yt[a]) and np.isfinite(yt[b]) and yt[a] > 0 and yt[b] > 0):
            continue
        if mt[a] <= 0:
            out[k] = yt[a] + (yt[b] - yt[a]) * (mm - mt[a]) / (mt[b] - mt[a])
            continue
        w = (np.log(mm) - np.log(mt[a])) / (np.log(mt[b]) - np.log(mt[a]))
        out[k] = np.exp((1 - w) * np.log(yt[a]) + w * np.log(yt[b]))
    return out


LIGHT_SCALAR_SOURCES = {
    "visible": ("winkler2019", "na62_2021", "belle2_2023", "lep2003"),
    "invisible": ("na62_2021_inv", "bknunu_babar2013", "opal_dmi"),
}


# Same sets with the NA62 2025 tables (arXiv:2507.17286 v2) in place of the 2021 curve and the
# K -> pi mu mu piece added. LIGHT_SCALAR_SOURCES, the default, is unchanged.
LIGHT_SCALAR_SOURCES_NA62_2025 = {
    "visible": ("winkler2019", "na62_2025", "na62_2025_kpimumu", "belle2_2023", "lep2003"),
    "invisible": ("na62_2025_inv", "bknunu_babar2013", "opal_dmi"),
}


# Envelope of the NA62 2021 and 2025 inputs: both sets of intervals are present, so the excluded
# region at a mass is the union of the two and the lower excluded edge is the lower of the two
# where both exclude. Each input keeps its own pi0 window.
LIGHT_SCALAR_SOURCES_NA62_ENVELOPE = {
    "visible": ("winkler2019", "na62_2021", "na62_2025", "na62_2025_kpimumu", "belle2_2023", "lep2003"),
    "invisible": ("na62_2021_inv", "na62_2025_inv", "bknunu_babar2013", "opal_dmi"),
}


@contextlib.contextmanager
def na62_envelope_sources():
    """Within the block, light_scalar_* use LIGHT_SCALAR_SOURCES_NA62_ENVELOPE. The default is restored on exit."""
    global LIGHT_SCALAR_SOURCES
    saved = LIGHT_SCALAR_SOURCES
    LIGHT_SCALAR_SOURCES = LIGHT_SCALAR_SOURCES_NA62_ENVELOPE
    try:
        yield
    finally:
        LIGHT_SCALAR_SOURCES = saved


@contextlib.contextmanager
def na62_2025_sources():
    """Within the block, light_scalar_* use LIGHT_SCALAR_SOURCES_NA62_2025. The default is restored on exit."""
    global LIGHT_SCALAR_SOURCES
    saved = LIGHT_SCALAR_SOURCES
    LIGHT_SCALAR_SOURCES = LIGHT_SCALAR_SOURCES_NA62_2025
    try:
        yield
    finally:
        LIGHT_SCALAR_SOURCES = saved


def light_scalar_excluded_intervals(m_GeV, decay="visible", sources=None):
    """Excluded sin(theta) intervals at one mass, as {source: (lower, upper)}.

    The LHC signal-strength bound (sin theta > 0.33) is always added by the caller.
    sources defaults to LIGHT_SCALAR_SOURCES[decay]."""
    t = _light_scalar_tables()
    m = float(m_GeV)
    out = {}
    for s in (LIGHT_SCALAR_SOURCES[decay] if sources is None else sources):
        if s == "winkler2019":
            c = _interp_tab(m, *t["winkler_ceiling"])[0]
            if np.isfinite(c) and c < 1.0:
                out[s] = (c, 1.0)
        elif s in ("na62_2021", "na62_2021_inv"):
            mt, lo, hi = t["na62"]
            l = _interp_tab(m, mt, lo, max_step=0.011)[0]
            h = 1.0 if s.endswith("_inv") else _interp_tab(m, mt, hi, max_step=0.011)[0]
            if np.isfinite(l) and np.isfinite(h):
                out[s] = (np.sqrt(l), np.sqrt(h))
        elif s in ("na62_2025", "na62_2025_inv"):
            mt, lo, hi = t["na62_2025"]
            l = _interp_tab(m, mt, lo, max_step=0.011)[0]
            h = 1.0 if s.endswith("_inv") else _interp_tab(m, mt, hi, max_step=0.011)[0]
            if np.isfinite(l) and np.isfinite(h):
                out[s] = (np.sqrt(l), np.sqrt(h))
        elif s == "na62_2025_kpimumu":
            mt, edge = t["na62_2025_kpimumu"]
            e = _interp_tab(m, mt, edge, max_step=0.011)[0]
            if np.isfinite(e):
                out[s] = (np.sqrt(e), 1.0)
        elif s == "belle2_2023":
            mt, lo, hi = t["belle2"]
            l = _interp_tab(m, mt, lo, max_step=0.01)[0]
            h = _interp_tab(m, mt, hi, max_step=0.01)[0]
            if np.isfinite(l) and np.isfinite(h):
                out[s] = (l, h)
        elif s == "lep2003":
            x = _interp_tab(m, *t["lep"])[0]
            if np.isfinite(x):
                out[s] = (np.sqrt(x), 1.0)
        elif s == "bknunu_babar2013":
            if m < np.sqrt(SB_MAX_BKNUNU) * M_BPLUS and m < M_BPLUS - M_KPLUS:
                out[s] = (float(np.sqrt(BR_BKNUNU_MAX / br_bplus_to_kplus_scalar(m))), 1.0)
        elif s == "opal_dmi":
            if m < OPAL_DMI_M_MAX:
                out[s] = (np.sqrt(OPAL_DMI_K_MAX), 1.0)
        else:
            raise ValueError(f"unknown light-scalar source {s!r}")
    return out


def light_scalar_sin_theta_max(m_GeV, decay="visible", sources=None, return_source=False):
    """Largest sin(theta) allowed at each mass by the union of excluded intervals.

    Starts at the LHC value 0.33 and moves down through every interval that
    contains the current value, until none does. Where no added bound reaches
    0.33 the result is exactly lhc_higgs_signal_strength()."""
    m = np.atleast_1d(np.asarray(m_GeV, dtype=float))
    s_lhc = lhc_higgs_signal_strength()
    out = np.full(m.shape, s_lhc)
    which = np.full(m.shape, "lhc", dtype=object)
    for k, mm in enumerate(m):
        iv = light_scalar_excluded_intervals(mm, decay, sources)
        s, src = s_lhc, "lhc"
        moved = True
        while moved:
            moved = False
            for name, (lo, hi) in iv.items():
                if lo < s <= hi * (1.0 + 1e-12):
                    s, src, moved = lo, name, True
        out[k], which[k] = s, src
    return (out, which) if return_source else out


def light_scalar_bbn_floor(m_GeV):
    """Smallest sin(theta) allowed by BBN for a scalar decaying to SM particles
    (Winkler Fig. 8); NaN where the figure shows no BBN bound."""
    return _interp_tab(m_GeV, *_light_scalar_tables()["winkler_bbn"])


def higgs_invisible_ychiH_max(m_chi_GeV=0.0, majorana=True, sin_theta=None):
    """Upper bound on y_chiH = y_chi sin(theta) from B(h -> invisible).

    The SM-like Higgs h carries the singlet admixture sin(theta), so it couples to
    the scatterer with y_chi sin(theta) and decays to chi chi when m_chi < m_h/2:
        Gamma(h -> chi chi) = y_chiH^2 m_h beta^3 / (8 pi)   (Dirac, L = -y chibar chi h)
    and half that for a Majorana chi with the same Feynman rule (L = -y/2 chibar chi h),
    which loosens the bound by sqrt(2). With SM production scaled by cos^2(theta)
    and B = Gamma_inv / (cos^2 Gamma_SM + Gamma_inv) < BR_H_INV_MAX:
        Gamma_inv < BR cos^2 Gamma_SM / (cos^2 - BR).
    sin_theta=None takes sin(theta) = 0.33, the weakest case over the allowed range."""
    s = lhc_higgs_signal_strength() if sin_theta is None else sin_theta
    c2 = 1.0 - s**2
    g_inv = BR_H_INV_MAX * c2 * GAMMA_H_SM_GEV / (c2 - BR_H_INV_MAX)
    beta3 = (1.0 - 4.0 * m_chi_GeV**2 / M_H_GEV**2) ** 1.5
    norm = 16.0 * np.pi if majorana else 8.0 * np.pi
    return float(np.sqrt(norm * g_inv / (M_H_GEV * beta3)))


def light_scalar_ychiH_ceiling(m_hprime_GeV, m_chi_GeV, scheme="visible", higgs_invisible=False):
    """Largest achievable y_chiH = y_chi sin(theta) at each m_h', with y_chi <= sqrt(4 pi).

    scheme "visible"     every m_h' uses the visible-decay bounds;
           "invisible"   every m_h' uses the invisible-decay bounds;
           "consistent"  visible below 2 m_chi (h' -> chi chi closed), invisible above.
    higgs_invisible=True also applies higgs_invisible_ychiH_max(m_chi)."""
    m = np.atleast_1d(np.asarray(m_hprime_GeV, dtype=float))
    if scheme == "consistent":
        s = np.where(m < 2.0 * m_chi_GeV, light_scalar_sin_theta_max(m, "visible"),
                     light_scalar_sin_theta_max(m, "invisible"))
    elif scheme in ("visible", "invisible"):
        s = light_scalar_sin_theta_max(m, scheme)
    else:
        raise ValueError(f"scheme must be 'visible', 'invisible' or 'consistent', got {scheme!r}")
    y = np.sqrt(4.0 * np.pi) * s
    if higgs_invisible:
        y = np.minimum(y, higgs_invisible_ychiH_max(m_chi_GeV))
    return y


# Spin-independent scattering of the scatterer itself on nucleons through h and h'
# (used only for the comparison of the two coupling assumptions; not drawn by default).
# f_N = 0.308 is the Higgs-nucleon form factor ATLAS uses (arXiv:2301.10731, footnote 2).
F_N_HIGGS = 0.308
M_NUCLEON = 0.939
DS50_MIGDAL_FILE = LIGHT_SCALAR_DIR / "ds50_2023_migdal_si.txt"


def ds50_migdal_sigma_si(m_chi_GeV, model="weaker"):
    """DarkSide-50 Migdal-effect 90% CL limit on sigma_SI [cm^2] (arXiv:2207.11967, Fig. 3).

    model "NQ" or "QF" selects one of their two quenching-fluctuation models; "weaker"
    takes the larger cross section of the two at each mass. NaN outside 39 MeV - 10 GeV."""
    rows = [l.split() for l in DS50_MIGDAL_FILE.read_text().splitlines()
            if l.strip() and not l.startswith("#")]
    m = np.atleast_1d(np.asarray(m_chi_GeV, dtype=float))
    out = {}
    for k in ("NQ", "QF"):
        mk = np.array([float(r[1]) for r in rows if r[0] == k])
        sk = np.array([float(r[2]) for r in rows if r[0] == k])
        out[k] = _interp_tab(m, mk, sk)
    if model == "weaker":
        return np.fmax(out["NQ"], out["QF"])
    return out[model]


def dd_scatterer_ychiH_max(m_hprime_GeV, m_chi_GeV, sigma_si_cm2, f_s=1.0, f_N=F_N_HIGGS,
                           target_mass_GeV=37.2, v_max=2.6e-3):
    """Largest y_chiH = y_chi sin(theta) allowed by a spin-independent limit on the scatterer.

    h and h' exchange between chi (coupled to the singlet) and nucleons (coupled to the
    doublet) give, for |q| << m_h',
        G_N = y_chi sin(theta) cos(theta) (f_N m_N / v) (1/m_h'^2 - 1/m_h^2),
        sigma_SI = mu_chiN^2 G_N^2 / pi,
    the same bracket as the Rayleigh matching. f_s is the scatterer's share of the local
    dark matter density. cos(theta) is set to its smallest value over sin(theta) <= 0.33
    (the weaker bound). The published limits assume a contact interaction, so the result
    is NaN where m_h' < 3 q_max, q_max = 2 mu_chiA v_max (argon target by default)."""
    m_hp = np.atleast_1d(np.asarray(m_hprime_GeV, dtype=float))
    mu = m_chi_GeV * M_NUCLEON / (m_chi_GeV + M_NUCLEON)
    sigma = np.asarray(sigma_si_cm2, dtype=float) / 0.389379e-27        # cm^2 -> GeV^-2
    G_max = np.sqrt(np.pi * sigma / f_s) / mu
    c_min = np.sqrt(1.0 - lhc_higgs_signal_strength() ** 2)
    with np.errstate(divide="ignore"):
        bracket = np.abs(1.0 / m_hp**2 - 1.0 / M_H_GEV**2)
        y = G_max * V_EW / (c_min * f_N * M_NUCLEON * bracket)
    mu_A = m_chi_GeV * target_mass_GeV / (m_chi_GeV + target_mass_GeV)
    return np.where(m_hp >= 3.0 * 2.0 * mu_A * v_max, y, np.nan)


def dark_photon_babar_bound(M_Aprime_GeV: np.ndarray) -> np.ndarray:
    """Coarse BaBar visible-mode envelope: epsilon <= 1e-3 for
    M_A' in [0.02, 10] GeV, rising as (M_A'/10 GeV)^0.5 above 10 GeV."""
    M = np.asarray(M_Aprime_GeV, dtype=float)
    env = 1e-3 * np.ones_like(M)
    env = np.where(M > 10.0, 1e-3 * np.sqrt(M / 10.0), env)
    env = np.where((M < 0.02) | (M > 1e3), np.nan, env)
    return env


def dark_photon_na64_bound(M_Aprime_GeV: np.ndarray) -> np.ndarray:
    """Coarse NA64 invisible-mode envelope: epsilon <= 5e-4 for
    M_A' in [1 MeV, 1 GeV]."""
    M = np.asarray(M_Aprime_GeV, dtype=float)
    env = 5e-4 * np.ones_like(M)
    env = np.where((M < 1e-3) | (M > 1.0), np.nan, env)
    return env


def dark_photon_sn1987a_bound(M_Aprime_GeV: np.ndarray) -> np.ndarray:
    """Coarse SN1987A energy-loss envelope: epsilon <= 1e-6 for
    M_A' in [1e-3, 1e-1] GeV."""
    M = np.asarray(M_Aprime_GeV, dtype=float)
    env = 1e-6 * np.ones_like(M)
    env = np.where((M < 1e-3) | (M > 1e-1), np.nan, env)
    return env


# =============================================================================
# Panels
# =============================================================================

def draw_dark_higgs_panel(ax, m_chi_GeV=500.0, base_fs=None, linewidth=None):
    base_fs, linewidth = _resolve_sizing(base_fs, linewidth)
    COL_THIS, COL_GUIDE = _theme_palette()
    m_hp = np.logspace(-1, 3.5, 200)  # 0.1 GeV – 3 TeV
    sin_max = dark_higgs_bound(m_hp, m_chi_GeV=m_chi_GeV)
    ax.loglog(m_hp, sin_max, color=COL_THIS, lw=linewidth * 1.4,
              label=f"Halo scattering (this work), $m_\\chi = {m_chi_GeV:.0f}$ GeV")

    # LHC signal-strength ceiling
    sin_lhc = lhc_higgs_signal_strength()
    ax.axhline(sin_lhc, color=COL_COLLIDER, lw=linewidth, ls="-",
               label=f"LHC $\\sin\\theta \\leq {sin_lhc}$ (ATLAS/CMS)")
    ax.fill_between(m_hp, sin_lhc, 10, color=COL_COLLIDER, alpha=0.15)

    # Perturbativity ceiling: y_chi = sin(theta) * m_chi / v' <= sqrt(4 pi).
    y_pert = np.sqrt(4 * np.pi)
    sin_pert = y_pert * V_EW / m_chi_GeV
    ax.axhline(min(sin_pert, 1.0), color=COL_PERTURB, lw=linewidth, ls=":",
               label=r"Perturbativity ($y_\chi = \sqrt{4\pi}$)")

    ax.set_xlim(1e-3, 3e3)
    ax.set_ylim(1e-6, 1e12)
    ax.set_xlabel(r"$m_{h\prime}$ [GeV]", fontsize=base_fs)
    ax.set_ylabel(r"$|\sin\theta|$", fontsize=base_fs)
    ax.set_title(r"Dark-Higgs portal", fontsize=base_fs + 1)
    ax.tick_params(labelsize=base_fs - 2)
    ax.grid(True, which="both", alpha=0.2)
    ax.legend(fontsize=base_fs - 1, loc="lower right",
              **theme_legend_kw(),
              borderpad=0.4, handlelength=2.4, handletextpad=0.5,
              labelspacing=0.4)


def ew_doublet_dipole_bound():
    """Halo 90%CL upper bound on the DM magnetic dipole moment mu(m_chi).

    ADDED 2026-07-17 (replaces the retired dark-photon translation).
    The corrected dipole Compton cross section depends only on mu = 2 c_M/Lambda
    (VERIFICATION_eft_realphoton_fix.md), so the halo boundary Lambda(m_chi) at
    c_M = 1 converts directly to an excluded dipole moment mu >= 2/Lambda.
    Returns (m_grid [GeV], mu_bound [GeV^-1]).
    """
    m_grid, lam_grid = _load_halo_lambda("dipole_magnetic", "fermionic")
    return m_grid, 2.0 / lam_grid


def ew_doublet_dipole_prediction(m_chi_GeV):
    """Parametric one-loop magnetic dipole of a Dirac electroweak doublet
    (higgsino-like), mu ~ e g^2 / (64 pi^2 m_chi) for m_chi >> m_W, with the
    O(1) loop function set to unity.  [GeV^-1]"""
    e_em = np.sqrt(4.0 * np.pi * ALPHA)
    g_su2 = 0.65
    return e_em * g_su2**2 / (64.0 * np.pi**2 * np.asarray(m_chi_GeV, dtype=float))


# mu_B = e / (2 m_e), the electron Bohr magneton in natural units [GeV^-1].
MU_B_INV_GEV = np.sqrt(4.0 * np.pi * ALPHA) / (2.0 * 0.51099895e-3)   # 296.3

# Lambiase et al. (arXiv:2102.04840) quote mu < 2.96e-7 mu_B for a DM magnetic
# dipole from CMB energy injection.  Their observable is the annihilation-like
# injection parameter p_ann = f alpha mu^2 / m_chi, so at fixed p_ann the bound
# on mu scales as sqrt(m_chi).  Normalising the published point onto that
# scaling gives the coefficient below, which is f = 1 by construction. It now
# enters only the "legacy" convention of cmb_dipole_bound().
CMB_MU_REF_MU_B = 2.96e-7                       # published bound, in mu_B
CMB_MU_SQRT_COEFF = 6.13e-5                     # [GeV^-1] at m_chi = 1 GeV
CMB_M_PRIOR_MAX = 100.0                         # upper edge of their mass prior

# Direct detection: the DIGITISED PandaX-4T observed 90% CL limit on the magnetic
# dipole, Nature 618, 47 (2023) Fig. 3c (constraints_data/magdipole/
# pandax4t2023_magdipole.txt; header carries source, method and calibration).
# REPLACED 2026-09-14 an analytic estimate, mu < 1e-6 GeV^-1 at 0.7 TeV scaled as
# sqrt(m_chi), which was 1.72x weaker than the published curve there. Same
# normalisation as this paper: their L_MD = (mu/2) chibar sigma F chi, so
# mu = 2 / lambda_plot.
DD_PANDAX_FILE = _HERE / "constraints_data" / "magdipole" / "pandax4t2023_magdipole.txt"
DD_M_PUBLISHED_MAX = 1.0e3   # [GeV] top of the published curve; sqrt(m_chi) above
DD_M_MIN = 1.0e1             # [GeV] drawn only above the xenon recoil-threshold turnover


# CMB bound for the INELASTICALLY SPLIT doublet (added 2026-09-14).
# With delta ~ O(100 keV) the excited state chi2 is Boltzmann-empty at
# recombination (delta/T ~ 4e5), so coannihilation chi1 chi2 -> gamma* -> f fbar,
# the channel cmb_dipole_bound() rests on, is switched off. What survives is
# chi1 chi1 -> gamma gamma through a VIRTUAL chi2 in the t/u channel, with two
# dipole insertions. Weiner & Yavin (arXiv:1206.2910) Eq. (9):
#     sigma v = (m^4 / 4 pi) (2 mu^2 / m_*)^2 / (1 + m^2 / m_*^2)^2
# m_* enters only through the propagator (1 + m^2/m_*^2 is the t-channel
# denominator at threshold), and with m_* - m = delta, delta/m ~ 1e-7, this is
#     sigma v = mu^4 m^2 / (4 pi),   s-wave.
# Their own check (mu = 6e-5 mu_N at 130 GeV gives sigma v <~ 1e-34 cm^3/s)
# reproduces that normalisation. mu is the same mu as in cmb_dipole_bound(),
# since their Eq. (8), sigma v(f fbar) = alpha q_f^2 mu^2, is Lambiase et al.'s Eq. (26).
# Injection: p_ann = f_eff <sigma v> / m_chi < 3.2e-28 cm^3 s^-1 GeV^-1 (Planck
# 2018). chi1 is self-conjugate and carries the whole relic density, so no Dirac
# factor 1/2 applies here:
#     mu < [4 pi p_ann / (f_eff m_chi)]^(1/4)     (p_ann converted to GeV^-3)
# mu ~ m_chi^(-1/4) up to the slow mass dependence of f_eff, so this bound
# TIGHTENS with mass. cmb_dipole_bound() carries the same gamma gamma term with
# the same f_eff, so the unsplit bound lies below this one at every mass: the
# splitting removes only e+e-.
P_ANN_PLANCK18 = 3.2e-28                          # [cm^3 s^-1 GeV^-1]
GEV2_TO_CM3_S = 0.389379e-27 * 2.99792458e10      # 1 GeV^-2 times c, in cm^3/s
COL_SPLIT = "#0B7285"                             # teal, not the grey CMB family

# f_eff (REVISED 2026-09-15). Both CMB curves take channel-specific f_eff(m_chi)
# from the tabulated Slatyer (2016) deposition efficiencies, 3 keV prescription
# (data/slatyer2016_feff_*.dat, provenance in data/README_slatyer2016_feff.md):
#     m_chi >= 5 GeV   PPPC final-state table, columns e+e- and gamma gamma
#     m_chi <  5 GeV   injected-particle table at E = m_chi (monochromatic pairs)
# The two tables agree to 2-3% at the 5 GeV join, and values are held at the
# table ends outside 5 keV - 100 TeV. Across 0.56-0.72 TeV, f_ee = 0.407 and
# f_gg = 0.387. FEFF_PHOTON = 0.4 is the constant read from the paper's prose
# before the tables were retrieved. It is kept for the "constant" and "legacy"
# conventions, and its 0.3-0.5 range moves mu by -7% / +5% where gamma gamma
# dominates (mu ~ f_eff^(-1/4)). The SSCK prescription sits about 13% higher in
# f_eff above 1 GeV, a 3% shift in mu, and is not used.
FEFF_PHOTON = 0.4
FEFF_TABLE_PPPC = _HERE / "data" / "slatyer2016_feff_PPPC_3keV.dat"
FEFF_TABLE_INJECTED = _HERE / "data" / "slatyer2016_feff_3keV.dat"
FEFF_PPPC_M_MIN = 5.0                             # [GeV] lowest mass in the PPPC table


def feff_channel(m_chi_GeV, channel):
    """Tabulated f_eff(m_chi) for s-wave annihilation into e+e- ("ee") or gamma gamma ("gg")."""
    if not hasattr(feff_channel, "cache"):
        pppc = np.loadtxt(FEFF_TABLE_PPPC, skiprows=1)
        inj = np.loadtxt(FEFF_TABLE_INJECTED, skiprows=1)
        feff_channel.cache = {
            "ee": (pppc[:, 0], pppc[:, 3], inj[:, 0] - 9.0, inj[:, 1]),
            "gg": (pppc[:, 0], pppc[:, 21], inj[:, 0] - 9.0, inj[:, 2]),
        }
    m_tab, f_tab, lg_inj, f_inj = feff_channel.cache[channel]
    m = np.asarray(m_chi_GeV, dtype=float)
    high = np.interp(np.log10(m), np.log10(m_tab), f_tab)
    low = np.interp(np.log10(m), lg_inj, f_inj)
    return np.where(m >= FEFF_PPPC_M_MIN, high, low)


def cmb_dipole_bound_split(m_chi_GeV, f_eff=None, p_ann=P_ANN_PLANCK18):
    """CMB energy-injection bound on the TRANSITION magnetic dipole of an
    inelastically split Dirac doublet [GeV^-1]: chi1 chi1 -> gamma gamma only,
    sigma v = mu^4 m_chi^2 / 4 pi (Weiner & Yavin Eq. 9). See the note above.

    f_eff=None takes the tabulated gamma gamma f_eff(m_chi). A number is used as a
    constant, and f_eff=FEFF_PHOTON restores the curve drawn before 2026-09-15."""
    m = np.asarray(m_chi_GeV, dtype=float)
    f = feff_channel(m, "gg") if f_eff is None else f_eff
    return (4.0 * np.pi * p_ann / (f * GEV2_TO_CM3_S * m)) ** 0.25


def cmb_dipole_bound(m_chi_GeV, include_gamma_gamma=True, feff="tabulated"):
    """CMB energy-injection bound on the magnetic dipole of UNSPLIT Dirac DM [GeV^-1].

    Two s-wave channels inject energy:
        chi chibar -> gamma* -> e+e-   sigma v = alpha mu^2       Lambiase et al. Eq. (26)
        chi chibar -> gamma gamma      sigma v = mu^4 m^2 / 4 pi  Weiner & Yavin Eq. (9), delta = 0
    p_ann = [f_ee alpha mu^2 + f_gg mu^4 m^2 / 4 pi] / m_chi < p_ann(Planck 2018),
    solved exactly as a quadratic in mu^2.

    feff selects the deposition convention, applied to both channels alike:
        "tabulated"  (default) channel-specific f_ee(m_chi) and f_gg(m_chi) from
                     feff_channel(), the efficiencies cmb_dipole_bound_split() uses
        "constant"   f_eff = FEFF_PHOTON = 0.4 on both channels
        "legacy"     the curve drawn on 2026-09-14, which mixed conventions without
                     saying so: e+e- at f = 1 through the Lambiase anchor
                     mu < 6.13e-5 sqrt(m_chi/GeV), gamma gamma at f_eff = 0.4
    include_gamma_gamma=False drops the two-photon channel. With feff="legacy" that
    is the e+e--only curve drawn before gamma gamma was added.

    Deliberately NOT applied in any convention:
        the Dirac factor 1/2. A symmetric chi chibar population of total density n
        annihilates at n^2 sigma v / 4 against n^2 sigma v / 2 for a self-conjugate
        one, which would loosen mu by sqrt(2) where e+e- dominates and by 2^(1/4)
        where gamma gamma does.
        the sum over charged SM fermions. Above the top threshold Sum Q^2 N_c = 8,
        which would tighten the e+e- term by sqrt(8) in mu. Only e+e- is kept, as in
        Lambiase et al. Eq. (26).
    Both move only the unsplit curve, not the split bound, and pull in opposite
    directions.
    """
    m = np.asarray(m_chi_GeV, dtype=float)
    if feff == "legacy":
        if not include_gamma_gamma:
            return CMB_MU_SQRT_COEFF * np.sqrt(m)
        b = P_ANN_PLANCK18 / (GEV2_TO_CM3_S * CMB_MU_SQRT_COEFF**2)   # alpha at f = 1, from the anchor
        f_gg = FEFF_PHOTON
    elif feff == "constant":
        b = FEFF_PHOTON * ALPHA
        f_gg = FEFF_PHOTON
    elif feff == "tabulated":
        b = feff_channel(m, "ee") * ALPHA
        f_gg = feff_channel(m, "gg")
    else:
        raise ValueError(f"feff must be 'tabulated', 'constant' or 'legacy', got {feff!r}")
    c = P_ANN_PLANCK18 * m / GEV2_TO_CM3_S                            # p_ann m_chi in GeV^-2
    if not include_gamma_gamma:
        return np.sqrt(c / b)
    a = f_gg * m**2 / (4.0 * np.pi)                                   # gamma gamma, per mu^4
    return np.sqrt(2.0 * c / (b + np.sqrt(b * b + 4.0 * a * c)))      # a mu^4 + b mu^2 = c


def _pandax_dipole_curve():
    """(m_chi [GeV], mu [GeV^-1]) of the digitised PandaX-4T limit, read once."""
    if not hasattr(_pandax_dipole_curve, "cache"):
        d = np.loadtxt(DD_PANDAX_FILE, comments="#")
        _pandax_dipole_curve.cache = (d[:, 0], 2.0 / d[:, 1])
    return _pandax_dipole_curve.cache


def dd_dipole_bound(m_chi_GeV):
    """Direct-detection bound on the DM magnetic dipole moment [GeV^-1].

    The digitised PandaX-4T observed limit, log-log interpolated over its
    published range (5.3 GeV - 1 TeV). Above 1 TeV it is continued from the
    1 TeV value as mu ~ sqrt(m_chi): once the recoil spectrum saturates the rate
    goes as n_chi sigma ~ mu^2/m_chi, and the published curve already follows
    that slope (0.500) over 0.1-1 TeV. NaN below the published range. Callers
    draw the continuation distinguishably (m_chi > DD_M_PUBLISHED_MAX).
    """
    m = np.atleast_1d(np.asarray(m_chi_GeV, dtype=float))
    mg, mug = _pandax_dipole_curve()
    out = np.full(m.shape, np.nan)
    inside = (m >= mg.min()) & (m <= mg.max())
    out[inside] = 10.0 ** np.interp(np.log10(m[inside]), np.log10(mg), np.log10(mug))
    above = m > mg.max()
    out[above] = mug[-1] * np.sqrt(m[above] / mg[-1])
    return out


def draw_ew_doublet_panel(ax, base_fs=None, linewidth=None,
                          mann_window=(550.0, 720.0), col_coll=COL_COLLIDER,
                          col_this=None, mu_band=None, direct_labels=False,
                          col_cmb=None, col_dd=None, band_edge_lw=None, sizes=None,
                          mass_label_rotation=90):
    """(m_chi, mu) plane: halo dipole-attenuation bound vs the one-loop dipole
    of a Dirac electroweak doublet -- the higgsino-like candidate class the
    companion halo fit prefers.

    mu_band: optional (m_chi, mu_lo, mu_hi, alpha), the 68% expected band on the
    halo bound, shaded under it and folded into its legend entry.

    band_edge_lw: when set together with mu_band, the halo bound is drawn as the
    band alone: the fill plus a line of this width on each edge, with no central
    curve. Default None: the curve is drawn as before.

    direct_labels: name each curve in the panel instead of drawing the legend
    below it (the paper figure). col_cmb / col_dd recolour the CMB and
    direct-detection overlays, which otherwise stay in the legacy greys.

    sizes: optional dict of type sizes in points with keys "label", "title",
    "tick", "legend", "annotation", "annotation_math" (curve names that carry
    a maths script) and "rotated" (the best-fit mass marker). Default None: every
    size follows base_fs as before.

    mass_label_rotation: angle of the best-fit mass marker drawn with
    direct_labels. Default 90 (along the band), as before."""
    base_fs, linewidth = _resolve_sizing(base_fs, linewidth)
    _fs = dict(label=base_fs, title=base_fs + 1, tick=base_fs - 2, legend=base_fs - 2,
               annotation=base_fs - 2.5, annotation_math=base_fs - 2.5, rotated=base_fs - 3)
    if sizes is not None:
        _fs.update(sizes)
    _this, COL_GUIDE = _theme_palette()
    if col_this is None:
        col_this = _this
    _D_XMIN, _D_XMAX = 1e0, 1e4
    _D_YMIN, _D_YMAX = 1e-8, 1e3

    m_b, mu_b = ew_doublet_dipole_bound()
    # Everything above the halo curve is a larger dipole moment, hence more
    # scattering than the Fermi-LAT halo spectrum allows: shade it as excluded
    # with a hatched brush on the boundary, the usual exclusion-plot idiom.
    ax.fill_between(m_b, mu_b, _D_YMAX, color=col_this, alpha=0.10, lw=0, zorder=0)
    ax.fill_between(m_b, mu_b, np.minimum(mu_b * 40.0, _D_YMAX),
                    facecolor="none", hatch="////", edgecolor=col_this,
                    lw=0.0, alpha=0.40, zorder=1)
    _band_only = mu_band is not None and band_edge_lw is not None
    h_halo, = ax.loglog(m_b, mu_b, color=col_this, lw=linewidth * 1.4, zorder=4,
                        label="Halo attenuation (this work)")
    if _band_only:
        h_halo.remove()
        h_halo = ax.plot([], [], color=col_this, lw=band_edge_lw,
                         label="Halo attenuation (this work)")[0]
    if mu_band is not None:
        _mb, _mu_lo, _mu_hi, _alpha = mu_band
        _ok = np.isfinite(_mu_lo) & np.isfinite(_mu_hi)
        ax.fill_between(_mb, np.where(_ok, _mu_lo, 1.0), np.where(_ok, _mu_hi, 1.0), where=_ok,
                        color=col_this, alpha=_alpha, lw=0, zorder=3.9)
        if _band_only:
            for _edge in (_mu_lo, _mu_hi):
                ax.plot(_mb, np.where(_ok, _edge, np.nan), color=col_this, lw=band_edge_lw, zorder=3.95)

    # Two competing bounds on the same plane, both STRONGER than attenuation.
    #
    # CORRECTED 2026-08-07.  These were previously omitted on the grounds that
    # the CMB dipole bound was off-scale.  That was an artefact of the wrong
    # conversion: constraint_generation/cmb_constraints.py applies the Boddy &
    # Gluscevic (2018) n=2 bound at the CMB temperature E = T_CMB0 ~ 2.3e-13 GeV,
    # where the dipole cross section is so suppressed that mu = 2/Lambda lands
    # 1e5-1e12 GeV^-1, off the top of the frame.  The relevant CMB constraint is
    # not a scattering bound at all but the ENERGY-INJECTION bound of Lambiase
    # et al., which is on-scale and ~4.7e3 times stronger than attenuation at
    # the best-fit annihilator mass.
    #
    # Both are drawn thin and grey: the panel's argument is not that the halo
    # bound is the strongest, but that it is the only one of the three that
    # survives an inelastic splitting of the doublet.
    _sub_kw = dict(color=_ink("0.45") if col_cmb is None else col_cmb,
                   lw=linewidth * (0.8 if col_cmb is None else 1.05), zorder=3)

    m_cmb_in = np.logspace(0, np.log10(CMB_M_PRIOR_MAX), 80)
    m_cmb_ex = np.logspace(np.log10(CMB_M_PRIOR_MAX), 4, 120)
    ax.loglog(m_cmb_in, cmb_dipole_bound(m_cmb_in), ls="-", **_sub_kw,
              label=r"CMB, unsplit ($e^+e^-+\gamma\gamma$) [Lambiase+ 2021]")
    # Dashed above the upper edge of their mass prior: the p_ann formalism is
    # mass-independent so the extrapolation is controlled, but it is an
    # extrapolation and must read as one.
    ax.loglog(m_cmb_ex, cmb_dipole_bound(m_cmb_ex), ls="--", **_sub_kw,
              label=r"CMB, extrapolated $m_\chi>100$ GeV")

    # Direct detection: the digitised PandaX-4T limit (dd_dipole_bound), drawn
    # from 10 GeV, as before, to the 1 TeV top of the published curve in
    # dash-dot, then DASHED above 1 TeV where it is the sqrt(m_chi) continuation.
    # Dash-dot on the published range keeps it distinct from the grey CMB curves.
    _dd_kw = dict(color=_ink("0.30") if col_dd is None else col_dd,
                  lw=linewidth * (0.8 if col_dd is None else 1.05), zorder=3)
    m_dd = np.logspace(np.log10(DD_M_MIN), np.log10(DD_M_PUBLISHED_MAX), 120)
    ax.loglog(m_dd, dd_dipole_bound(m_dd), ls=(0, (6, 1.6, 1, 1.6)), **_dd_kw,
              label=r"Direct detection [PandaX-4T]")
    m_dd_ex = np.logspace(np.log10(DD_M_PUBLISHED_MAX), 4, 60)
    ax.loglog(m_dd_ex, dd_dipole_bound(m_dd_ex), ls="--", **_dd_kw, label="_nolegend_")

    # Split doublet: only chi1 chi1 -> gamma gamma survives at recombination
    # (cmb_dipole_bound_split). Dotted and teal, so it cannot be read as part of
    # the grey unsplit CMB curve, which shares its gamma gamma term and runs just
    # below it at high mass.
    m_split = np.logspace(0, 4, 160)
    ax.loglog(m_split, cmb_dipole_bound_split(m_split), ls=(0, (1.0, 1.4)),
              color=_accent(COL_SPLIT), lw=linewidth * 1.2, zorder=3,
              label=r"CMB, split doublet ($\chi_1\chi_1\to\gamma\gamma$) [Weiner & Yavin]")

    m_grid = np.logspace(0, 4, 200)
    ax.loglog(m_grid, ew_doublet_dipole_prediction(m_grid),
              color=col_coll, lw=linewidth * 1.3, ls="-", zorder=4,
              label=r"EW doublet, $\mu \sim e g^{2}/64\pi^{2} m_\chi$")

    # Neutral grey, deliberately NOT the gold used for exclusion elsewhere in
    # the figure: this band marks a reference mass window, not a bound.
    ax.axvspan(*mann_window, color=COL_GUIDE, alpha=0.22, zorder=0,
               label=r"Halo best-fit $m_\chi^{\rm ann}$")

    # Region labels and the headline number: at the halo best-fit annihilator
    # mass the predicted doublet dipole sits this far below anything the halo
    # spectrum can currently reach. Computed here, never hard-coded.
    _m_mid = float(np.sqrt(mann_window[0] * mann_window[1]))
    _mu_bound = float(10.0 ** np.interp(np.log10(_m_mid), np.log10(m_b), np.log10(mu_b)))
    _mu_pred = float(ew_doublet_dipole_prediction(np.array([_m_mid]))[0])
    _dec = np.log10(_mu_bound / _mu_pred)

    _txt_bbox = dict(boxstyle="round,pad=0.18", fc=_ink("white"), ec="none", alpha=0.72)
    ax.text(1.3e0, 1.5e2,
            "Halo attenuation sensitivity estimate (this work)" if direct_labels else "Halo attenuation sensitivity estimate",
            color=col_this, fontsize=_fs["annotation"], fontweight="bold",
            ha="left", va="center", zorder=10, bbox=_txt_bbox)

    # DROPPED 2026-08-07: the "~7 decades" double-headed arrow used to span the
    # halo bound down to the doublet prediction at _m_mid.  Both overlay curves
    # now cross that span, so the arrow read as though it were measuring to one
    # of them.  Worse, halo -> direct detection is ALSO ~7 decades, so two
    # different 7s would have shared the panel.  The gap is still computed and
    # reported; the caption carries the numbers.
    _dec_dd = np.log10(_mu_bound / float(dd_dipole_bound(_m_mid)[0]))
    _dec_cmb = np.log10(_mu_bound / float(cmb_dipole_bound(_m_mid)))
    print(f"  [Fig5 right] at m_chi = {_m_mid:.0f} GeV: halo mu = {_mu_bound:.3e}, "
          f"CMB = {cmb_dipole_bound(_m_mid):.3e} ({_dec_cmb:.2f} dex stronger), "
          f"DD = {float(dd_dipole_bound(_m_mid)[0]):.3e} ({_dec_dd:.2f} dex stronger), "
          f"doublet prediction = {_mu_pred:.3e} ({_dec:.2f} dex below halo).")
    _mu_split = float(cmb_dipole_bound_split(_m_mid))
    print(f"  [Fig5 right] split doublet (gamma gamma only): CMB mu < {_mu_split:.3e}; "
          f"split/unsplit = {_mu_split / cmb_dipole_bound(_m_mid):.3f} "
          f"(vs e+e--only unsplit {_mu_split / cmb_dipole_bound(_m_mid, include_gamma_gamma=False):.3f}); "
          f"over {mann_window[0]:.0f}-{mann_window[1]:.0f} GeV "
          f"{cmb_dipole_bound_split(mann_window[0]):.3e} to {cmb_dipole_bound_split(mann_window[1]):.3e}.")

    ax.set_xlim(_D_XMIN, _D_XMAX)
    ax.set_ylim(_D_YMIN, _D_YMAX)
    ax.set_xlabel(r"$m_\chi$ [GeV]", fontsize=_fs["label"])
    ax.set_ylabel(r"$\mu$ [GeV$^{-1}$]", fontsize=_fs["label"])
    ax.set_title(r"Electroweak-doublet dipole", fontsize=_fs["title"])
    ax.tick_params(labelsize=_fs["tick"])
    if direct_labels:
        # Names sit beside their curves, in the curve colour, where each curve is
        # well separated from the others. Positions are data coordinates on the
        # fixed window above.
        ax.grid(True, which="major", alpha=0.18)
        _lab = dict(ha="left", va="center", zorder=11,
                    bbox=dict(boxstyle="round,pad=0.10", fc=_ink("white"), ec="none", alpha=0.85))
        ax.text(1.25, 1.5e-2, r"CMB, split doublet ($\chi_1\chi_1\to\gamma\gamma$)",
                color=_accent(COL_SPLIT), fontsize=_fs["annotation_math"], **_lab)
        ax.text(130.0, 2.2e-4, r"CMB, unsplit ($e^+e^-+\gamma\gamma$)",
                color=_sub_kw["color"], fontsize=_fs["annotation_math"], **_lab)
        ax.text(1.25, 1.1e-6, r"EW doublet, $\mu\sim eg^{2}/64\pi^{2}m_\chi$",
                color=col_coll, fontsize=_fs["annotation_math"], **_lab)
        ax.text(12.0, 4.5e-8, "Direct detection (PandaX-4T)",
                color=_dd_kw["color"], fontsize=_fs["annotation"], **_lab)
        ax.text(float(np.sqrt(mann_window[0] * mann_window[1])), 2.0e-1,
                r"best-fit $m_\chi^{\rm ann}$", color=_ink("0.35"),
                fontsize=_fs["rotated"], ha="center", va="center", rotation=mass_label_rotation,
                zorder=11)
        return
    ax.grid(True, which="both", alpha=0.2)
    # Below-plot legend -- matches the left (dark-Higgs) panel's FIG5_LEGEND_KW
    # layout in make_paper_results_figures.py so both halves of Fig 5 read the
    # same way (same fontsize, same anchor below the axes, same 2-column grid).
    # Six entries now (was three).  Kept at ncol=1 to match the left panel:
    # a second column is wider than the right axes and runs underneath the
    # dark-Higgs legend.  The driver reserves the extra vertical space.
    handles, labels = ax.get_legend_handles_labels()
    if mu_band is not None:
        from matplotlib.patches import Patch
        labels = [l + ", 68% expected band" if h is h_halo else l for h, l in zip(handles, labels)]
        if _band_only:
            from matplotlib.colors import to_rgba
            handles = [Patch(facecolor=to_rgba(col_this, mu_band[3]), edgecolor=col_this, linewidth=band_edge_lw)
                       if h is h_halo else h for h in handles]
        else:
            handles = [(Patch(facecolor=col_this, alpha=mu_band[3], edgecolor="none"), h)
                       if h is h_halo else h for h in handles]
    ax.legend(handles, labels, fontsize=_fs["legend"], loc="upper center",
              bbox_to_anchor=(0.5, -0.2), ncol=1,
              **theme_legend_kw(),
              borderpad=0.35, handlelength=2.0, handletextpad=0.45,
              columnspacing=0.9, labelspacing=0.30)


def draw_dark_photon_panel(ax, m_chi_GeV=500.0, base_fs=None, linewidth=None):
    base_fs, linewidth = _resolve_sizing(base_fs, linewidth)
    COL_THIS, COL_GUIDE = _theme_palette()
    M_Ap = np.logspace(-3, 2, 200)  # 1 MeV – 100 GeV
    eps_max = dark_photon_bound(M_Ap, m_chi_GeV=m_chi_GeV, g_chi=G_STAR)
    ax.loglog(M_Ap, eps_max, color=COL_THIS, lw=linewidth * 1.4,
              label=f"Halo scattering (this work), $m_\\chi = {m_chi_GeV:.0f}$ GeV")

    # BaBar / NA64 / SN1987A envelopes
    ax.loglog(M_Ap, dark_photon_babar_bound(M_Ap), color=COL_COLLIDER, lw=linewidth,
              label="BaBar (visible mode)")
    ax.loglog(M_Ap, dark_photon_na64_bound(M_Ap), color=COL_BEAMDUMP, lw=linewidth,
              label="NA64 (invisible mode)")
    ax.loglog(M_Ap, dark_photon_sn1987a_bound(M_Ap), color=COL_ASTRO, lw=linewidth,
              ls="--", label="SN1987A (energy loss)")

    ax.set_xlim(1e-3, 1e2)
    ax.set_ylim(1e-8, 1e4)
    ax.set_xlabel(r"$M_{A'}$ [GeV]", fontsize=base_fs)
    ax.set_ylabel(r"$|\epsilon|$", fontsize=base_fs)
    ax.set_title(r"Kinetically mixed dark photon", fontsize=base_fs + 1)
    ax.tick_params(labelsize=base_fs - 2)
    ax.grid(True, which="both", alpha=0.2)
    ax.legend(fontsize=base_fs - 1, loc="lower right",
              **theme_legend_kw(),
              borderpad=0.4, handlelength=2.4, handletextpad=0.5,
              labelspacing=0.4)


# =============================================================================
# Entry point
# =============================================================================

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--outfile", default="uv_translation_bounds",
                   help="Basename for the output PDF/PNG (default: uv_translation_bounds)")
    p.add_argument("--style", default="paper")
    p.add_argument("--fig-width", type=float, default=7.05)
    p.add_argument("--fig-height", type=float, default=3.4)
    p.add_argument("--base-fontsize", type=float, default=10)
    p.add_argument("--linewidth", type=float, default=1.4)
    p.add_argument("--mchi", type=float, default=500.0,
                   help="Fiducial scatterer mass (GeV) at which the halo bound is read off.")
    args = p.parse_args(argv)

    if args.style:
        os.environ["TRINITY_PLOT_STYLE"] = args.style
    set_paper_style(base_fontsize=args.base_fontsize, linewidth=args.linewidth,
                    n_colors=14, cmap_name="plasma")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # 2026-07-17: dark-photon panel removed (anapole/CR real-photon amplitude
    # is exactly zero at tree level -- no halo bound exists on (epsilon, M_A')).
    # Replaced by the electroweak-doublet dipole panel.
    fig, (ax_h, ax_d) = plt.subplots(1, 2, figsize=(args.fig_width, args.fig_height))
    draw_dark_higgs_panel(ax_h, m_chi_GeV=args.mchi,
                          base_fs=args.base_fontsize, linewidth=args.linewidth)
    draw_ew_doublet_panel(ax_d, base_fs=args.base_fontsize, linewidth=args.linewidth)
    fig.tight_layout()
    fig.subplots_adjust(wspace=0.22)

    save_figure(fig, str(OUTPUT_DIR / args.outfile))
    fig.savefig(str(OUTPUT_DIR / f"{args.outfile}.pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved UV translation bounds: {OUTPUT_DIR / args.outfile}.{{png,pdf}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
