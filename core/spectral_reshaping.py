"""
spectral_reshaping.py
=====================
Spectral reshaping pipeline for photon-DM scattering applied to the
Totani halo excess.

The original calculation in this file is a halo-component transfer
approximation: it applies scattering to the extracted NFW/PPPC halo component
being compared against Totani's halo-template posterior. That is not a full
sky-level forward model. Photon-DM scattering would act on every photon
component that crosses the DM column, so this module now also provides
PhotonTransferComponent and transfer_photon_components(...) as the scaffold for
multi-component calculations.

For a single source component, this module replaces the simple attenuation model
    Phi_att = Phi_0 * exp(-tau)
with the physically complete single-scatter redistribution:
    Phi_obs[i] = Phi_0[i]*exp(-tau[i]) + sum_j K[i,j]*tau[j]*Phi_0[j]*exp(-tau[j])

where K is the energy redistribution matrix built from the differential
cross section and DM-frame kinematics.

Design
------
The module is deliberately self-contained: it imports from the existing
`attenuation_eft.py` (for optical depth infrastructure) and `cross_sections.py`
(for dσ/dΩ), and from the new `kinematics.py`. It does NOT modify those files.

Public API
----------
ReshapingConfig                  : dataclass holding all run parameters
build_dsigma_grid(...)           : construct (nE, nTheta) dσ/dΩ array [cm^2/sr]
build_sigma_tot(...)             : compute σ_tot(E) [cm^2] from the grid
build_kernel(...)                : assemble redistribution matrix K[i,j]
compute_tau_spectrum(...)        : tau(E) from existing attenuation_eft machinery
halo_component_transfer_spectrum(...): transferred single-component Phi_obs
reshaped_halo_spectrum(...)      : backward-compatible alias for the above
transfer_photon_components(...)  : sum several transferred photon components
chi2_reshaping(...)              : chi^2 vs Totani data for a single (m_chi, Lambda)
scan_reshaping_chi2(...)         : 2D grid scan over (m_chi, Lambda)
save_reshaping_scan(...)         : save scan results to compressed .npz
load_reshaping_scan(...)         : reload scan results

The reshaping scan replaces `chi2_grid_scan_eft` in attenuation_eft.py when
you want the physically complete treatment.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field, replace as _dc_replace
from pathlib import Path
from typing import Optional, Callable, Sequence
import os

# Local imports from Totani_Scattering core modules
from core.cross_sections import (
    get_flat_weak_cross_sections,
    get_t_lab_DMrest,
    get_s_lab_DMrest,
)
from core.attenuation_eft import (
    compute_tau_bar_spectrum_eft,
    sigma_tot_fermionic_array,
    sigma_tot_scalar_array,
    dsigma_dOmega_fermionic,
    dsigma_dOmega_scalar,
    roi_tau_prefactor,
    # E_BINS_GEV / PHI_TOTANI / SIGMA_TOTANI are NOT imported here: they are
    # defaults for callers that pass no energy axis, and importing them by name
    # would defeat the lazy load in core.attenuation_eft (see the note there)
    # and make this module unimportable without the companion's chains.
    COS_THETA_MAX,
    FB_TO_CM2,
    OPERATOR_METADATA,
)
from core.kinematics import (
    build_redistribution_matrix,
    roi_recovery_fraction,
    reshaped_spectrum,
    scattered_energy_grid,
    max_energy_loss_fraction,
)

# ---------------------------------------------------------------------------
# Constants (replicated here for clarity; sourced from attenuation_eft.py)
# ---------------------------------------------------------------------------

_N_THETA_DEFAULT = 1000   # integration nodes in cos(theta); 1000 is sufficient
                           # for the dipole/Rayleigh operators at these energies


def configure_totani_arrays(mcmc_dir) -> None:
    """Reconfigure E_BINS_GEV / PHI_TOTANI / SIGMA_TOTANI for the chosen halo profile.

    Updates both the attenuation_eft module globals and the local bindings in
    this module (used by ReshapingConfig defaults and pppc_energy_flux_template).
    Call this once at the start of any pipeline script after selecting a halo
    profile, passing the corresponding entry from totani_data_loader._MCMC_DIRS.
    """
    import core.attenuation_eft as _aeft
    _aeft.configure_totani_arrays(mcmc_dir)
    global E_BINS_GEV, PHI_TOTANI, SIGMA_TOTANI
    E_BINS_GEV = _aeft.E_BINS_GEV
    PHI_TOTANI = _aeft.PHI_TOTANI
    SIGMA_TOTANI = _aeft.SIGMA_TOTANI


def _default_spectrum(i):
    """i-th of (E_BINS_GEV, PHI_TOTANI, SIGMA_TOTANI), loaded on demand."""
    for name in ("E_BINS_GEV", "PHI_TOTANI", "SIGMA_TOTANI")[i:i + 1]:
        if name in globals():                 # set by configure_halo_profile
            return globals()[name].copy()
    from core.attenuation_eft import totani_arrays
    return totani_arrays()[i].copy()


# ---------------------------------------------------------------------------
# Configuration dataclass
# ---------------------------------------------------------------------------

@dataclass
class ReshapingConfig:
    """
    All parameters that define one reshaping calculation.

    Physical parameters
    -------------------
    m_chi : float
        DM mass [GeV].
    Lambda : float
        EFT cutoff scale [GeV]. Ignored for Higgs-portal mode.
    dm_type : str
        'fermionic' or 'scalar'.
    operator : str
        EFT operator key (must match attenuation_eft.OPERATOR_METADATA) or
        'higgs_portal' for the UV-complete Higgs-mediated calculation.
    c_s, c_p, c_phi : float
        Wilson coefficients (dimensionless). Default 1.0 each.
    majorana : bool
        If True, enforce Majorana constraints on operator selection.
    y_eff : float
        Effective Higgs-portal coupling in GeV, using the York/fig6 convention
        (only used when operator='higgs_portal').

    ROI / integration parameters
    -----------------------------
    l_grid, b_grid : array
        Galactic longitude/latitude grids for the emissivity-weighted
        optical depth average. Defaults match attenuation_eft.py driver.
    n_theta : int
        Number of cos(theta) integration nodes.
    cos_theta_max : float
        Upper limit on cos(theta) to avoid the forward-scattering divergence
        in gravitational cross sections. Set to 1.0 for EFT operators
        (which are regular at theta=0). Defaults to COS_THETA_MAX from
        attenuation_eft.py.
    roi_half_angle_deg : float
        ROI half-opening angle for in-ROI recovery fraction weighting.
        Set to None to use unity weights (conservative: all in-scattered
        photons are recovered).
    apply_roi_weight : bool
        Whether to apply the geometric ROI recovery fraction to the kernel.

    Energy axis
    -----------
    E_bins : array
        Photon energy bin centres [GeV]. Defaults to Totani's 13 bins.
    phi_0 : array
        Intrinsic source spectrum to reshape. Defaults to PHI_TOTANI only as
        a backward-compatible placeholder; for the physical annihilation
        analysis use a PPPC template from pppc_energy_flux_template.
    phi_data : array
        Observed target spectrum. Defaults to PHI_TOTANI (Totani Fig. 8
        NFW-rho^2 halo component read-off).
    phi_err : array
        1-sigma errors on phi_data. Defaults to SIGMA_TOTANI.
    fit_normalization : bool
        If True, chi-squared calculations fit the overall intrinsic template
        normalization analytically. This is the quantity that maps onto the
        required annihilation cross section for a fixed annihilation spectrum.
    max_tau_single_scatter : float or None
        Reject chi-squared points whose maximum optical depth is above this
        value. The transfer model keeps only zero- and one-scatter terms, so
        opaque points require a full cascade/radiative-transfer calculation.
    require_lambda_gt_mdm : bool
        If True, points with Lambda <= m_chi are treated as outside the EFT
        regime and return NaN chi-squared values.
    """

    # Physical
    m_chi: float = 600.0          # GeV (Totani preferred range midpoint)
    Lambda: float = 1e3           # GeV
    dm_type: str = "fermionic"
    operator: str = "dipole_magnetic"
    c_s: float = 1.0
    c_p: float = 0.0
    c_phi: float = 1.0
    majorana: bool = False
    y_eff: float = 1.0            # Higgs portal only, York/fig6 convention [GeV]

    # ROI
    l_grid: np.ndarray = field(
        default_factory=lambda: np.linspace(-60.0, 60.0, 15)
    )
    b_grid: np.ndarray = field(
        default_factory=lambda: np.concatenate([
            np.linspace(-60.0, -10.0, 8),
            np.linspace(10.0, 60.0, 8),
        ])
    )
    # Optional scalar column-density prefactor K [GeV/cm^2]. When set, the ROI
    # integration in ``roi_tau_prefactor`` is bypassed and ``tau = K * sigma / m_chi``
    # is used directly. Populate this for datasets with a well-defined single
    # J-factor (dSphs from the McDaniel 2024 catalog; the cosmological IGRB
    # baseline). Leave as ``None`` for the halo ROI-average path.
    tau_prefactor_override: Optional[float] = None

    # Integration
    #
    # sigma_model selects how sigma_tot is obtained:
    #   "linear_grid" (default) -- LEGACY. Integrates dsigma/dOmega on a linear
    #       cos(theta) grid of n_theta nodes with a hard forward cut at
    #       cos_theta_max. CARRIES A QUADRATURE ERROR: the forward peak has
    #       angular width ~ m_chi/omega, so for omega/m_chi >~ 100 it falls
    #       between nodes and the trapezoid returns peak-height x spacing. The
    #       estimate is not convergent -- it scales as 1/n_theta and only
    #       stabilises once n_theta > 2*omega/m_chi (~3e5 at m_chi = 1e-3 GeV,
    #       against the 160-200 actually used). Measured against a resolved log
    #       grid at the SAME cut it is wrong by up to a factor 126 at
    #       m_chi <~ 0.1 GeV, in operator-dependent directions.
    #       RETAINED so the published grids can be regenerated. It reproduces
    #       the published numbers, which are affected by that error at low mass.
    #       It is NOT a defensible alternative to "closed_form".
    #   "closed_form" -- exact F_i(u_min) - F_i(u_max), no grid anywhere.
    #       Verified against the amplitude by symbolic differentiation and
    #       against resolved quadrature to 1e-6 from m_chi = 1e-5 to 1e9 GeV.
    sigma_model: str = "linear_grid"

    # Fractional energy loss defining bin migration. Only used by
    # sigma_model="closed_form".
    #   None (default) -- DERIVED PER BIN from E_bins by core.bin_geometry, so
    #       the threshold belongs to the dataset that is loaded. Gives 0.230548
    #       on the halo grid (ratio 1.689030) and 0.159104 on the IGRB grid
    #       (ratio 1.414214).
    #   float or (nE,) array -- explicit override, for reproducing grids built
    #       before 2026-09-18, when this field was a hard-coded 0.231 and every
    #       non-halo run silently used the halo's binning.
    f_bin: Optional[float | np.ndarray] = None
    # 1 - cos(theta_ROI) for the hard-cut removal model. None -> energy
    # migration only. Superseded by the computed w(theta) when
    # roi_recovery_model="template" (see core/roi_recovery.py).
    x_roi: Optional[float] = None

    n_theta: int = _N_THETA_DEFAULT
    cos_theta_max: float = COS_THETA_MAX
    roi_half_angle_deg: Optional[float] = 60.0
    apply_roi_weight: bool = True

    # Kernel integration nodes.
    #   "linear_cos" : np.linspace(-1, cos_theta_max, n_theta), the published
    #                  path. Carries three errors -- a linear grid that cannot
    #                  resolve a forward peak of width ~ m_chi/omega (needs
    #                  ~34k nodes at m_chi = 0.1 GeV against the 1000 used), a
    #                  hard forward cut discarding x < 1e-4 (the whole peak for
    #                  m_chi < 1.7e-2 GeV), and bin edges that snap to nodes.
    #   "exact_u"    : analytic per-bin u-intervals with log-spaced segmented
    #                  Gauss-Legendre. Column-sum closure holds to machine
    #                  precision and sigma_tot matches the closed forms to
    #                  1.8e-10 across 1e-5 to 1e8 GeV.
    # Default is unchanged so every published grid stays reproducible.
    kernel_nodes: str = "linear_cos"

    # ROI recovery weight applied inside the kernel.
    #   "cone"     : kinematics.roi_recovery_fraction, a circular cone of
    #                half-angle roi_half_angle_deg with the source at its
    #                centre. The published choice.
    #   "template" : roi_recovery.halo_recovery_fraction, computed from the
    #                halo template rho^p (p = roi_emissivity_power) over the
    #                actual box ROI. Not a cone at any radius: 0.895 at 5 deg
    #                where the 60 deg cone gives 1.0, but 0.15 at 90 deg where
    #                that cone gives 0 (values for p = 2).
    #   "unity"    : w == 1 identically -- the correct IGRB treatment. An
    #                isotropic source seen against a scatterer of the
    #                cosmological mean density has no boundary for a photon to
    #                be deflected across: every photon scattered out of a line
    #                of sight is replaced by a statistically identical one
    #                scattered in. Angular escape removes nothing, so ENERGY
    #                MIGRATION is the only channel. Declared explicitly rather
    #                than left implicit in "not template", because the halo and
    #                IGRB arms then have visibly different loss channels -- see
    #                roi_recovery.igrb_recovery_fraction for the derivation.
    # Only consulted when kernel_nodes="exact_u"; the legacy path keeps its own.
    roi_recovery_model: str = "cone"
    # Emissivity power p of the halo template that weights the "template" w(theta).
    # Must match the halo profile (2 for rho^2, 2.5 for rho^2.5). Before
    # 2026-09-15 it was fixed at 2 for every profile.
    roi_emissivity_power: float = 2.0

    # Dark matter column entering tau = K sigma / m_chi when no
    # tau_prefactor_override is given (the halo).
    #   "cospatial" : emission co-spatial with the scatterers; each photon
    #                 crosses only the column from its production point to the
    #                 observer, weighted by rho^roi_emissivity_power, with the
    #                 sightlines weighted by solid angle (cos b). Production
    #                 setting.
    #   "cospatial_unweighted" : the same column with equal weights on the nodes
    #                 of l_grid x b_grid (production setting 2026-11-11 to
    #                 2026-11-13; K = 1.933e22 / 2.168e22 GeV/cm^2 for rho^2 /
    #                 rho^2.5); kept for comparison with earlier results.
    #   "full_v1"   : each sightline's whole column to the far-side virial
    #                 radius, weighted by rho^2 for every profile. Reproduces
    #                 the grids of arXiv:2608.29546 v1 together with
    #                 density_constant="v1".
    column_model: str = "cospatial"

    # Msun kpc^-3 to GeV cm^-3 constant of the dark matter density (core/units.py).
    #   "standard" : from CODATA/IAU constants, 3.796434901e-8. Production setting.
    #   "v1"       : 3.817e-8, the v1 constant for reproducing the published grids
    #                and the stored results made with it. Every column (and so
    #                tau) is linear in it.
    # Not used when tau_prefactor_override is given.
    density_constant: str = "standard"

    # Energy / spectrum
    # Defaults resolve the halo spectrum lazily (core.attenuation_eft), so a
    # config that carries its own spectrum -- which is every config the figure
    # and constraint pipelines build -- never touches the companion's chains.
    E_bins: np.ndarray = field(default_factory=lambda: _default_spectrum(0))
    phi_0: np.ndarray = field(default_factory=lambda: _default_spectrum(1))
    phi_data: np.ndarray = field(default_factory=lambda: _default_spectrum(1))
    phi_err: np.ndarray = field(default_factory=lambda: _default_spectrum(2))
    fit_normalization: bool = True
    max_tau_single_scatter: Optional[float] = 0.3
    require_lambda_gt_mdm: bool = True

    def __post_init__(self):
        self.E_bins = np.asarray(self.E_bins, dtype=float)
        self.phi_0 = np.asarray(self.phi_0, dtype=float)
        self.phi_data = np.asarray(self.phi_data, dtype=float)
        self.phi_err = np.asarray(self.phi_err, dtype=float)
        self.l_grid = np.asarray(self.l_grid, dtype=float)
        self.b_grid = np.asarray(self.b_grid, dtype=float)

        if self.E_bins.shape != self.phi_0.shape:
            raise ValueError(
                f"E_bins ({self.E_bins.shape}) and phi_0 ({self.phi_0.shape}) "
                f"must have the same length."
            )
        if self.E_bins.shape != self.phi_data.shape:
            raise ValueError(
                f"E_bins ({self.E_bins.shape}) and phi_data ({self.phi_data.shape}) "
                f"must have the same length."
            )
        if self.phi_err.shape != self.phi_data.shape:
            raise ValueError(
                f"phi_err ({self.phi_err.shape}) must match phi_data ({self.phi_data.shape})."
            )


@dataclass
class PhotonTransferComponent:
    """
    One photon source population to propagate through photon-DM scattering.

    This is the building block for calculations beyond the current
    halo-component approximation. Each component carries its own intrinsic
    spectrum and either an explicit tau(E) or its own line-of-sight grids for
    the optical-depth average. If tau is provided it is used directly. If
    l_grid/b_grid are omitted, the parent ReshapingConfig grids are used.

    Examples of physically distinct components are:
      - NFW annihilation halo photons
      - isotropic/extragalactic photons
      - Galactic diffuse foreground photons
      - a phenomenological high-energy background bath

    The geometry fields are intentionally explicit because applying the NFW
    halo optical-depth average to every sky component would hide the assumption
    that motivated this helper.
    """

    name: str
    phi_0: np.ndarray
    normalization: float = 1.0
    tau: Optional[np.ndarray] = None
    l_grid: Optional[np.ndarray] = None
    b_grid: Optional[np.ndarray] = None
    note: str = ""


_PPPC_CHANNEL_ALIASES = {
    "bb": "b",
    "bbar": "b",
    "b b": "b",
    "b_bbar": "b",
    "ww": "W",
    "w+w-": "W",
    "w+ w-": "W",
    "w": "W",
    "tautau": r"\[Tau]",
    "tau+tau-": r"\[Tau]",
    "tau": r"\[Tau]",
    "mumu": r"\[Mu]",
    "mu": r"\[Mu]",
    "ee": "e",
    "e": "e",
    "zz": "Z",
    "z": "Z",
    "gg": "g",
    "g": "g",
    "gammagamma": r"\[Gamma]",
    "gamma": r"\[Gamma]",
    "hh": "h",
    "h": "h",
    "tt": "t",
    "t": "t",
    "cc": "c",
    "c": "c",
    "qq": "q",
    "q": "q",
}


def default_pppc_gamma_table_path() -> Path:
    """
    Locate the PPPC Release 6.0 gamma-ray production table if it is available.

    Preferred locations:
      1. $PPPC4DMID_GAMMAS
      2. Totani_Scattering/data/AtProduction_gammas.dat
      3. $GAMMAPY_DATA/dark_matter_spectra/PPPC4DMID/AtProduction_gammas.dat
    """
    candidates = []
    if os.environ.get("PPPC4DMID_GAMMAS"):
        candidates.append(Path(os.environ["PPPC4DMID_GAMMAS"]))
    candidates.append(Path(__file__).resolve().parent.parent / "data" / "AtProduction_gammas.dat")
    if os.environ.get("GAMMAPY_DATA"):
        candidates.append(
            Path(os.environ["GAMMAPY_DATA"])
            / "dark_matter_spectra"
            / "PPPC4DMID"
            / "AtProduction_gammas.dat"
        )
    for path in candidates:
        if path.exists():
            return path
    return candidates[0] if candidates else Path("AtProduction_gammas.dat")


def _pppc_column_name(channel: str) -> str:
    key = str(channel).strip()
    if key in _PPPC_CHANNEL_ALIASES.values():
        return key
    norm = key.lower().replace(" ", "").replace("_", "")
    return _PPPC_CHANNEL_ALIASES.get(norm, key)


def pppc_dnde_from_table(
    E_bins: np.ndarray,
    m_ann_GeV: float,
    *,
    channel: str = "WW",
    table_path: str | Path | None = None,
) -> np.ndarray:
    """
    Interpolate the PPPC4DMID gamma-ray production table.

    The table columns are mDM, Log[10,x], and dN/dLog10x for each primary
    annihilation channel, with x = E_gamma / mDM.  Totani cites PPPC 4 DM ID
    Release 6.0 and uses these production spectra for bb, W+W-, and tau+tau-.
    """
    try:
        from astropy.table import Table
    except ImportError as exc:
        raise ImportError(
            "Reading PPPC tables requires astropy. Install requirements_analysis.txt "
            "or use a Python environment with astropy available."
        ) from exc

    E_bins = np.asarray(E_bins, dtype=float)
    path = Path(table_path) if table_path is not None else default_pppc_gamma_table_path()
    if not path.exists():
        raise FileNotFoundError(
            f"PPPC gamma table not found: {path}\n"
            "Download the PPPC4DMID Release 6.0 numerical gamma table "
            "'AtProduction_gammas.dat' from https://www.marcocirelli.net/PPPC4DMID.html "
            "and place it at Totani_Scattering/data/AtProduction_gammas.dat, or set "
            "PPPC4DMID_GAMMAS=/path/to/AtProduction_gammas.dat."
        )

    table = Table.read(str(path), format="ascii.fast_basic", guess=False, delimiter=" ")
    channel_col = _pppc_column_name(channel)
    if channel_col not in table.colnames:
        raise ValueError(
            f"Channel {channel!r} maps to PPPC column {channel_col!r}, "
            f"but that column is not in {path}. Available columns include: "
            f"{', '.join(table.colnames[:10])}, ..."
        )

    masses = np.asarray(table["mDM"], dtype=float)
    log10x = np.asarray(table["Log[10,x]"], dtype=float)
    dndlogx = np.asarray(table[channel_col], dtype=float)

    target_logm = np.log10(float(m_ann_GeV))
    target_logx = np.log10(E_bins / float(m_ann_GeV))
    unique_masses = np.unique(masses)
    unique_logm = np.log10(unique_masses)

    if target_logm < unique_logm.min() or target_logm > unique_logm.max():
        raise ValueError(
            f"m_ann={m_ann_GeV:g} GeV is outside the PPPC table mass range "
            f"[{unique_masses.min():g}, {unique_masses.max():g}] GeV."
        )

    spectra_at_mass = []
    for m in unique_masses:
        mask = masses == m
        order = np.argsort(log10x[mask])
        lx = log10x[mask][order]
        vals = dndlogx[mask][order]
        interp_vals = np.interp(target_logx, lx, vals, left=0.0, right=0.0)
        spectra_at_mass.append(interp_vals)
    spectra_at_mass = np.asarray(spectra_at_mass, dtype=float)

    dndlogx_target = np.array([
        np.interp(target_logm, unique_logm, spectra_at_mass[:, i])
        for i in range(len(E_bins))
    ])
    return dndlogx_target / (E_bins * np.log(10.0))


def pppc_energy_flux_template(
    E_bins: np.ndarray,
    m_ann_GeV: float,
    *,
    channel: str = "WW",
    primary: str = "gamma",
    table_path: str | Path | None = None,
    normalise: bool = False,
) -> np.ndarray:
    """
    Build an intrinsic annihilation photon template from the PPPC4DMID table.

    The package returns dN/dE in GeV^-1.  Totani's spectrum is plotted as an
    energy-flux-like quantity, so the shape used here is E^2 dN/dE.  The
    The default keeps the physical PPPC yield normalization.  With this
    convention, the fitted template amplitude can be converted directly to
    <sigma v> using smooth_nfw_sigma_v_from_norm.
    """
    E_bins = np.asarray(E_bins, dtype=float)
    if primary != "gamma":
        raise ValueError("Only primary='gamma' is supported by the PPPC gamma table loader.")
    dnde = pppc_dnde_from_table(
        E_bins,
        float(m_ann_GeV),
        channel=channel,
        table_path=table_path,
    )
    dnde = np.where(np.isfinite(dnde) & (dnde > 0.0), dnde, 0.0)

    template = E_bins**2 * dnde
    if normalise:
        positive_data = PHI_TOTANI > 0.0
        template_peak = float(np.nanmax(template[positive_data])) if np.any(positive_data) else 0.0
        data_peak = float(np.nanmax(PHI_TOTANI[positive_data])) if np.any(positive_data) else 1.0
        if template_peak > 0.0 and np.isfinite(template_peak):
            template = template * (data_peak / template_peak)

    return template


def smooth_nfw_sigma_v_from_norm(
    fitted_norm: float,
    m_ann_GeV: float,
    *,
    J_pole_Msun2_kpc5: float = 8.93e14,
    density_constant: str = "standard",
) -> float:
    """
    Convert the fitted E^2 dN/dE template amplitude into <sigma v>.

    For the smooth NFW-rho^2 case, Totani uses

        dPhi/dE = <sigma v> / (8 pi m_chi^2) * dN/dE * J_pole.

    The fitting template is E_GeV^2 dN/dE in GeV per annihilation, while
    Totani's plotted spectrum is in MeV cm^-2 s^-1 sr^-1. Therefore

        y_MeV = fitted_norm * E_GeV^2 dN/dE

    implies

        fitted_norm = 1000 * <sigma v> * J_pole / (8 pi m_chi^2).

    density_constant selects the Msun kpc^-3 to GeV cm^-3 constant ("standard"
    or "v1", core/units.py). Returns <sigma v> in cm^3 s^-1.
    """
    from core.units import KPC_TO_CM, msun_kpc3_to_gev_cm3

    J_pole_GeV2_cm5 = (
        float(J_pole_Msun2_kpc5)
        * msun_kpc3_to_gev_cm3(density_constant)**2
        * KPC_TO_CM
    )
    return float(fitted_norm) * 8.0 * np.pi * float(m_ann_GeV)**2 / (
        1000.0 * J_pole_GeV2_cm5
    )


# ---------------------------------------------------------------------------
# Differential cross section grid
# ---------------------------------------------------------------------------

def build_dsigma_grid(
    cfg: ReshapingConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build the (nE, nTheta) differential cross section array.

    Parameters
    ----------
    cfg : ReshapingConfig

    Returns
    -------
    cos_theta_vals : (nTh,)   integration nodes
    dsig : (nE, nTh)          dσ/dΩ [cm^2 / sr]
    sigma_tot : (nE,)         total cross section [cm^2], integrated from dsig
    """
    nE = len(cfg.E_bins)
    cos_theta_vals = np.linspace(-1.0, cfg.cos_theta_max, cfg.n_theta)
    theta_vals = np.arccos(cos_theta_vals)   # (nTh,)

    # Broadcast: shape (nE, nTh)
    E2 = cfg.E_bins[:, None]
    th2 = theta_vals[None, :]

    if cfg.operator == "higgs_portal":
        # Use the UV-complete Higgs-portal amplitude from cross_sections.py
        dsig_raw = get_flat_weak_cross_sections(
            cfg.m_chi, cfg.y_eff, th2, E2,
            frame="lab", in_SI=False, which="full",
        )  # fb/sr
        dsig = np.where(np.isfinite(dsig_raw) & (dsig_raw >= 0.0),
                        dsig_raw * FB_TO_CM2, 0.0)

    elif cfg.dm_type == "fermionic":
        dsig_raw = dsigma_dOmega_fermionic(
            cfg.m_chi, th2, E2,
            cfg.c_s, cfg.c_p, cfg.Lambda,
            operator=cfg.operator,
            majorana=cfg.majorana,
        )  # fb/sr
        dsig = np.where(np.isfinite(dsig_raw) & (dsig_raw >= 0.0),
                        dsig_raw * FB_TO_CM2, 0.0)

    elif cfg.dm_type == "scalar":
        dsig_raw = dsigma_dOmega_scalar(
            cfg.m_chi, th2, E2,
            cfg.c_phi, cfg.Lambda,
        )  # fb/sr
        dsig = np.where(np.isfinite(dsig_raw) & (dsig_raw >= 0.0),
                        dsig_raw * FB_TO_CM2, 0.0)

    else:
        raise ValueError(f"Unknown dm_type: {cfg.dm_type!r}")

    # Integrate for σ_tot(E)
    sigma_tot = 2.0 * np.pi * np.trapezoid(dsig, cos_theta_vals, axis=1)   # (nE,)

    return cos_theta_vals, dsig, sigma_tot


# ---------------------------------------------------------------------------
# Optical depth spectrum
# ---------------------------------------------------------------------------

def resolve_f_bin(f_bin, E_bins) -> np.ndarray:
    """Energy-migration fraction to use: the override if given, else derived.

    Derivation is per bin from the bin edges of the spectrum actually loaded
    (core.bin_geometry). A scalar override is broadcast to every bin, which is
    what the pre-2026-09-18 hard-coded 0.231 did.
    """
    from core.bin_geometry import f_bin_per_bin
    E = np.asarray(E_bins, dtype=float)
    if f_bin is None:
        return f_bin_per_bin(E)
    f = np.asarray(f_bin, dtype=float)
    if f.ndim == 0:
        return np.full_like(E, float(f))
    if f.shape != E.shape:
        raise ValueError(f"f_bin has shape {f.shape}, expected scalar or {E.shape}")
    return f


def roi_column_prefactor(cfg: ReshapingConfig) -> float:
    """Column prefactor K [GeV/cm^2] for this config (see ReshapingConfig.column_model)."""
    if cfg.tau_prefactor_override is not None:
        return float(cfg.tau_prefactor_override)
    model = getattr(cfg, "column_model", "cospatial")
    dc = getattr(cfg, "density_constant", "standard")
    if model in ("cospatial", "cospatial_unweighted"):
        return roi_tau_prefactor(cfg.l_grid, cfg.b_grid, column="cospatial",
                                 power=float(getattr(cfg, "roi_emissivity_power", 2.0)),
                                 weighting="solid_angle" if model == "cospatial" else "uniform",
                                 density_constant=dc)
    if model == "full_v1":
        return roi_tau_prefactor(cfg.l_grid, cfg.b_grid, column="full", power=2.0, density_constant=dc)
    raise ValueError(
        f"column_model must be 'cospatial', 'cospatial_unweighted' or 'full_v1', got {model!r}")


def compute_tau_spectrum(cfg: ReshapingConfig, *, arm: str = "attenuation") -> np.ndarray:
    """Optical depth for the requested ARM.  See _tau_closed_form for why the
    two arms must not share a definition."""
    if getattr(cfg, "sigma_model", "linear_grid") == "closed_form":
        return _tau_closed_form(cfg, arm=arm)
    return _compute_tau_spectrum_linear_grid(cfg)


def _tau_closed_form(cfg: ReshapingConfig, *, arm: str) -> np.ndarray:
    """tau(E) from the closed-form cross sections, with ARM-DEPENDENT sigma.

    attenuation : sigma = REMOVAL cross section, integrated from
                  u_min = min(f/(1-f), r*x_roi) to u_max = 2r. A photon counts
                  as removed when it leaves its energy bin OR leaves the ROI.

    reshaping   : sigma = FULL ELASTIC cross section, u_min = 0. The kernel K
                  does the removal bookkeeping in this arm -- it returns a
                  near-forward-scattered photon to its own energy bin and
                  applies the ROI recovery weight. Using the removal sigma here
                  would count the same loss twice, once in tau and again in K.

    This is a real physical distinction between the arms, not a convention, so
    it is exposed through the `arm` argument rather than silently folded into
    sigma_tot.
    """
    from core.sigma_closed_form import sigma_removal_cm2

    E_bins = np.asarray(cfg.E_bins, dtype=float)
    if arm not in ("attenuation", "reshaping"):
        raise ValueError(f"arm must be 'attenuation' or 'reshaping', got {arm!r}")

    kwargs = dict(c_s=cfg.c_s, c_p=cfg.c_p, c_phi=cfg.c_phi,
                  f_bin=resolve_f_bin(cfg.f_bin, E_bins))
    if arm == "reshaping":
        # full elastic: integrate the whole angular range
        sigma = sigma_removal_cm2(cfg.operator, cfg.m_chi, E_bins, cfg.Lambda,
                                  u_min=np.zeros_like(E_bins), **kwargs)
    else:
        x_roi = getattr(cfg, "x_roi", None)
        if getattr(cfg, "roi_recovery_model", "cone") == "template":
            # Energy migration (exact step at the bin edge) PLUS angular escape
            # weighted by the computed w(theta). A hard theta_ROI cut cannot
            # represent the latter: the template w is already 0.90 by 5 deg.
            from core.sigma_closed_form import sigma_removal_smooth_w_cm2
            from core.roi_recovery import halo_recovery_callable
            sigma = sigma_removal_smooth_w_cm2(
                cfg.operator, cfg.m_chi, E_bins, cfg.Lambda,
                halo_recovery_callable(getattr(cfg, "roi_emissivity_power", 2.0)), **kwargs)
        else:
            # Per bin, a closed removal channel (u_min >= u_max, i.e. even a
            # full backscatter shifts the photon by less than the removal
            # criterion) means sigma = 0. That is the physical answer for that
            # bin, not a configuration error. With x_roi=None this is energy
            # migration alone, i.e. w == 1 -- the correct IGRB treatment, where
            # an isotropic source against an isotropic scatterer has no
            # boundary to be deflected across.
            sigma = sigma_removal_cm2(cfg.operator, cfg.m_chi, E_bins,
                                      cfg.Lambda, x_roi=x_roi,
                                      closed_channel="zero", **kwargs)

    K = roi_column_prefactor(cfg)
    return np.asarray((K / cfg.m_chi) * sigma, dtype=float)


def removal_support_limit(cfg: ReshapingConfig, *, arm: str = "attenuation",
                          m_lo: float = 1e-6, m_hi: float = 1e8,
                          rtol: float = 1e-9) -> float | None:
    """Largest m_chi at which this arm removes anything at all, or None.

    Returns None when the arm's cross section is non-zero right up to ``m_hi``,
    which is the normal case: with angular escape in play (the halo arm) a photon
    can always be deflected out of the ROI, however small the energy shift, so
    nothing ever closes and there is nothing to clip.

    It returns a finite mass only where the removal cross section vanishes
    IDENTICALLY above it -- every retained bin, every Lambda. That happens when
    energy migration is the only channel and even a full backscatter leaves the
    photon inside its bin, u_E >= u_max = 2*omega/m_chi. Above that mass tau is
    exactly zero, the model is the unattenuated one at every Lambda, and a
    contour drawn there is not a weak constraint but no constraint.

    This is the physical condition, not a configuration string: it is read off
    the cross section the arm actually uses, so a dataset that loses angular
    escape by some other route is handled without a special case, and the halo
    arm is left alone by construction rather than by exemption.

    tau is evaluated at Lambda = 1. Whether tau is zero cannot depend on Lambda:
    tau scales as Lambda^(-p) with p = 4 or 6, which never changes a zero into a
    non-zero. Bisection is valid because the support is an interval from below --
    u_max = 2*omega/m_chi falls monotonically with mass while u_E is fixed, and
    the angular term r*x_roi falls with it, so once a bin closes it stays closed.
    """
    def has_removal(m):
        t = compute_tau_spectrum(_dc_replace(cfg, m_chi=float(m), Lambda=1.0), arm=arm)
        return bool(np.any(np.asarray(t, dtype=float) > 0.0))

    if has_removal(m_hi):
        return None
    if not has_removal(m_lo):
        return float(m_lo)
    lo, hi = float(m_lo), float(m_hi)
    while np.log(hi / lo) > rtol:
        mid = np.sqrt(lo * hi)
        if has_removal(mid):
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def clip_boundary_to_removal_support(boundary: np.ndarray, cfg: ReshapingConfig, *,
                                     arm: str = "attenuation") -> tuple[np.ndarray, float | None]:
    """Drop boundary points above the mass where this arm's removal vanishes.

    Returns (clipped boundary, the limiting mass or None). A no-op wherever the
    cross section never vanishes.
    """
    b = np.asarray(boundary, dtype=float)
    if b.size == 0:
        return b, None
    limit = removal_support_limit(cfg, arm=arm)
    if limit is None:
        return b, None
    return b[b[:, 0] <= limit], limit


def _compute_tau_spectrum_linear_grid(cfg: ReshapingConfig) -> np.ndarray:
    """
    Emissivity-weighted mean optical depth tau(E) for the given config.

    Delegates to `compute_tau_bar_spectrum_eft` from attenuation_eft.py,
    which uses the cached ROI prefactor K = sum(J1*J2)/sum(J2) and:

        tau_bar(E) = K * sigma_tot(E) / m_chi

    For the Higgs-portal operator, sigma_tot is computed from the
    UV-complete amplitude rather than the EFT expressions.

    Returns
    -------
    tau : (nE,)   dimensionless, non-negative
    """
    E_bins = cfg.E_bins

    if cfg.operator == "higgs_portal":
        # Compute sigma_tot from the Higgs-portal dσ/dΩ
        cos_theta_vals = np.linspace(-1.0, cfg.cos_theta_max, cfg.n_theta)
        theta_vals = np.arccos(cos_theta_vals)
        E2 = E_bins[:, None]
        th2 = theta_vals[None, :]
        dsig = get_flat_weak_cross_sections(
            cfg.m_chi, cfg.y_eff, th2, E2,
            frame="lab", in_SI=False, which="full",
        ) * FB_TO_CM2
        dsig = np.where(np.isfinite(dsig) & (dsig >= 0.0), dsig, 0.0)
        sigma_tot = 2.0 * np.pi * np.trapezoid(dsig, cos_theta_vals, axis=1)

        K = roi_column_prefactor(cfg)
        tau = (K / cfg.m_chi) * sigma_tot

    else:
        tau = compute_tau_bar_spectrum_eft(
            E_bins,
            cfg.m_chi,
            cfg.Lambda,
            cfg.l_grid,
            cfg.b_grid,
            dm_type=cfg.dm_type,
            operator=cfg.operator,
            c_s=cfg.c_s,
            c_p=cfg.c_p,
            c_phi=cfg.c_phi,
            majorana=cfg.majorana,
            K_override=roi_column_prefactor(cfg),
        )

    return np.asarray(tau, dtype=float)


# ---------------------------------------------------------------------------
# Redistribution kernel
# ---------------------------------------------------------------------------

def _dsigma_callable(cfg):
    """dsigma/dOmega [cm^2/sr] as a function of (E, theta), for this config."""
    def f(E, theta):
        if cfg.operator == "higgs_portal":
            d = get_flat_weak_cross_sections(
                cfg.m_chi, cfg.y_eff, theta, E,
                frame="lab", in_SI=False, which="full",
            )
        elif cfg.dm_type == "fermionic":
            d = dsigma_dOmega_fermionic(
                cfg.m_chi, theta, E, cfg.c_s, cfg.c_p, cfg.Lambda,
                operator=cfg.operator, majorana=cfg.majorana,
            )
        elif cfg.dm_type == "scalar":
            d = dsigma_dOmega_scalar(cfg.m_chi, theta, E, cfg.c_phi, cfg.Lambda)
        else:
            raise ValueError(f"Unknown dm_type: {cfg.dm_type!r}")
        return np.asarray(d, dtype=float) * FB_TO_CM2
    return f


def _recovery_callable(cfg):
    """w(theta_deg) for the kernel numerator, or None for unity."""
    if not cfg.apply_roi_weight:
        return None
    model = getattr(cfg, "roi_recovery_model", "cone")
    if model == "unity":
        return None                      # unity weights; see ReshapingConfig
    if model == "template":
        from core.roi_recovery import halo_recovery_callable
        return halo_recovery_callable(getattr(cfg, "roi_emissivity_power", 2.0))
    if model == "cone":
        if cfg.roi_half_angle_deg is None:
            return None
        # roi_recovery_fraction takes cos(theta), not degrees.
        return lambda th_deg: roi_recovery_fraction(
            np.cos(np.deg2rad(th_deg)), cfg.roi_half_angle_deg)
    raise ValueError("roi_recovery_model must be 'cone', 'template' or "
                     f"'unity', got {model!r}")


def _build_kernel_exact_u(cfg: ReshapingConfig) -> np.ndarray:
    """Kernel on exact per-bin u-intervals. See ReshapingConfig.kernel_nodes."""
    from core.kinematics import build_redistribution_matrix_exact
    return build_redistribution_matrix_exact(
        cfg.E_bins, cfg.m_chi, _dsigma_callable(cfg),
        w_fn=_recovery_callable(cfg),
    )


def build_kernel(
    cfg: ReshapingConfig,
    cos_theta_vals: np.ndarray | None = None,
    dsig: np.ndarray | None = None,
    sigma_tot: np.ndarray | None = None,
) -> np.ndarray:
    """
    Build the (nE, nE) redistribution kernel K for this config.

    Parameters
    ----------
    cfg : ReshapingConfig
    cos_theta_vals : (nTh,) optional
        Pre-computed integration nodes. If None, calls build_dsigma_grid.
    dsig : (nE, nTh) optional
        Pre-computed dσ/dΩ [cm^2/sr]. If None, calls build_dsigma_grid.
    sigma_tot : (nE,) optional
        Pre-computed total cross section [cm^2]. If None, computed internally.

    Returns
    -------
    K : (nE, nE)   redistribution matrix (upper-triangular, column-sum ≤ 1)
    """
    if getattr(cfg, "kernel_nodes", "linear_cos") == "exact_u":
        return _build_kernel_exact_u(cfg)

    if cos_theta_vals is None or dsig is None:
        cos_theta_vals, dsig, sigma_tot = build_dsigma_grid(cfg)

    # ROI recovery fraction (optional)
    if cfg.apply_roi_weight and cfg.roi_half_angle_deg is not None:
        w_roi = roi_recovery_fraction(cos_theta_vals, cfg.roi_half_angle_deg)
    else:
        w_roi = None

    K = build_redistribution_matrix(
        cfg.E_bins,
        cos_theta_vals,
        dsig,
        cfg.m_chi,
        sigma_tot=sigma_tot,
        in_roi_weight=w_roi,
    )
    return K


def energy_flux_transfer_matrix(
    K_photon: np.ndarray,
    E_bins: np.ndarray,
) -> np.ndarray:
    """
    Convert a photon-number redistribution kernel into an energy-flux kernel.

    K_photon[i,j] is a probability for photons injected in bin j to be observed
    in bin i. Totani's plotted halo spectrum is treated here as an energy-flux
    per logarithmic bin, approximately E^2 dN/dE.  A photon moved from E_j to
    E_i contributes less energy flux by E_i/E_j, so the energy-flux transfer is

        K_energy[i,j] = (E_i / E_j) K_photon[i,j].

    For non-log-spaced data or a different spectral convention, replace this
    with a bin-integrated number-flux transfer.
    """
    K_photon = np.asarray(K_photon, dtype=float)
    E_bins = np.asarray(E_bins, dtype=float)
    return K_photon * (E_bins[:, None] / E_bins[None, :])


def apply_single_scatter_transfer(
    phi_source: np.ndarray,
    tau: np.ndarray,
    K_photon: np.ndarray,
    E_bins: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Apply zero- and one-scatter transfer to an energy-flux-like spectrum.

    Returns (phi_obs, phi_survival, phi_inscatter), all in the same units as
    phi_source.
    """
    phi_source = np.asarray(phi_source, dtype=float)
    tau = np.asarray(tau, dtype=float)
    K_energy = energy_flux_transfer_matrix(K_photon, E_bins)

    phi_survival = phi_source * np.exp(-tau)
    phi_inscatter = K_energy @ (tau * phi_source * np.exp(-tau))
    return phi_survival + phi_inscatter, phi_survival, phi_inscatter


def apply_extended_source_transfer(
    phi_source_ext: np.ndarray,
    tau_ext: np.ndarray,
    K_photon_ext: np.ndarray,
    E_source: np.ndarray,
    E_obs: np.ndarray,
    *,
    high_energy_min: float | None = None,
) -> dict[str, np.ndarray | float]:
    """
    Transfer on an extended source-energy grid and sample onto observed bins.

    This keeps the single-scatter algebra on one fine log grid, so the result
    does not depend on summing coarse observed-bin centres as if they were
    integration nodes. High-energy in-scatter diagnostics are computed by
    zeroing source-grid bins above ``high_energy_min`` before interpolating
    the in-scatter spectrum back to the observed grid.
    """
    E_source = np.asarray(E_source, dtype=float)
    E_obs = np.asarray(E_obs, dtype=float)
    phi_source_ext = np.asarray(phi_source_ext, dtype=float)
    tau_ext = np.asarray(tau_ext, dtype=float)

    phi_ext, survival_ext, inscatter_ext = apply_single_scatter_transfer(
        phi_source_ext,
        tau_ext,
        K_photon_ext,
        E_source,
    )

    def _interp(values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        return np.interp(E_obs, E_source, values, left=0.0, right=0.0)

    high_inscatter_ext = np.zeros_like(inscatter_ext)
    if high_energy_min is not None:
        high_mask = E_source > float(high_energy_min)
        if np.any(high_mask):
            K_energy_ext = energy_flux_transfer_matrix(K_photon_ext, E_source)
            source_scattered = tau_ext * phi_source_ext * np.exp(-tau_ext)
            source_scattered = np.where(high_mask, source_scattered, 0.0)
            high_inscatter_ext = K_energy_ext @ source_scattered

    obs_inscatter = _interp(inscatter_ext)
    obs_high = _interp(high_inscatter_ext)
    obs_phi = _interp(phi_ext)
    high_fraction = np.divide(
        obs_high,
        obs_inscatter,
        out=np.zeros_like(obs_high),
        where=np.isfinite(obs_inscatter) & (obs_inscatter > 0.0),
    )

    return {
        "phi_obs": obs_phi,
        "phi_survival": _interp(survival_ext),
        "phi_inscatter": obs_inscatter,
        "phi_high_inscatter": obs_high,
        "high_inscatter_fraction": high_fraction,
        "phi_ext": phi_ext,
        "phi_survival_ext": survival_ext,
        "phi_inscatter_ext": inscatter_ext,
        "phi_high_inscatter_ext": high_inscatter_ext,
    }


def _config_for_component(
    base_cfg: ReshapingConfig,
    component: PhotonTransferComponent,
) -> ReshapingConfig:
    """Return a copy of base_cfg with component spectrum/geometry inserted."""
    l_grid = base_cfg.l_grid if component.l_grid is None else component.l_grid
    b_grid = base_cfg.b_grid if component.b_grid is None else component.b_grid
    return ReshapingConfig(
        m_chi=base_cfg.m_chi,
        Lambda=base_cfg.Lambda,
        dm_type=base_cfg.dm_type,
        operator=base_cfg.operator,
        c_s=base_cfg.c_s,
        c_p=base_cfg.c_p,
        c_phi=base_cfg.c_phi,
        majorana=base_cfg.majorana,
        y_eff=base_cfg.y_eff,
        l_grid=np.asarray(l_grid, dtype=float),
        b_grid=np.asarray(b_grid, dtype=float),
        n_theta=base_cfg.n_theta,
        cos_theta_max=base_cfg.cos_theta_max,
        roi_half_angle_deg=base_cfg.roi_half_angle_deg,
        apply_roi_weight=base_cfg.apply_roi_weight,
        E_bins=base_cfg.E_bins,
        phi_0=np.asarray(component.phi_0, dtype=float),
        phi_data=base_cfg.phi_data,
        phi_err=base_cfg.phi_err,
        fit_normalization=base_cfg.fit_normalization,
        max_tau_single_scatter=base_cfg.max_tau_single_scatter,
        require_lambda_gt_mdm=base_cfg.require_lambda_gt_mdm,
    )


def transfer_photon_components(
    base_cfg: ReshapingConfig,
    components: Sequence[PhotonTransferComponent],
    *,
    return_components: bool = False,
) -> np.ndarray | dict:
    """
    Propagate and sum multiple photon source components.

    This is the forward-model scaffold for the more physical calculation where
    photon-DM scattering acts on more than the extracted NFW halo component.
    Each component gets the same particle-physics cross section and energy
    redistribution kernel, but it may use a different optical-depth geometry
    through its own l_grid/b_grid.

    The returned total is:

        Phi_total = sum_a norm_a * Transfer_a[Phi_0,a]

    Notes
    -----
    This function does not by itself load foreground spectra or refit a
    counts-level likelihood. It provides the transfer algebra needed once those
    spectra/geometries are supplied.
    """
    if not components:
        raise ValueError("components must contain at least one PhotonTransferComponent")

    cos_theta_vals, dsig, sigma_tot = build_dsigma_grid(base_cfg)
    K = build_kernel(base_cfg, cos_theta_vals, dsig, sigma_tot)

    total = np.zeros_like(base_cfg.E_bins, dtype=float)
    pieces = []
    tau_values = []

    for component in components:
        comp_cfg = _config_for_component(base_cfg, component)
        if component.tau is None:
            tau = compute_tau_spectrum(comp_cfg, arm="reshaping")
        else:
            tau = np.asarray(component.tau, dtype=float)
            if tau.shape != comp_cfg.E_bins.shape:
                raise ValueError(
                    f"tau for component {component.name!r} has shape {tau.shape}; "
                    f"expected {comp_cfg.E_bins.shape}"
                )
        phi_obs, phi_survival, phi_inscatter = apply_single_scatter_transfer(
            comp_cfg.phi_0,
            tau,
            K,
            comp_cfg.E_bins,
        )
        scale = float(component.normalization)
        total += scale * phi_obs
        tau_values.append(tau)
        pieces.append({
            "name": component.name,
            "normalization": scale,
            "note": component.note,
            "phi_0": comp_cfg.phi_0,
            "phi_obs": scale * phi_obs,
            "phi_survival": scale * phi_survival,
            "phi_inscatter": scale * phi_inscatter,
            "tau": tau,
            "l_grid": comp_cfg.l_grid,
            "b_grid": comp_cfg.b_grid,
        })

    if return_components:
        return {
            "phi_obs": total,
            "components": pieces,
            "tau_components": np.asarray(tau_values, dtype=float),
            "K": K,
            "K_energy_flux": energy_flux_transfer_matrix(K, base_cfg.E_bins),
            "sigma_tot": sigma_tot,
            "cos_theta_vals": cos_theta_vals,
            "dsig": dsig,
        }
    return total


# ---------------------------------------------------------------------------
# Full reshaping calculation
# ---------------------------------------------------------------------------

def halo_component_transfer_spectrum(
    cfg: ReshapingConfig,
    *,
    return_components: bool = False,
) -> np.ndarray | dict:
    """
    Compute the transferred spectrum in the halo-component approximation.

    This applies the scattering transfer only to cfg.phi_0 and compares the
    result to cfg.phi_data. In the Totani scripts cfg.phi_data is usually the
    MCMC-extracted NFW halo template coefficient spectrum, not the total LAT
    sky intensity. Use transfer_photon_components(...) for a multi-component
    forward model.

    Steps:
      1. Build dσ/dΩ grid and sigma_tot(E).
      2. Compute tau(E) via emissivity-weighted ROI average.
      3. Build redistribution kernel K[i,j].
      4. Apply: Phi_obs = survival + in-scatter.

    Parameters
    ----------
    cfg : ReshapingConfig
    return_components : bool
        If True, return a dict with keys:
        'phi_obs', 'phi_survival', 'phi_inscatter', 'tau', 'K', 'sigma_tot'

    Returns
    -------
    phi_obs : (nE,) or dict if return_components=True
    """
    cos_theta_vals, dsig, sigma_tot = build_dsigma_grid(cfg)
    tau = compute_tau_spectrum(cfg, arm="reshaping")
    K = build_kernel(cfg, cos_theta_vals, dsig, sigma_tot)

    phi_obs, phi_survival, phi_inscatter = apply_single_scatter_transfer(
        cfg.phi_0,
        tau,
        K,
        cfg.E_bins,
    )

    if return_components:
        return {
            "phi_obs": phi_obs,
            "phi_survival": phi_survival,
            "phi_inscatter": phi_inscatter,
            "tau": tau,
            "K": K,
            "K_energy_flux": energy_flux_transfer_matrix(K, cfg.E_bins),
            "sigma_tot": sigma_tot,
            "cos_theta_vals": cos_theta_vals,
            "dsig": dsig,
        }
    return phi_obs


def reshaped_halo_spectrum(
    cfg: ReshapingConfig,
    *,
    return_components: bool = False,
) -> np.ndarray | dict:
    """
    Backward-compatible alias for halo_component_transfer_spectrum.

    The old name is retained because several plotting/scan scripts import it,
    but the calculation is specifically a halo-component transfer
    approximation when cfg.phi_0/cfg.phi_data are the extracted NFW spectrum.
    """
    return halo_component_transfer_spectrum(cfg, return_components=return_components)


def best_fit_normalization(
    model_shape: np.ndarray,
    data: np.ndarray,
    err: np.ndarray,
    mask: np.ndarray,
) -> float:
    """Analytic weighted least-squares normalization for data ~= A * model."""
    model_shape = np.asarray(model_shape, dtype=float)
    data = np.asarray(data, dtype=float)
    err = np.asarray(err, dtype=float)
    mask = np.asarray(mask, dtype=bool)

    denom = np.sum((model_shape[mask] / err[mask])**2)
    if denom <= 0.0 or not np.isfinite(denom):
        return np.nan
    numer = np.sum(data[mask] * model_shape[mask] / err[mask]**2)
    return float(numer / denom)


def _tau_is_valid_for_single_scatter(cfg: ReshapingConfig, tau: np.ndarray) -> bool:
    if cfg.require_lambda_gt_mdm and cfg.operator != "higgs_portal" and cfg.Lambda <= cfg.m_chi:
        return False
    if cfg.max_tau_single_scatter is None or cfg.max_tau_single_scatter < 0.0:
        return True
    tau_max = float(np.nanmax(np.asarray(tau, dtype=float)))
    return np.isfinite(tau_max) and tau_max <= float(cfg.max_tau_single_scatter)


def _tau_is_valid_for_attenuation(cfg: ReshapingConfig, tau: np.ndarray) -> bool:
    """Validity guard for raw attenuation, which does not use a one-scatter expansion."""
    if cfg.require_lambda_gt_mdm and cfg.operator != "higgs_portal" and cfg.Lambda <= cfg.m_chi:
        return False
    tau = np.asarray(tau, dtype=float)
    return bool(np.all(np.isfinite(tau)) and np.all(tau >= 0.0))


# ---------------------------------------------------------------------------
# Chi-squared
# ---------------------------------------------------------------------------

def chi2_reshaping(
    cfg: ReshapingConfig,
    *,
    positive_bins_only: bool = True,
) -> float:
    """
    Chi-squared between the reshaped model spectrum and Totani data.

        chi2 = sum_i [(Phi_obs_i - Phi_data_i)^2 / sigma_i^2]

    where the sum runs over bins with phi_data > 0 if positive_bins_only=True
    (matches the convention in attenuation_eft.compute_chi2).

    Parameters
    ----------
    cfg : ReshapingConfig
    positive_bins_only : bool
        Skip bins where cfg.phi_data <= 0 (avoids fitting noise-dominated bins).

    Returns
    -------
    chi2 : float
    """
    result = reshaped_halo_spectrum(cfg, return_components=True)
    phi_obs = result["phi_obs"]
    tau = result["tau"]
    if not _tau_is_valid_for_single_scatter(cfg, tau):
        return np.nan

    mask = cfg.phi_data > 0.0 if positive_bins_only else np.ones(len(cfg.E_bins), dtype=bool)
    norm = best_fit_normalization(phi_obs, cfg.phi_data, cfg.phi_err, mask) if cfg.fit_normalization else 1.0
    if not np.isfinite(norm):
        # The analytic profile is degenerate: the attenuated model has
        # underflowed, so no A fits the data. That is not "no information" --
        # it is the most strongly excluded corner of the plane. Falling back to
        # A=1 keeps chi2 large and FINITE there. Returning NaN instead used to
        # punch a hole through every downstream consumer: the sensitivity-map
        # heatmap rendered it as blank (masked) rather than saturated, and it
        # poisoned the contour extractor's grid minimum.
        norm = 1.0
    residuals = (norm * phi_obs[mask] - cfg.phi_data[mask]) / cfg.phi_err[mask]
    return float(np.sum(residuals**2))


def chi2_attenuation_only(cfg: ReshapingConfig) -> float:
    """
    Reference chi-squared using simple attenuation (no redistribution).

    Useful for quantifying how much the redistribution term changes the fit.
    """
    tau = compute_tau_spectrum(cfg, arm="attenuation")
    if not _tau_is_valid_for_attenuation(cfg, tau):
        return np.nan
    phi_att = cfg.phi_0 * np.exp(-tau)
    mask = cfg.phi_data > 0.0
    norm = best_fit_normalization(phi_att, cfg.phi_data, cfg.phi_err, mask) if cfg.fit_normalization else 1.0
    if not np.isfinite(norm):
        # The analytic profile is degenerate: the attenuated model has
        # underflowed, so no A fits the data. That is not "no information" --
        # it is the most strongly excluded corner of the plane. Falling back to
        # A=1 keeps chi2 large and FINITE there. Returning NaN instead used to
        # punch a hole through every downstream consumer: the sensitivity-map
        # heatmap rendered it as blank (masked) rather than saturated, and it
        # poisoned the contour extractor's grid minimum.
        norm = 1.0
    residuals = (norm * phi_att[mask] - cfg.phi_data[mask]) / cfg.phi_err[mask]
    return float(np.sum(residuals**2))


def fitted_norm_reshaping(cfg: ReshapingConfig, *, positive_bins_only: bool = True) -> float:
    """Best-fit intrinsic normalization for the reshaped template."""
    result = reshaped_halo_spectrum(cfg, return_components=True)
    if not _tau_is_valid_for_single_scatter(cfg, result["tau"]):
        return np.nan
    mask = cfg.phi_data > 0.0 if positive_bins_only else np.ones(len(cfg.E_bins), dtype=bool)
    return best_fit_normalization(result["phi_obs"], cfg.phi_data, cfg.phi_err, mask)


def fitted_norm_attenuation_only(cfg: ReshapingConfig) -> float:
    """Best-fit intrinsic normalization for the attenuation-only template."""
    tau = compute_tau_spectrum(cfg, arm="attenuation")
    if not _tau_is_valid_for_attenuation(cfg, tau):
        return np.nan
    mask = cfg.phi_data > 0.0
    return best_fit_normalization(cfg.phi_0 * np.exp(-tau), cfg.phi_data, cfg.phi_err, mask)


# ---------------------------------------------------------------------------
# 2D parameter scan
# ---------------------------------------------------------------------------

def scan_reshaping_chi2(
    m_chi_arr: np.ndarray,
    Lambda_arr: np.ndarray,
    *,
    dm_type: str = "fermionic",
    operator: str = "dipole_magnetic",
    c_s: float = 1.0,
    c_p: float = 0.0,
    c_phi: float = 1.0,
    majorana: bool = False,
    E_bins: np.ndarray | None = None,
    phi_0: np.ndarray | None = None,
    phi_data: np.ndarray | None = None,
    phi_err: np.ndarray | None = None,
    l_grid: np.ndarray | None = None,
    b_grid: np.ndarray | None = None,
    n_theta: int = _N_THETA_DEFAULT,
    apply_roi_weight: bool = True,
    roi_half_angle_deg: float | None = 60.0,
    also_compute_attenuation: bool = True,
    fit_normalization: bool = True,
    max_tau_single_scatter: float | None = 0.3,
    require_lambda_gt_mdm: bool = True,
    tau_prefactor_override: float | None = None,
    kernel_nodes: str = "linear_cos",
    roi_recovery_model: str = "cone",
    roi_emissivity_power: float = 2.0,
    column_model: str = "cospatial",
    sigma_model: str = "linear_grid",
    x_roi: float | None = None,
    f_bin: float | np.ndarray | None = None,
    verbose: bool = True,
    density_constant: str = "standard",
) -> dict:
    """
    Scan (m_chi, Lambda) and compute chi^2 under both reshaping and
    simple attenuation models.

    The scan is structured identically to `chi2_grid_scan_eft` in
    attenuation_eft.py, making results directly comparable.

    Parameters
    ----------
    m_chi_arr : (nM,)
    Lambda_arr : (nL,)
    dm_type, operator, c_s, c_p, c_phi, majorana : operator specification
    E_bins, phi_0, phi_data, phi_err : energy axis / source / data
    l_grid, b_grid : ROI grids for emissivity weighting
    n_theta : angular integration resolution
    apply_roi_weight : apply geometric ROI recovery fraction to kernel
    roi_half_angle_deg : ROI half-angle for recovery fraction (if apply_roi_weight)
    also_compute_attenuation : also run the simple attenuation chi2 for comparison
    verbose : print progress
    density_constant : Msun kpc^-3 to GeV cm^-3 constant of the column ("standard"
        or "v1", see ReshapingConfig.density_constant)

    Returns
    -------
    result : dict with keys:
        'm_chi_arr', 'Lambda_arr',
        'chi2_reshaping'     : (nM, nL)
        'chi2_attenuation'   : (nM, nL)  (if also_compute_attenuation)
        'tau_grid'           : (nM, nL, nE)  optical depths
        'norm_reshaping'     : (nM, nL) best-fit intrinsic normalization
        'norm_attenuation'   : (nM, nL) best-fit intrinsic normalization
        'delta_chi2'         : chi2_reshaping - chi2_attenuation  (nM, nL)
    """
    m_chi_arr = np.asarray(m_chi_arr, dtype=float)
    Lambda_arr = np.asarray(Lambda_arr, dtype=float)
    nM = len(m_chi_arr)
    nL = len(Lambda_arr)

    # Resolved only if a caller omitted them; see core.attenuation_eft.
    if E_bins is None or phi_0 is None or phi_data is None or phi_err is None:
        from core.attenuation_eft import totani_arrays
        _dE, _dphi, _dsig = totani_arrays()
    _E = _dE if E_bins is None else np.asarray(E_bins, dtype=float)
    _phi0 = _dphi if phi_0 is None else np.asarray(phi_0, dtype=float)
    _phi_data = _dphi if phi_data is None else np.asarray(phi_data, dtype=float)
    _phi_err = _dsig if phi_err is None else np.asarray(phi_err, dtype=float)
    _l = np.linspace(-60.0, 60.0, 15) if l_grid is None else np.asarray(l_grid, dtype=float)
    _b = (np.concatenate([np.linspace(-60, -10, 8), np.linspace(10, 60, 8)])
          if b_grid is None else np.asarray(b_grid, dtype=float))

    # Resolved once, from the energy axis actually being fitted, so every
    # (m_chi, Lambda) cell of one scan shares one bin geometry.
    _f_bin_resolved = resolve_f_bin(f_bin, _E)

    nE = len(_E)
    chi2_r = np.full((nM, nL), np.nan, dtype=float)
    chi2_a = np.full((nM, nL), np.nan, dtype=float)
    norm_r = np.full((nM, nL), np.nan, dtype=float)
    norm_a = np.full((nM, nL), np.nan, dtype=float)
    tau_grid = np.full((nM, nL, nE), np.nan, dtype=float)

    n_total = nM * nL
    n_done = 0

    for i, m_chi in enumerate(m_chi_arr):
        for j, Lambda in enumerate(Lambda_arr):

            cfg = ReshapingConfig(
                m_chi=float(m_chi),
                Lambda=float(Lambda),
                dm_type=dm_type,
                operator=operator,
                c_s=c_s,
                c_p=c_p,
                c_phi=c_phi,
                majorana=majorana,
                l_grid=_l,
                b_grid=_b,
                n_theta=n_theta,
                apply_roi_weight=apply_roi_weight,
                roi_half_angle_deg=roi_half_angle_deg,
                E_bins=_E,
                phi_0=_phi0,
                phi_data=_phi_data,
                phi_err=_phi_err,
                fit_normalization=fit_normalization,
                max_tau_single_scatter=max_tau_single_scatter,
                require_lambda_gt_mdm=require_lambda_gt_mdm,
                tau_prefactor_override=tau_prefactor_override,
                kernel_nodes=kernel_nodes,
                roi_recovery_model=roi_recovery_model,
                roi_emissivity_power=roi_emissivity_power,
                column_model=column_model,
                density_constant=density_constant,
                sigma_model=sigma_model,
                x_roi=x_roi,
                f_bin=_f_bin_resolved,
            )

            tau = compute_tau_spectrum(cfg, arm="reshaping")
            tau_grid[i, j] = tau

            if also_compute_attenuation and _tau_is_valid_for_attenuation(cfg, tau):
                chi2_a[i, j] = chi2_attenuation_only(cfg)
                norm_a[i, j] = fitted_norm_attenuation_only(cfg)

            if _tau_is_valid_for_single_scatter(cfg, tau):
                chi2_r[i, j] = chi2_reshaping(cfg)
                norm_r[i, j] = fitted_norm_reshaping(cfg)

            n_done += 1
            if verbose and (n_done % max(1, n_total // 20) == 0):
                pct = 100.0 * n_done / n_total
                print(f"  scan progress: {pct:.0f}%  "
                      f"(m_chi={m_chi:.2e}, Lambda={Lambda:.2e}, "
                      f"chi2_r={chi2_r[i,j]:.3f})")

    result = {
        "m_chi_arr": m_chi_arr,
        "Lambda_arr": Lambda_arr,
        "chi2_reshaping": chi2_r,
        "chi2_attenuation": chi2_a,
        "norm_reshaping": norm_r,
        "norm_attenuation": norm_a,
        "tau_grid": tau_grid,
        "delta_chi2": chi2_r - chi2_a,
        "operator": operator,
        "dm_type": dm_type,
        "c_s": c_s,
        "c_p": c_p,
        "c_phi": c_phi,
        "majorana": majorana,
        "fit_normalization": fit_normalization,
        "max_tau_single_scatter": -1.0 if max_tau_single_scatter is None else max_tau_single_scatter,
        "require_lambda_gt_mdm": require_lambda_gt_mdm,
        "kernel_nodes": kernel_nodes,
        "roi_recovery_model": roi_recovery_model,
        "roi_emissivity_power": roi_emissivity_power,
        "column_model": column_model,
        "density_constant": density_constant,
        "sigma_model": sigma_model,
        "f_bin": _f_bin_resolved,
        "f_bin_mode": "derived" if f_bin is None else "override",
    }
    return result


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def save_reshaping_scan(result: dict, path: str | Path) -> Path:
    """
    Save a scan result dict to a compressed .npz file.

    All ndarray values are stored as float32 to minimise disk usage.
    String / scalar metadata are preserved.

    Parameters
    ----------
    result : dict   output of scan_reshaping_chi2
    path : str or Path   output file path (will add .npz if missing)

    Returns
    -------
    path : Path   resolved output path
    """
    path = Path(path)
    if path.suffix != ".npz":
        path = path.with_suffix(".npz")
    path.parent.mkdir(parents=True, exist_ok=True)

    arrays = {}
    for k, v in result.items():
        if isinstance(v, np.ndarray):
            arrays[k] = v.astype(np.float32)
        elif isinstance(v, (int, float, bool, str)):
            arrays[k] = np.array(v)
        else:
            # Convert iterables
            try:
                arrays[k] = np.array(v)
            except Exception:
                pass  # skip non-serialisable metadata

    np.savez_compressed(str(path), **arrays)
    return path


def load_reshaping_scan(path: str | Path) -> dict:
    """
    Load a scan result previously saved by save_reshaping_scan.

    Arrays are returned as float64. Scalar metadata is unwrapped from
    0-d arrays.

    Parameters
    ----------
    path : str or Path

    Returns
    -------
    result : dict
    """
    data = np.load(str(path), allow_pickle=False)
    result = {}
    for k in data.files:
        arr = data[k]
        if arr.ndim == 0:
            result[k] = arr.item()
        else:
            result[k] = arr.astype(float) if np.issubdtype(arr.dtype, np.floating) else arr
    return result


# ---------------------------------------------------------------------------
# Diagnostics: kinematic validity
# ---------------------------------------------------------------------------

def print_kinematics_summary(cfg: ReshapingConfig) -> None:
    """
    Print a summary of the scattering kinematics for this configuration:
    maximum energy loss per bin, E'/E at theta=pi, and tau values.
    Useful as a sanity check before running a scan.
    """
    from core.kinematics import max_energy_loss_fraction

    tau = compute_tau_spectrum(cfg, arm="reshaping")
    delta_max = max_energy_loss_fraction(cfg.E_bins, cfg.m_chi)

    print(f"\n{'='*60}")
    print(f"Kinematics summary: {cfg.operator}, m_chi={cfg.m_chi:.2e} GeV, "
          f"Lambda={cfg.Lambda:.2e} GeV")
    print(f"{'='*60}")
    print(f"{'E [GeV]':>10}  {'tau':>10}  {'Delta_max/E':>12}  {'E_min [GeV]':>12}")
    print(f"{'-'*50}")
    for k in range(len(cfg.E_bins)):
        E_min = cfg.E_bins[k] * (1.0 - delta_max[k])
        print(f"{cfg.E_bins[k]:10.2f}  {tau[k]:10.2e}  {delta_max[k]:12.4f}  {E_min:12.2f}")
    print()
