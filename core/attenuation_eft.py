import numpy as np
from scipy import integrate
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from scipy.interpolate import interp1d
from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core.eft_validity import (
    eft_kinematic_lambda_curve as _shared_eft_kinematic_lambda_curve,
    unitarity_lambda_curve as _shared_unitarity_lambda_curve,
)
# Canonical lab-frame kinematics live in cross_sections.py; imported rather
# than duplicated here.
from core.cross_sections import (
    get_s_lab_DMrest,
    get_t_lab_DMrest,
    lab_recoil_ratio,
)
from helpers.trinity_plotting import current_savefig_kwargs, set_plot_style

if not hasattr(np, "trapezoid"):
    np.trapezoid = np.trapz

# =============================================================================
# CONSTANTS & NFW PARAMETERS (Totani / Via Lactea II)
# =============================================================================

# NFW parameters from Totani (Via Lactea II)
rho_s_tot   = 8.1e6          # M_sun / kpc^3  — Totani scale density
r_s_tot     = 21.0           # kpc             — Totani scale radius
r_sun       = 8.0            # kpc             — Sun–GC distance (Totani uses 8 kpc)
r_vir       = 402.0          # kpc             — virial radius

# Conversion factors (core/units.py): Msun kpc^-3 to GeV cm^-3 from CODATA/IAU
# constants, and the v1 constant for reproducing the published grids
# (density_constant="v1").
from core.units import (  # noqa: E402
    DEFAULT_DENSITY_CONSTANT,
    DENSITY_CONSTANTS,
    KPC_TO_CM,
    MSUN_KPC3_TO_GEV_CM3,
    MSUN_KPC3_TO_GEV_CM3_V1,
)

rho_s_GeV = rho_s_tot * MSUN_KPC3_TO_GEV_CM3        # GeV/cm^3
rho_s_GeV_v1 = rho_s_tot * MSUN_KPC3_TO_GEV_CM3_V1  # GeV/cm^3, v1 constant
r_s_cm    = r_s_tot   * KPC_TO_CM               # cm
r_sun_cm  = r_sun     * KPC_TO_CM               # cm
r_vir_cm  = r_vir     * KPC_TO_CM               # cm

# ---------------------------------------------------------------------------
# Totani energy bins and halo spectrum — loaded from MCMC posteriors
# (Totani_paper_check/mcmc/mcmc_results_fig6, NFW-rho^2, disk excluded)
#
# These replace the previous hand-digitised read-offs from Totani Fig. 8,
# which had incorrect bin centres (29.5 GeV instead of 20.757 GeV for the
# peak bin) and coarse flux values. The MCMC posteriors are the ground truth.
#
# E_BINS_GEV  : 13 bin centres from Ectr_mev stored in mcmc_results_k*.npz
# PHI_TOTANI  : f_nfw_p50 * iso_target_e2  [MeV cm^-2 s^-1 sr^-1]
# SIGMA_TOTANI: 0.5*(f_p84 - f_p16) * iso_target_e2  (symmetric 1-sigma)
#
# Peak bin: k=5, E=20.757 GeV, phi=3.360e-5, SNR=14.14
# ---------------------------------------------------------------------------

def _load_totani_mcmc_arrays(mcmc_dir=None):
    """Load E_bins, phi, sigma from MCMC posteriors. Falls back to legacy
    hard-coded values if the mcmc directory cannot be found.

    Parameters
    ----------
    mcmc_dir : Path or str, optional
        Directory containing mcmc_results_k*.npz files.  If None, the default
        rho2 MCMC path is used (with legacy fallback).
    """
    import sys
    import os
    if mcmc_dir is None:
        # Environment override: lets tests / other machines point at (possibly
        # synthetic) posteriors without editing this file.
        mcmc_dir = os.environ.get("TOTANI_MCMC_DIR") or None
    if mcmc_dir is not None:
        _pc_dir = Path(mcmc_dir)
    else:
        _ts_dir = Path(__file__).resolve().parent.parent
        _mcmc_base = _ts_dir.parent / "Totani_paper_check" / "mcmc"
        _candidates = [
            _mcmc_base / "mcmc_results_fig6",
            _mcmc_base / "mcmc_results_fig6_10deg",
            _mcmc_base / "global_fit_results_fig6",
            _mcmc_base / "global_fit_results_fig5",
        ]
        _pc_dir = next(
            (p for p in _candidates if p.exists() and any(p.glob("mcmc_results_k*.npz"))),
            _candidates[0],
        )
    if not _pc_dir.exists() or not any(_pc_dir.glob("mcmc_results_k*.npz")):
        # Fail loudly rather than silently returning legacy hard-coded arrays
        # with KNOWN-WRONG bin centres (29.5 vs 20.757 GeV for the peak bin).
        # A misconfigured run must not silently produce wrong physics.
        raise FileNotFoundError(
            f"Totani MCMC results not found at {_pc_dir} "
            "(expected mcmc_results_k*.npz). Run the Totani_paper_check pipeline "
            "to generate them, or pass an explicit mcmc_dir. The legacy hard-coded "
            "fallback was removed because its bin centres were incorrect."
        )

    iso_e2 = 1e-4   # MeV cm^-2 s^-1 sr^-1 (default; overwritten per bin)
    nE = 13
    E_mev  = np.full(nE, np.nan)
    f_p50  = np.full(nE, np.nan)
    f_p16  = np.full(nE, np.nan)
    f_p84  = np.full(nE, np.nan)
    iso_arr = np.full(nE, iso_e2)

    for k in range(nE):
        npz_path = _pc_dir / f"mcmc_results_k{k:02d}.npz"
        if not npz_path.exists():
            continue
        npz = np.load(npz_path, allow_pickle=True)
        if "Ectr_mev" in npz.files:
            E_mev[k] = float(npz["Ectr_mev"])
        if "iso_target_e2" in npz.files:
            v = float(np.atleast_1d(npz["iso_target_e2"]).flat[0])
            if np.isfinite(v) and v > 0:
                iso_arr[k] = v
        labels = [str(x) for x in np.atleast_1d(npz["labels"]).tolist()]
        nfw_idx = next((i for i, l in enumerate(labels) if "nfw" in l.lower()), None)
        if nfw_idx is None:
            continue
        if "f_p50" in npz.files:
            f_p50[k] = float(np.atleast_1d(npz["f_p50"])[nfw_idx])
        if "f_p16" in npz.files:
            f_p16[k] = float(np.atleast_1d(npz["f_p16"])[nfw_idx])
        if "f_p84" in npz.files:
            f_p84[k] = float(np.atleast_1d(npz["f_p84"])[nfw_idx])

    phi   = f_p50 * iso_arr
    sigma = 0.5 * np.abs(f_p84 - f_p16) * iso_arr
    E_GeV = E_mev / 1000.0
    return E_GeV, phi, sigma


# The halo spectrum is loaded LAZILY, not at import time (changed 2026-09-21).
#
# These three arrays are defaults for the standalone fitting scripts; nothing in
# the figure pipeline reads them, because every figure passes its own energy
# axis and fluxes explicitly. Loading them eagerly made importing this module --
# and therefore importing core.spectral_reshaping, and therefore building Figs.
# 3, 4 and 5 -- impossible without the companion paper's per-bin posterior
# chains, which the Zenodo deposit does not carry and the Data Availability
# statement attributes to that work. They are now resolved on first attribute
# access, so a consumer that actually needs them still gets the same arrays and
# the same loud FileNotFoundError if the chains are absent, and one that does
# not need them no longer pays for them.
_TOTANI_ARRAYS = None
_TOTANI_NAMES = ("E_BINS_GEV", "PHI_TOTANI", "SIGMA_TOTANI")


def totani_arrays():
    """(E_BINS_GEV, PHI_TOTANI, SIGMA_TOTANI), loaded once on first use."""
    global _TOTANI_ARRAYS
    if _TOTANI_ARRAYS is None:
        _TOTANI_ARRAYS = _load_totani_mcmc_arrays()
    return _TOTANI_ARRAYS


def __getattr__(name):            # PEP 562
    if name in _TOTANI_NAMES:
        return totani_arrays()[_TOTANI_NAMES.index(name)]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def configure_totani_arrays(mcmc_dir) -> None:
    """Reconfigure the module-level E_BINS_GEV / PHI_TOTANI / SIGMA_TOTANI
    to use data from *mcmc_dir* (must contain mcmc_results_k*.npz files).

    Call this once at the start of any script that selects a non-default
    halo profile, e.g. global_rho2.5 or global_rho1, so that all
    downstream defaults derived from these arrays are consistent.
    """
    global E_BINS_GEV, PHI_TOTANI, SIGMA_TOTANI, _TOTANI_ARRAYS
    _TOTANI_ARRAYS = _load_totani_mcmc_arrays(Path(mcmc_dir))
    # Real module globals, which shadow the lazy __getattr__ above from here on.
    E_BINS_GEV, PHI_TOTANI, SIGMA_TOTANI = _TOTANI_ARRAYS


# Forward-scattering angular cutoff. PHYSICAL, not merely a regulator.
#
# 1 - cos(theta) < 1e-4 corresponds to a deflection of 0.81 deg, comparable to
# the Fermi-LAT PSF (68% containment ~0.8 deg at 1 GeV; Atwood+ 2009). A photon
# scattered inside this cone is not resolved as displaced from its original
# direction, and by the Compton relation it also retains essentially all of its
# energy, so it has not been removed from the measured spectrum in any
# observable sense. sigma_tot below is therefore the cross section for
# OBSERVABLE REMOVAL from the line of sight, not the full elastic cross
# section. See Sec. IV A of the paper.
#
# It originated as a regulator for the gravitational case (t -> 0 Rutherford
# divergence) and was long assumed redundant for the EFT operators, on the
# grounds that dsigma/dOmega ~ (-t)^n with n >= 1 is regular at theta = 0.
# That assumption is FALSE for omega >> m_chi: the Compton kinematics compress
# most of the momentum-transfer range into 1 - cos(theta) <~ m_chi/omega, so
# once m_chi/omega < 1e-4 the cut removes the bulk of the t-integral. Fraction
# of the full elastic sigma_tot retained:
#
#   omega/m_chi     1e2     1e3     1e4     1e5     1e7
#   scalar         1.000   0.999   0.875   0.249   0.003
#   Rayleigh-odd   1.000   1.000   0.938   0.317   0.004
#   dipole         0.990   0.909   0.500   0.091   0.001
#
# Do not raise this to 1.0 without also changing what the paper claims
# sigma_tot means.
COS_THETA_MAX = 1.0 - 1e-4

# Unit conversions
HC2_GEV2_TO_M2 = 3.89379e-32   # 1 GeV^-2 = 3.89379e-32 m^2
GEV2_TO_FB     = 3.89379e11    # 1 GeV^-2 = 3.89379e11 fb
FB_TO_CM2      = 1e-39         # 1 fb = 1e-39 cm^2
ALPHA_EM       = 1.0 / 137.035999084


_ROI_PREFAC_CACHE = {}


OPERATOR_METADATA = {
    "dipole_magnetic": {
        # Real-photon Compton via a dipole coupling is a two-insertion process,
        # so sigma ~ Lambda^-4 (not Lambda^-2, the DM--charged-matter
        # single-insertion scaling).
        "paper_label": r"$O_{\psi\psi F}$",
        "lambda_power": 4,
        "coefficient_power": 1.0,
    },
    "dipole_electric": {
        # Same two-insertion scaling as dipole_magnetic.
        "paper_label": r"$O_{\psi5\psi F}$",
        "lambda_power": 4,
        "coefficient_power": 1.0,
    },
    "charge_radius": {
        "paper_label": r"$O_{\psi\psi \partial F}$",
        "lambda_power": 4,
        "coefficient_power": 0.5,
    },
    "anapole": {
        "paper_label": r"$O_{\chi5\chi \partial F}$",
        "lambda_power": 4,
        "coefficient_power": 0.5,
    },
    "rayleigh_even": {
        "paper_label": r"$O_{\chi\chi FF}$ / $O_{\psi\psi FF}$",
        "lambda_power": 6,
        "coefficient_power": 1.0 / 3.0,
    },
    "rayleigh_odd": {
        "paper_label": r"$O_{\chi5\chi FF}$ / $O_{\psi5\psi FF}$",
        "lambda_power": 6,
        "coefficient_power": 1.0 / 3.0,
    },
    "rayleigh_full": {
        # The combined dim-7 case, c_s and c_p both non-zero. It had NO entry,
        # so _paper_y_axis_values took its early return and handed back bare
        # Lambda: the dim-7 combined panel's axis was labelled as rescaled
        # while performing no rescaling. Invisible at the c = 1 benchmark,
        # since 1^(1/3) = 1, which is why it survived unnoticed. Same powers as
        # rayleigh_even/odd, which it is the incoherent sum of.
        "paper_label": r"$O_{\chi\chi FF} + O_{\chi5\chi FF}$",
        "lambda_power": 6,
        "coefficient_power": 1.0 / 3.0,
    },
    "scalar_rayleigh": {
        "paper_label": r"$O_{RRFF}$",
        "lambda_power": 4,
        "coefficient_power": 0.5,
    },
}


# =============================================================================
# NFW PROFILE AND GEOMETRY
# =============================================================================

def scale_density_GeV_cm3(density_constant=DEFAULT_DENSITY_CONSTANT):
    """NFW scale density rho_s in GeV/cm^3 for the unit setting (core/units.py).

    "standard": Msun kpc^-3 to GeV cm^-3 from CODATA/IAU constants (rho_s_GeV).
    "v1": the v1 constant for reproducing the published grids (rho_s_GeV_v1).
    """
    if density_constant == "standard":
        return rho_s_GeV
    if density_constant == "v1":
        return rho_s_GeV_v1
    raise ValueError(f"density_constant must be one of {tuple(DENSITY_CONSTANTS)}, "
                     f"got {density_constant!r}")


def nfw_density_GeV_cm3(r_cm, density_constant=DEFAULT_DENSITY_CONSTANT):
    """NFW density in GeV/cm^3 using Totani / Via Lactea II parameters.

    density_constant selects the Msun kpc^-3 to GeV cm^-3 constant ("standard" or
    "v1", see scale_density_GeV_cm3).
    """
    rho_s = scale_density_GeV_cm3(density_constant)
    x = r_cm / r_s_cm
    return rho_s / (x * (1.0 + x)**2)


def galactocentric_radius_cm(ell_cm, l_deg, b_deg):
    """Galactocentric radius for a point at distance ell_cm along line of sight (l, b)."""
    l = np.radians(l_deg)
    b = np.radians(b_deg)
    r2 = (ell_cm**2
          + r_sun_cm**2
          - 2.0 * ell_cm * r_sun_cm * np.cos(b) * np.cos(l))
    return np.sqrt(np.maximum(r2, 0.0))


def los_length_cm(l_deg, b_deg, r_vir_cm=r_vir_cm):
    """Maximum integration length along line of sight (l, b) out to virial radius."""
    l = np.radians(l_deg)
    b = np.radians(b_deg)
    A = 1.0
    B = -2.0 * r_sun_cm * np.cos(b) * np.cos(l)
    C = r_sun_cm**2 - r_vir_cm**2
    disc = np.maximum(B**2 - 4.0 * A * C, 0.0)
    L = (-B + np.sqrt(disc)) / 2.0
    return L


def compute_J_los(l_deg, b_deg, power=2, n_points=500, density_constant=DEFAULT_DENSITY_CONSTANT):
    """J-factor integral  J = int rho^power dl  along line of sight (l, b)."""
    L = los_length_cm(l_deg, b_deg)
    ell = np.linspace(0.0, L, n_points)
    r   = galactocentric_radius_cm(ell, l_deg, b_deg)
    rho = nfw_density_GeV_cm3(r, density_constant)
    integrand = rho**power
    return np.trapezoid(integrand, ell)


# =============================================================================
# EFFECTIVE OPERATOR CROSS SECTIONS
# =============================================================================

def get_s_max_lab_DMrest(mchi, omega_max):
    return float(mchi)**2 + 2.0 * float(mchi) * float(omega_max)


def get_t_abs_max_lab_DMrest(mchi, omega_max):
    denom = 1.0 + (2.0 * float(omega_max) / float(mchi))
    return 4.0 * float(omega_max)**2 / denom


def eft_validity_lambda_curve(m_chi_arr, *, omega_max, eft_kinematic_factor=1.0):
    return _shared_eft_kinematic_lambda_curve(
        m_chi_arr,
        omega_max=omega_max,
        eft_kinematic_factor=eft_kinematic_factor,
    )


def unitarity_lambda_curve(operator, m_chi_arr):
    return _shared_unitarity_lambda_curve(operator, m_chi_arr)


def lab_dsigma_prefactor(mchi, omega, theta):
    """
    Lab-frame two-body phase-space prefactor for gamma + chi(rest) -> gamma + chi.

    For target-at-rest Compton kinematics, dσ/dΩ_lab carries an extra
    (omega'/omega)^2 recoil Jacobian and m_chi^2 in the denominator.  The
    centre-of-momentum factor 1/(64π²s) applies with the centre-of-momentum
    angle, and the two agree with the lab angle only for omega << m_chi.
    """
    ratio = lab_recoil_ratio(mchi, omega, theta)
    return ratio**2 / (64.0 * np.pi**2 * mchi**2)


# ---------- FERMIONIC DM OPERATORS ----------

def dsigma_dOmega_fermionic(mchi, theta, E_gamma, c_s, c_p, Lambda, operator="rayleigh_full", majorana=False):
    """
    Differential cross section for fermionic DM effective operators.
    
    Parameters
    ----------
    mchi : float
        DM mass [GeV]
    theta : array
        Scattering angle [radians]
    E_gamma : float
        Photon energy [GeV]
    c_s, c_p : float
        Wilson coefficients (scalar/pseudoscalar)
    Lambda : float
        EFT cutoff scale [GeV]
    operator : str
        Operator type: 'rayleigh_full', 'rayleigh_even', 'rayleigh_odd',
        'dipole_magnetic', 'dipole_electric', 'charge_radius', 'anapole'
    majorana : bool
        If True, enforces that dipole operators are zero (they vanish
        for Majorana fermions by charge-conjugation symmetry).
        Only anapole, rayleigh_even, rayleigh_odd are non-zero for Majorana DM.

    Returns
    -------
    dsigma/dOmega [fb/sr]

    Amplitude-squared conventions
    -----------------------------
    Every amp2 below is <|M|^2>, averaged over the initial DM spin (1/2) and
    photon polarisation (1/2) and summed over the final ones. It multiplies
    lab_dsigma_prefactor = (omega'/omega)^2 / (64 pi^2 m^2), the two-body
    factor of dsigma/dOmega for a DM target at rest, which follows from
    dsigma/dt = <|M|^2> / (64 pi m^2 omega^2) and dt = 2 omega'^2 dcos(theta).
    See "Spin convention" below.

    References
    ----------
      - Operator |M|^2 framework: Arina et al. (2020), "Light and Darkness:
        consistently coupling dark matter to photons via effective operators",
        arXiv:2005.12789 (EPJC 81 (2021) 333) — dim 5-7 operator basis and
        cross sections used here.
      - Direct-detection cross-check: Ibarra, Reichard & Tomar (2024), "Probing
        Dark Matter Electromagnetic Properties in Direct Detection Experiments",
        arXiv:2408.15760 (JCAP 2025) — all five EM operators incl. anapole and
        charge radius, from LZ + XENON1T + Migdal.
      - Dipole (MDM/EDM): Sigurdson et al. (2004), "Dark-Matter Electric and
        Magnetic Dipole Moments"; cf. Banks et al. (2010).
      - Rayleigh (scalar & fermionic): Weiner & Yavin (2012 MiDM, 2013 UV
        completions); "Scalar Rayleigh Dark Matter" review.

    Spin convention
    ---------------
      * lab_dsigma_prefactor = (omega'/omega)^2 / (64 pi^2 m^2) is the
        INITIAL-AVERAGED convention: multiplying it by <|M|^2> averaged over
        initial DM spin (1/2) and photon polarisation (1/2), summed over final,
        gives dsigma/dOmega_lab. This machinery reproduces the Klein-Nishina
        formula for QED Compton (tests/test_eft_realphoton_amplitudes.py).
      * The dipole branch below uses this averaged convention.
      * Rayleigh normalisation (factor 64): the operator source is Weiner &
        Yavin, arXiv:1206.2910, who define
        L = (c/4 Lambda^3) [chibar chi F F + chibar i g5 chi F Ftilde]  -- WITH
        the 1/4.  The two-photon matrix element of F F is 4 [(k1.k2)(e1.e2)
        - (k1.e2)(k2.e1)], so the (1/4)^2 of the coupling cancels in |M|^2.
        The polarisation sum gives t^2/2 and the Dirac trace 2 (4 m^2 - t),
        and the initial-state average (1/4) leaves c^2 (4 m^2 - t) t^2 /
        (4 Lambda^6) for the even operator.
        Naive single-contraction Feynman rules in this convention reproduce WY
        Eq. (15), sigma v(chi chi -> gamma gamma) = g^2 m^4/(4 pi
        Lambda^6), exactly (tests/test_eft_realphoton_amplitudes.py::
        test_weiner_yavin_annihilation_anchor).  The coded even/odd/full
        branches are therefore exactly the initial-averaged |M|^2 in the WY
        convention -- main.tex Eq. (O_rayleigh) carries the 1/4.
      * The SCALAR Rayleigh branch does NOT carry the 1/4.  Its operator source
        is Barducci et al., arXiv:2501.09073 (Eqs. 2.1/2.3/2.5), who write
        L = C phi^2 F F with no 1/4; main.tex Eq. (O_scalar_rayleigh) matches.
        Its combinatorics are given in dsigma_dOmega_scalar.
        Residual O(1) normalisation ambiguity, noted but not adopted here: if
        the doubled Majorana bilinear contraction <chi'|chibar Gamma chi|chi>
        = 2 ubar Gamma u is used instead of WY's effective naive rule, the
        Majorana Rayleigh sigma rises x4 (Lambda limit x4^(1/6) ~ 1.26).
    """

    t = get_t_lab_DMrest(mchi, E_gamma, theta)
    phase = lab_dsigma_prefactor(mchi, E_gamma, theta)
    
    MAJORANA_FORBIDDEN = {"dipole_magnetic", "dipole_electric", "charge_radius"}
    if majorana and operator in MAJORANA_FORBIDDEN:
        raise ValueError(
            f"Operator '{operator}' vanishes for Majorana DM. "
            f"Use anapole, rayleigh_even, or rayleigh_odd instead."
        )

    if operator == "rayleigh_even":
        amp2 = c_s**2 * (4 * mchi**2 - t) * t**2 / (4.0 * Lambda**6)
        val = amp2 * phase
    elif operator == "rayleigh_odd":
        amp2 = c_p**2 * (-t)**3 / (4.0 * Lambda**6)
        val = amp2 * phase
    elif operator == "rayleigh_full":
        amp2 = (
            c_s**2 * (4 * mchi**2 - t) * t**2 / (4.0 * Lambda**6)
            + c_p**2 * (-t)**3 / (4.0 * Lambda**6)
        )
        val = amp2 * phase
    elif operator in ("dipole_magnetic", "dipole_electric"):
        # gamma chi -> gamma chi through a dipole coupling is a TWO-insertion
        # Compton process (s+u channel chi exchange): |M|^2 ~ (c/Lambda)^4, no
        # explicit alpha_EM factor. This differs from the DM--charged-matter
        # (direct-detection) single-insertion cross section used in the
        # Ibarra et al. framework, which applies to a different process
        # [4*ALPHA_EM*(c^2/Lambda^2)*(-t)].
        #
        # Exact tree-level result (derived and verified symbolically at exact
        # rational kinematics; trace machinery checked against Klein-Nishina):
        #   <|M|^2> = 4 mu^4 [ -ab - 2 m^2 t + 2 m^4 t^2 / (ab) ],
        # with mu = 2c/Lambda (operator (c/Lambda) chibar sigma^{mu nu} chi F_mu_nu),
        # a = s - m^2 = 2 m omega, b = u - m^2 = -2 m omega', ab = -4 m^2 omega omega'.
        # Averaged over initial DM spin (1/2) and photon polarisation (1/2),
        # summed over final -- the convention lab_dsigma_prefactor expects.
        # Magnetic and electric dipole give the identical spin-averaged real-photon
        # Compton |M|^2 (electromagnetic duality); they differ only in DM--matter
        # scattering. Low-energy limit: sigma -> 4 mu^4 omega^2 / (3 pi)  [~ mu^4 E^2,
        # magnetic-Thomson analogue; parametric form cf. Sigurdson et al. 2004].
        c = c_s if operator == "dipole_magnetic" else c_p
        omega_p = E_gamma * lab_recoil_ratio(mchi, E_gamma, theta)
        amp2 = (64.0 * c**4 / Lambda**4) * mchi**2 * (
            4.0 * E_gamma * omega_p - 2.0 * t - t**2 / (2.0 * E_gamma * omega_p)
        )
        val = amp2 * phase
    elif operator in ("charge_radius", "anapole"):
        # Both operators couple through d^nu F_nu_mu, whose momentum-space
        # vertex -(q^2 eps_mu - q_mu q.eps) carries the transverse projector
        # and vanishes identically for on-shell external photons (q^2 = 0,
        # q.eps = 0).  The tree-level gamma chi -> gamma chi amplitude is
        # therefore exactly zero: these are q^2-dependent form factors that
        # couple DM to *virtual* photons (charged matter), not to free
        # radiation [Latimer 2017, arXiv:1706.08029; Kavanagh, Panci &
        # Ziegler]. The DM--charged-matter form-factor cross section
        # [4*ALPHA_EM*(c^2/Lambda^4)*t^2] applies to that different observable.
        # Kept in the catalogue so the paper can state the vanishing explicitly.
        val = np.zeros_like(np.asarray(t, dtype=float) * np.asarray(theta, dtype=float))
    else:
        raise ValueError(f"Unknown operator: {operator}")
    
    return val * GEV2_TO_FB


# ---------- SCALAR DM OPERATORS ----------

def dsigma_dOmega_scalar(mchi, theta, E_gamma, c_phi, Lambda):
    """
    Differential cross section for scalar DM effective operator.
    
    Parameters
    ----------
    mchi : float
        DM mass [GeV]
    theta : array
        Scattering angle [radians]
    E_gamma : float
        Photon energy [GeV]
    c_phi : float
        Wilson coefficient
    Lambda : float
        EFT cutoff scale [GeV]
    
    Returns
    -------
    dsigma/dOmega [fb/sr]
    """
    t = get_t_lab_DMrest(mchi, E_gamma, theta)
    phase = lab_dsigma_prefactor(mchi, E_gamma, theta)

    # Initial-photon-averaged |M|^2 for the real-scalar Rayleigh operator
    #   O = (c_phi / Lambda^2) phi^2 F_mu_nu F^mu_nu,
    # the normalisation of Barducci et al. (arXiv:2501.09073, Eqs. 2.1/2.3/2.5),
    # which carries NO factor of 1/4 -- unlike the fermionic Rayleigh operator,
    # where the 1/4 of Weiner & Yavin is retained so that Lambda matches their
    # Lambda_R.  The combinatorial factors are: 2 from the phi^2 contraction,
    # 2 from assigning the two photons to the two F's, and 2 from the
    # F^(1).F^(2) contraction, giving M = (8 c_phi / Lambda^2) x
    # [(k1.k2)(e1.e2) - (k1.e2)(k2.e1)].  Summing over final and averaging over
    # the two initial photon polarisations with
    # sum_pol |...|^2 = 2 (k1.k2)^2 and k1.k2 = -t/2 gives 16 c_phi^2 t^2 / Lambda^4.
    amp2 = 16.0 * c_phi**2 * t**2 / Lambda**4
    val = amp2 * phase
    return val * GEV2_TO_FB


# ---------- TOTAL CROSS SECTIONS ----------

def sigma_tot_fermionic(E_gamma, mchi, c_s, c_p, Lambda, operator="rayleigh_full", majorana=False, n_theta=200):
    """Total cross section for fermionic DM [cm^2]."""
    cos_vals = np.linspace(-1.0, COS_THETA_MAX, n_theta)
    theta_vals = np.arccos(cos_vals)
    
    dsig = dsigma_dOmega_fermionic(mchi, theta_vals, E_gamma, c_s, c_p, Lambda, operator, majorana=majorana)
    dsig = np.nan_to_num(dsig, nan=0.0, posinf=0.0, neginf=0.0)
    
    sig = 2.0 * np.pi * np.trapezoid(dsig, cos_vals) * FB_TO_CM2
    return sig


def sigma_tot_fermionic_array(E_gamma_arr, mchi, c_s, c_p, Lambda, operator="rayleigh_full", majorana=False, n_theta=200):
    """Vectorized total cross section for fermionic DM [cm^2] over an energy array."""
    E_gamma_arr = np.asarray(E_gamma_arr, dtype=float)
    cos_vals = np.linspace(-1.0, COS_THETA_MAX, n_theta)
    theta_vals = np.arccos(cos_vals)

    # Broadcast to (nE, nTheta)
    E2 = E_gamma_arr[:, None]
    th2 = theta_vals[None, :]
    dsig = dsigma_dOmega_fermionic(mchi, th2, E2, c_s, c_p, Lambda, operator, majorana=majorana)
    dsig = np.nan_to_num(dsig, nan=0.0, posinf=0.0, neginf=0.0)
    dsig = np.where(dsig > 0.0, dsig, 0.0)

    sig_fb = 2.0 * np.pi * np.trapezoid(dsig, cos_vals, axis=1)
    return sig_fb * FB_TO_CM2


def sigma_tot_scalar(E_gamma, mchi, c_phi, Lambda, n_theta=200):
    """Total cross section for scalar DM [cm^2]."""
    cos_vals = np.linspace(-1.0, COS_THETA_MAX, n_theta)
    theta_vals = np.arccos(cos_vals)
    
    dsig = dsigma_dOmega_scalar(mchi, theta_vals, E_gamma, c_phi, Lambda)
    dsig = np.nan_to_num(dsig, nan=0.0, posinf=0.0, neginf=0.0)
    
    sig = 2.0 * np.pi * np.trapezoid(dsig, cos_vals) * FB_TO_CM2
    return sig


def sigma_tot_scalar_array(E_gamma_arr, mchi, c_phi, Lambda, n_theta=200):
    """Vectorized total cross section for scalar DM [cm^2] over an energy array."""
    E_gamma_arr = np.asarray(E_gamma_arr, dtype=float)
    cos_vals = np.linspace(-1.0, COS_THETA_MAX, n_theta)
    theta_vals = np.arccos(cos_vals)

    E2 = E_gamma_arr[:, None]
    th2 = theta_vals[None, :]
    dsig = dsigma_dOmega_scalar(mchi, th2, E2, c_phi, Lambda)
    dsig = np.nan_to_num(dsig, nan=0.0, posinf=0.0, neginf=0.0)
    dsig = np.where(dsig > 0.0, dsig, 0.0)

    sig_fb = 2.0 * np.pi * np.trapezoid(dsig, cos_vals, axis=1)
    return sig_fb * FB_TO_CM2


def _roi_prefactor_key(l_grid, b_grid, power=2.0, column="cospatial", n_points_J=500,
                       weighting="uniform", n_gl=0, density_constant=DEFAULT_DENSITY_CONSTANT):
    l_grid = np.asarray(l_grid, dtype=float)
    b_grid = np.asarray(b_grid, dtype=float)
    return (
        tuple(np.round(l_grid, 8).tolist()),
        tuple(np.round(b_grid, 8).tolist()),
        float(power),
        str(column),
        int(n_points_J),
        str(weighting),
        int(n_gl),
        str(density_constant),
    )


ROI_COLUMN_MODELS = ("cospatial", "full")
ROI_WEIGHTINGS = ("solid_angle", "uniform")
# Gauss-Legendre nodes per axis and per quadrant of the ROI for the solid-angle
# weighting (see roi_sightlines).
ROI_GL_NODES = 27


def roi_sightlines(l_grid, b_grid, weighting="solid_angle", n_gl=ROI_GL_NODES):
    """Sightlines (l, b, w) [deg, deg, weight] over the ROI spanned by l_grid x b_grid.

    weighting="uniform": the nodes of l_grid x b_grid with equal weights.
    weighting="solid_angle": a Gauss-Legendre product grid with n_gl nodes per
        axis on [min l, max l] x each sign group of b_grid ([min |b|, max |b|]);
        w = w_l w_b cos b, the solid-angle element. The node positions of the
        input grids are not used, only their extent.
    """
    if weighting not in ROI_WEIGHTINGS:
        raise ValueError(f"weighting must be one of {ROI_WEIGHTINGS}, got {weighting!r}")
    l_grid = np.asarray(l_grid, dtype=float)
    b_grid = np.asarray(b_grid, dtype=float)
    if weighting == "uniform":
        L, B = np.meshgrid(l_grid, b_grid)
        L, B = L.ravel(), B.ravel()
        return L, B, np.ones_like(L)
    x, wx = np.polynomial.legendre.leggauss(int(n_gl))

    def _axis(lo, hi):
        return 0.5 * (hi - lo) * (x + 1.0) + lo, 0.5 * (hi - lo) * wx

    l_nodes, l_w = _axis(float(l_grid.min()), float(l_grid.max()))
    Ls, Bs, Ws = [], [], []
    for sel in (b_grid < 0.0, b_grid >= 0.0):
        if not np.any(sel):
            continue
        bg = b_grid[sel]
        b_nodes, b_w = _axis(float(bg.min()), float(bg.max()))
        L, B = np.meshgrid(l_nodes, b_nodes, indexing="ij")
        W = l_w[:, None] * b_w[None, :] * np.cos(np.deg2rad(B))
        Ls.append(L.ravel()); Bs.append(B.ravel()); Ws.append(W.ravel())
    return np.concatenate(Ls), np.concatenate(Bs), np.concatenate(Ws)


def roi_tau_prefactor(l_grid, b_grid, n_points_J=500, *, power=2.0, column="cospatial",
                      weighting=None, n_gl=ROI_GL_NODES, density_constant=DEFAULT_DENSITY_CONSTANT):
    """
    Emissivity-weighted, ROI-averaged dark matter column K [GeV/cm^2], with
    tau_bar(E) = K * sigma(E) / m_chi.

    column="cospatial" (production setting):
        K = sum_n Om_n Int eps(l) N(l) dl / sum_n Om_n Int eps(l) dl,
        N(l) = Int_0^l rho dl'  (observer to the emission point),
        eps = rho^power, Om_n the weight of sightline n.
        The halo photons are produced within the scattering medium, so each
        crosses only the column between its production point and the observer.
        weighting="solid_angle" (default): Om_n = w_l w_b cos b on a
        Gauss-Legendre sightline grid (n_gl nodes per axis and per quadrant)
        over the ROI spanned by l_grid x b_grid, see roi_sightlines.
        weighting="uniform": Om_n = 1 on the nodes of l_grid x b_grid.

    column="full":
        K = sum_ROI J1 * J_eps / sum_ROI J_eps, J1 = Int_0^L rho dl to the
        virial radius on the far side, i.e. each sightline's whole column. This
        is the column seen by a source behind the halo. With power=2 and
        density_constant="v1" it reproduces the value used for the grids of
        arXiv:2608.29546 v1 (4.77e22 GeV/cm^2 for the disk-excluded ROI), which
        used power=2 for both emissivity profiles. Always uniform weights on
        the nodes of l_grid x b_grid.

    power is the emissivity power of the halo template (2 for rho^2, 2.5 for
    rho^2.5). density_constant selects the Msun kpc^-3 to GeV cm^-3 constant:
    "standard" (CODATA/IAU constants, default) or "v1" (the v1 constant for
    reproducing the published grids). K is linear in it.
    """
    if column not in ROI_COLUMN_MODELS:
        raise ValueError(f"column must be one of {ROI_COLUMN_MODELS}, got {column!r}")
    if column == "full":
        if weighting not in (None, "uniform"):
            raise ValueError("column='full' uses the v1 nodes with equal weights only")
        weighting = "uniform"
    elif weighting is None:
        weighting = "solid_angle"
    if weighting not in ROI_WEIGHTINGS:
        raise ValueError(f"weighting must be one of {ROI_WEIGHTINGS}, got {weighting!r}")
    scale_density_GeV_cm3(density_constant)  # validates the setting
    n_gl_key = int(n_gl) if weighting == "solid_angle" else 0
    key = _roi_prefactor_key(l_grid, b_grid, power, column, n_points_J, weighting, n_gl_key,
                             density_constant)
    cached = _ROI_PREFAC_CACHE.get(key)
    if cached is not None:
        return float(cached)

    sum_w = 0.0
    sum_wN = 0.0

    if column == "full":
        l_grid = np.asarray(l_grid, dtype=float)
        b_grid = np.asarray(b_grid, dtype=float)
        nodes = [(float(l), float(b), 1.0) for b in b_grid for l in l_grid]
    else:
        nodes = zip(*(a.tolist() for a in roi_sightlines(l_grid, b_grid, weighting, n_gl)))

    for l, b, om in nodes:
        L = los_length_cm(float(l), float(b))
        if column == "full":
            # Same nodes as the v1 production calculation.
            J_eps = float(compute_J_los(float(l), float(b), power=power, n_points=int(n_points_J),
                                        density_constant=density_constant))
            ell = np.linspace(0.0, L, int(n_points_J))
            rho = nfw_density_GeV_cm3(galactocentric_radius_cm(ell, float(l), float(b)), density_constant)
            N_w = float(np.trapezoid(rho, ell)) * J_eps
        else:
            # Geometric nodes resolve the inner halo; 8 * n_points_J nodes
            # converge K to better than 1e-3.
            ell = np.concatenate([[0.0], np.geomspace(1e-4 * KPC_TO_CM, L, 8 * int(n_points_J))])
            rho = nfw_density_GeV_cm3(galactocentric_radius_cm(ell, float(l), float(b)), density_constant)
            eps = rho**power
            N_cum = np.concatenate([[0.0], np.cumsum(0.5 * (rho[1:] + rho[:-1]) * np.diff(ell))])
            J_eps = float(np.trapezoid(eps, ell))
            N_w = float(np.trapezoid(eps * N_cum, ell))
        if not np.isfinite(J_eps) or J_eps <= 0.0 or not np.isfinite(N_w) or N_w <= 0.0:
            continue
        sum_w += om * J_eps
        sum_wN += om * N_w

    if sum_w <= 0.0:
        raise ValueError("ROI prefactor failed: emissivity sum <= 0.")

    K = sum_wN / sum_w
    _ROI_PREFAC_CACHE[key] = float(K)
    return float(K)


# =============================================================================
# OPTICAL DEPTH CALCULATIONS
# =============================================================================

def compute_tau_los_eft(l_deg, b_deg, E_GeV, m_chi_GeV, Lambda_GeV, 
                        dm_type="fermionic", operator="rayleigh_full",
                        c_s=1.0, c_p=1.0, c_phi=1.0, majorana=False, n_los=300):
    """
    Optical depth along a single line of sight for EFT operators.
    
    tau = (1/m_chi) * int rho(r(ell)) * sigma dl
    """
    if dm_type == "fermionic":
        sig = sigma_tot_fermionic(E_GeV, m_chi_GeV, c_s, c_p, Lambda_GeV, operator, majorana=majorana)
    else:  # scalar
        sig = sigma_tot_scalar(E_GeV, m_chi_GeV, c_phi, Lambda_GeV)
    
    L   = los_length_cm(l_deg, b_deg)
    ell = np.linspace(0.0, L, n_los)
    r   = galactocentric_radius_cm(ell, l_deg, b_deg)
    rho = nfw_density_GeV_cm3(r)
    
    J_los = np.trapezoid(rho, ell)  # GeV/cm^2
    tau = J_los * sig / m_chi_GeV
    
    return tau


def compute_tau_bar_eft(E_GeV, m_chi_GeV, Lambda_GeV, l_grid, b_grid,
                        dm_type="fermionic", operator="rayleigh_full",
                        c_s=1.0, c_p=1.0, c_phi=1.0, majorana=False):
    """
    Emissivity-weighted average optical depth over the ROI.
    
    tau_bar(E) = sum_{l,b} [tau(l,b) * J2(l,b)] / sum_{l,b} J2(l,b)
    """
    if dm_type == "fermionic":
        sig = sigma_tot_fermionic(E_GeV, m_chi_GeV, c_s, c_p, Lambda_GeV, operator, majorana=majorana)
    else:
        sig = sigma_tot_scalar(E_GeV, m_chi_GeV, c_phi, Lambda_GeV)

    K = roi_tau_prefactor(l_grid, b_grid)
    return float(K) * float(sig) / float(m_chi_GeV)


def compute_tau_bar_spectrum_eft(E_bins, m_chi_GeV, Lambda_GeV, l_grid, b_grid,
                                  dm_type="fermionic", operator="rayleigh_full",
                                  c_s=1.0, c_p=1.0, c_phi=1.0, majorana=False,
                                  K_override=None):
    """Compute tau_bar at each energy bin.

    Parameters
    ----------
    K_override : float or None, optional
        Scalar column-density prefactor K [GeV/cm^2] to use in place of the
        emissivity-weighted ROI average computed from ``l_grid``/``b_grid``.
        When set, the ROI integration is bypassed entirely. Use this when the
        line-of-sight column is a well-defined single scalar (dwarf spheroidals
        with a catalog J-factor; the cosmological IGRB baseline). The default
        ``None`` preserves the original halo-ROI behaviour via
        :func:`roi_tau_prefactor`.
    """
    E_bins = np.asarray(E_bins, dtype=float)
    if dm_type == "fermionic":
        sig_arr = sigma_tot_fermionic_array(E_bins, m_chi_GeV, c_s, c_p, Lambda_GeV, operator, majorana=majorana)
    else:
        sig_arr = sigma_tot_scalar_array(E_bins, m_chi_GeV, c_phi, Lambda_GeV)

    if K_override is not None:
        K = float(K_override)
    else:
        K = roi_tau_prefactor(l_grid, b_grid)
    tau_bar = (float(K) / float(m_chi_GeV)) * np.asarray(sig_arr, dtype=float)
    tau_bar = np.nan_to_num(tau_bar, nan=0.0, posinf=0.0, neginf=0.0)
    tau_bar = np.where(tau_bar > 0.0, tau_bar, 0.0)
    return tau_bar


# =============================================================================
# CHI-SQUARED AND CONSTRAINTS
# =============================================================================

def compute_attenuated_spectrum(tau_bar, phi_totani=None):
    """Apply scattering attenuation: Phi_att(E) = Phi_Totani(E) * exp(-tau_bar(E)).

    phi_totani defaults to the halo posterior spectrum, resolved on demand so
    that importing this module does not require the companion's chains.
    """
    if phi_totani is None:
        phi_totani = totani_arrays()[1]
    return phi_totani * np.exp(-tau_bar)


def compute_chi2(tau_bar, phi_totani=None, sigma_totani=None):
    """Chi-squared between attenuated and observed halo flux."""
    if phi_totani is None or sigma_totani is None:
        _, _phi, _sig = totani_arrays()
        phi_totani = _phi if phi_totani is None else phi_totani
        sigma_totani = _sig if sigma_totani is None else sigma_totani
    phi_att = compute_attenuated_spectrum(tau_bar, phi_totani)
    mask = phi_totani > 0
    assert np.all(phi_att[mask] >= 0), "Attenuated flux went negative in valid bins"
    residuals = (phi_att[mask] - phi_totani[mask]) / sigma_totani[mask]
    return np.sum(residuals**2)


def chi2_grid_scan_eft(m_chi_arr, Lambda_arr, E_bins, l_grid, b_grid,
                       dm_type="fermionic", operator="rayleigh_full",
                       c_s=1.0, c_p=1.0, c_phi=1.0, majorana=False):
    """
    Scan (m_chi, Lambda) parameter space and compute chi^2 at each point.
    
    Returns chi2_grid of shape (len(m_chi_arr), len(Lambda_arr)).
    """
    chi2_grid = np.zeros((len(m_chi_arr), len(Lambda_arr)))
    
    for i, m_chi in enumerate(m_chi_arr):
        for j, Lambda in enumerate(Lambda_arr):
            tau_bar = compute_tau_bar_spectrum_eft(
                E_bins, m_chi, Lambda, l_grid, b_grid,
                dm_type=dm_type, operator=operator,
                c_s=c_s, c_p=c_p, c_phi=c_phi, majorana=majorana
            )
            chi2_grid[i, j] = compute_chi2(tau_bar)
            
            if (i * len(Lambda_arr) + j) % 10 == 0:
                pct = 100 * (i * len(Lambda_arr) + j) / (len(m_chi_arr) * len(Lambda_arr))
                print(f"Progress: {pct:.1f}%")
    
    return chi2_grid


def _operator_metadata(dm_type, operator):
    if dm_type == "scalar" and operator == "rayleigh":
        key = "scalar_rayleigh"
    else:
        key = operator
    return OPERATOR_METADATA.get(key, {
        "paper_label": operator,
        "lambda_power": None,
        "coefficient_power": None,
    })


def _effective_coefficient(dm_type, operator, c_s=1.0, c_p=1.0, c_phi=1.0):
    if dm_type == "scalar":
        return float(c_phi)
    if operator in ("dipole_magnetic", "charge_radius", "rayleigh_even"):
        return float(c_s)
    if operator in ("dipole_electric", "anapole", "rayleigh_odd"):
        return float(c_p)
    if operator == "rayleigh_full":
        # Incoherent sum of the even (c_s) and odd (c_p) amplitudes. The scan
        # sets c_s = c_p, so the rescaling is well defined; if they differ there
        # is no single c and the rescaled axis is not meaningful, so we say so
        # rather than silently returning 1.0 as the old fallback did.
        if float(c_s) != float(c_p):
            raise ValueError(
                "rayleigh_full rescaling needs c_s == c_p; got "
                f"c_s={c_s!r}, c_p={c_p!r}. The combined operator has no single "
                "Wilson coefficient when the two differ."
            )
        return float(c_s)
    return 1.0


# Fraction of the halo that scatters. tau ~ f_scat * c^2 / Lambda^p, so f_scat
# is EXACTLY degenerate with the Wilson coefficient and enters the rescaled axis
# through the same invariant combination:
#
#     Lambda / (c^2 f_scat)^(1/p),   p = 4 (dim-5 dipoles, dim-6 scalar Rayleigh)
#                                    p = 6 (dim-7 Rayleigh)
#
# (c^2)^(1/4) = c^(1/2) and (c^2)^(1/6) = c^(1/3), so this reproduces the
# existing c^(1/2) and c^(1/3) axes exactly at the default f_scat = 1: a limit
# quoted here assumes the WHOLE halo scatters, and a sub-component f_scat < 1
# weakens it by f_scat^(-1/p).
F_SCAT_DEFAULT = 1.0


# Lambda power p in sigma ~ Lambda^-p, used ONLY for the f_scat exponent. Some
# combined keys (notably rayleigh_full) carry no metadata entry, so
# coefficient_power and lambda_power are both None and the existing c-rescaling
# silently returns Lambda unchanged for them. That is pre-existing behaviour and
# is left alone here; this table exists so f_scat still gets the right exponent
# in those cases rather than being dropped along with it.
_FSCAT_POWER_FALLBACK = {
    "rayleigh_full": 6, "rayleigh_even": 6, "rayleigh_odd": 6,
    "scalar_rayleigh": 4, "dipole_magnetic": 4, "dipole_electric": 4,
}


def _paper_y_axis_values(Lambda_arr, dm_type, operator, c_s=1.0, c_p=1.0, c_phi=1.0,
                         f_scat=F_SCAT_DEFAULT):
    meta = _operator_metadata(dm_type, operator)
    coeff_power = meta.get("coefficient_power", None)
    if coeff_power is None:
        out = np.asarray(Lambda_arr, dtype=float)
        p = _FSCAT_POWER_FALLBACK.get(str(operator))
        if f_scat != 1.0 and p is not None:
            if not (f_scat > 0):
                raise ValueError(f"f_scat must be positive, got {f_scat!r}")
            out = out / (float(f_scat) ** (1.0 / p))
        return out
    coeff = _effective_coefficient(dm_type, operator, c_s=c_s, c_p=c_p, c_phi=c_phi)
    if coeff <= 0:
        raise ValueError("Operator coefficient must be positive for paper-style rescaling.")
    if not (f_scat > 0):
        raise ValueError(f"f_scat must be positive, got {f_scat!r}")
    p = float(meta.get("lambda_power", None) or _FSCAT_POWER_FALLBACK.get(str(operator), 4))
    out = np.asarray(Lambda_arr, dtype=float) / (coeff ** coeff_power)
    if f_scat != 1.0:                                # exact no-op at the default
        out = out / (f_scat ** (1.0 / p))
    return out


def extract_90cl_boundary(m_chi_arr, Lambda_arr, chi2_grid):
    """
    Extract the 90% CL lower-limit boundary from the actual
    matplotlib contour used in the chi2 plot.

    Points with Delta-chi^2 >= 4.61 are taken to be excluded. Since the
    EFT cross sections grow as Lambda decreases, the excluded region is
    the area below the 90% CL contour in the (m_chi, Lambda) plane.
    We therefore extract the upper envelope of the Delta-chi^2 = 4.61
    contour directly, so the saved boundary matches the plotted contour.
    """
    threshold = 4.61
    # nanmin, not min: a single NaN anywhere in the grid would otherwise make
    # chi2_min NaN, dchi2 all-NaN, and contour() return no segments at all --
    # silently reporting "no 90% CL contour" for a grid that has one. Grids
    # computed with the source normalisation held fixed contain no NaN, so this
    # is a no-op for them; profiled grids do, because best_fit_normalization()
    # returns NaN wherever the attenuated model underflows at large tau.
    chi2_min = np.nanmin(chi2_grid)
    dchi2 = chi2_grid - chi2_min

    M, L = np.meshgrid(m_chi_arr, Lambda_arr, indexing='ij')
    fig, ax = plt.subplots()
    cs = ax.contour(np.log10(M), np.log10(L), dchi2, levels=[threshold])
    segments = cs.allsegs[0] if cs.allsegs else []
    plt.close(fig)

    if not segments:
        return np.empty((0, 2))

    x_eval = np.linspace(np.log10(np.min(m_chi_arr)), np.log10(np.max(m_chi_arr)), 800)
    y_best = np.full_like(x_eval, np.nan, dtype=float)

    for seg in segments:
        seg = np.asarray(seg, dtype=float)
        if seg.ndim != 2 or seg.shape[0] < 2:
            continue

        x = seg[:, 0]
        y = seg[:, 1]
        order = np.argsort(x)
        x = x[order]
        y = y[order]

        x_unique, idx = np.unique(x, return_index=True)
        y_unique = y[idx]
        if x_unique.size < 2:
            continue

        mask = (x_eval >= x_unique.min()) & (x_eval <= x_unique.max())
        if not np.any(mask):
            continue

        y_interp = np.interp(x_eval[mask], x_unique, y_unique)
        current = y_best[mask]
        y_best[mask] = np.where(np.isnan(current), y_interp, np.maximum(current, y_interp))

    good = np.isfinite(y_best)
    if not np.any(good):
        return np.empty((0, 2))

    return np.column_stack((10 ** x_eval[good], 10 ** y_best[good]))


def save_boundary_npz(boundary, dm_type, operator, c_s=1.0, c_p=1.0, c_phi=1.0,
                      majorana=False, *, omega_max_for_validity=None, eft_kinematic_factor=1.0):
    """
    Save a 90% CL boundary in both raw Lambda and paper-style Lambda/C^(1/n) form.
    Uses compressed format and float32 to minimize file size.
    """
    outdir = Path(__file__).resolve().parent.parent / "constraint_boundaries"
    outdir.mkdir(exist_ok=True)
    meta = _operator_metadata(dm_type, operator)
    if boundary.size == 0:
        return None

    lambda_raw = boundary[:, 1]
    lambda_plot = _paper_y_axis_values(
        lambda_raw, dm_type, operator, c_s=c_s, c_p=c_p, c_phi=c_phi
    )
    suffix = "_majorana" if majorana else ""
    outpath = outdir / f"totani_{dm_type}_{operator}{suffix}_90cl.npz"
    np.savez_compressed(
        outpath,
        mchi_GeV=boundary[:, 0].astype(np.float32),
        lambda_GeV=lambda_raw.astype(np.float32),
        lambda_plot_GeV=lambda_plot.astype(np.float32),
        paper_label=meta["paper_label"],
        dm_type=dm_type,
        operator=operator,
        coefficient_power=meta["coefficient_power"],
        c_s=np.float32(c_s),
        c_p=np.float32(c_p),
        c_phi=np.float32(c_phi),
        majorana=majorana,
        omega_max_for_validity=np.float32(omega_max_for_validity) if omega_max_for_validity is not None else np.float32(np.nan),
        eft_kinematic_factor=np.float32(eft_kinematic_factor),
        validity_guides="kinematic_eft_and_unitarity",
        boundary_extraction="unfiltered_scan_contour",
    )
    print(f"Saved boundary: {outpath}")
    return outpath


def load_fermi_spectrum_energies(default_path=None):
    if default_path is None:
        _repo = Path(__file__).resolve().parent.parent
        _bundled = _repo / "data" / "fermi_halo_spectrum.txt"
        _external = _repo.parent / "fermi_data" / "york" / "processed" / "spectrum_data.txt"
        default_path = _bundled if _bundled.exists() else _external
    arr = np.loadtxt(str(default_path))
    return np.asarray(arr[:, 0], dtype=float)


def extract_tau_needed_boundary(m_chi_arr, Lambda_arr, E_bins, l_grid, b_grid, *,
                                tau_needed,
                                dm_type="fermionic", operator="rayleigh_full",
                                c_s=1.0, c_p=1.0, c_phi=1.0, majorana=False):
    """Extract a naive sensitivity boundary defined by max_E tau_bar(E) >= tau_needed.

    For fixed m_chi, tau decreases monotonically with increasing Lambda, so we
    extract the crossing tau_max(Lambda) = tau_needed in log-log space.
    """
    tau_needed = float(tau_needed)
    m_chi_arr = np.asarray(m_chi_arr, dtype=float)
    Lambda_arr = np.asarray(Lambda_arr, dtype=float)
    E_bins = np.asarray(E_bins, dtype=float)

    boundary = []
    for m_chi in m_chi_arr:
        tau_max_vs_lambda = np.zeros(len(Lambda_arr), dtype=float)
        for j, Lambda in enumerate(Lambda_arr):
            tau_bar = compute_tau_bar_spectrum_eft(
                E_bins, float(m_chi), float(Lambda), l_grid, b_grid,
                dm_type=dm_type, operator=operator,
                c_s=c_s, c_p=c_p, c_phi=c_phi, majorana=majorana,
            )
            tau_max_vs_lambda[j] = float(np.max(np.asarray(tau_bar, dtype=float))) if len(tau_bar) else 0.0

        good = np.isfinite(tau_max_vs_lambda) & (tau_max_vs_lambda > 0.0)
        if not np.any(good):
            continue

        tau_vals = np.asarray(tau_max_vs_lambda, dtype=float)
        meets = tau_vals >= tau_needed
        if not np.any(meets):
            continue

        idx_last = int(np.max(np.where(meets)[0]))
        if idx_last >= (len(Lambda_arr) - 1):
            boundary.append((float(m_chi), float(Lambda_arr[idx_last])))
            continue

        Lam0 = float(Lambda_arr[idx_last])
        Lam1 = float(Lambda_arr[idx_last + 1])
        t0 = float(tau_vals[idx_last])
        t1 = float(tau_vals[idx_last + 1])

        if t0 <= 0.0 or t1 <= 0.0 or not np.isfinite(t0) or not np.isfinite(t1) or (t0 == t1):
            boundary.append((float(m_chi), float(Lam0)))
            continue

        x0 = np.log10(Lam0)
        x1 = np.log10(Lam1)
        y0 = np.log10(t0)
        y1 = np.log10(t1)
        yT = np.log10(max(tau_needed, 1e-300))
        xT = x0 + (x1 - x0) * (yT - y0) / (y1 - y0)
        boundary.append((float(m_chi), float(10 ** xT)))

    return np.asarray(boundary, dtype=float)


def save_naive_boundary_npz(boundary, dm_type, operator, *, dip_depth,
                            c_s=1.0, c_p=1.0, c_phi=1.0, majorana=False,
                            omega_max_for_validity=None, eft_kinematic_factor=1.0):
    outdir = Path(__file__).resolve().parent.parent / "constraint_boundaries"
    outdir.mkdir(exist_ok=True)
    meta = _operator_metadata(dm_type, operator)
    if boundary.size == 0:
        return None

    lambda_raw = boundary[:, 1]
    lambda_plot = _paper_y_axis_values(
        lambda_raw, dm_type, operator, c_s=c_s, c_p=c_p, c_phi=c_phi
    )
    suffix = "_majorana" if majorana else ""
    outpath = outdir / f"fermi_naive_{dm_type}_{operator}{suffix}_{float(dip_depth):g}.npz"
    np.savez_compressed(
        outpath,
        mchi_GeV=boundary[:, 0].astype(np.float32),
        lambda_GeV=lambda_raw.astype(np.float32),
        lambda_plot_GeV=lambda_plot.astype(np.float32),
        paper_label=meta["paper_label"],
        dm_type=dm_type,
        operator=operator,
        coefficient_power=meta["coefficient_power"],
        c_s=np.float32(c_s),
        c_p=np.float32(c_p),
        c_phi=np.float32(c_phi),
        dip_depth=np.float32(dip_depth),
        tau_needed=np.float32(-np.log(1.0 - float(dip_depth))) if float(dip_depth) > 0 else np.float32(0.0),
        majorana=majorana,
        omega_max_for_validity=np.float32(omega_max_for_validity) if omega_max_for_validity is not None else np.float32(np.nan),
        eft_kinematic_factor=np.float32(eft_kinematic_factor),
        validity_guides="kinematic_eft_and_unitarity",
        boundary_extraction="naive_tau_threshold",
    )
    print(f"Saved boundary: {outpath}")
    return outpath


def run_naive_fermi_constraints(m_chi_arr, Lambda_arr, *,
                               dip_depth=0.01,
                               E_bins=None,
                               dm_type="fermionic", operator="rayleigh_full",
                               c_s=1.0, c_p=1.0, c_phi=1.0, majorana=False,
                               eft_kinematic_factor=1.0,
                               l_grid=None, b_grid=None):
    if E_bins is None:
        E_bins = load_fermi_spectrum_energies()
    if l_grid is None:
        l_grid = np.linspace(-60, 60, 15)
    if b_grid is None:
        b_grid = np.concatenate([
            np.linspace(-60, -10, 8),
            np.linspace(10, 60, 8),
        ])

    dip_depth = float(dip_depth)
    dip_depth = min(max(dip_depth, 0.0), 0.999999)
    tau_needed = -np.log(1.0 - dip_depth) if dip_depth > 0 else 0.0

    boundary = extract_tau_needed_boundary(
        m_chi_arr,
        Lambda_arr,
        E_bins,
        l_grid,
        b_grid,
        tau_needed=tau_needed,
        dm_type=dm_type,
        operator=operator,
        c_s=c_s,
        c_p=c_p,
        c_phi=c_phi,
        majorana=majorana,
    )
    return save_naive_boundary_npz(
        boundary,
        dm_type,
        operator,
        dip_depth=dip_depth,
        c_s=c_s,
        c_p=c_p,
        c_phi=c_phi,
        majorana=majorana,
        omega_max_for_validity=float(np.max(E_bins)),
        eft_kinematic_factor=float(eft_kinematic_factor),
    )


# =============================================================================
# PLOTTING FUNCTIONS
# =============================================================================

def plot_chi2_contours_eft(m_chi_arr, Lambda_arr, chi2_grid, 
                           dm_type="fermionic", operator="rayleigh_full",
                           c_s=1.0, c_p=1.0, c_phi=1.0, majorana=False):
    """Plot Delta-chi^2 contours in (m_chi, Lambda) space."""
    set_plot_style(style="paper", cmap_name="plasma", base_fontsize=12, linewidth=1.8, n_colors=10)
    chi2_min  = np.min(chi2_grid)
    dchi2     = chi2_grid - chi2_min
    
    fig, ax = plt.subplots(figsize=(9, 6))
    M, L = np.meshgrid(m_chi_arr, Lambda_arr, indexing='ij')
    
    # Filled contours
    levels_fill = np.linspace(0, min(50, np.max(dchi2)), 50)
    cf = ax.contourf(np.log10(M), np.log10(L), dchi2,
                     levels=levels_fill, cmap='plasma', alpha=0.8)
    
    # Confidence level contours
    contour_levels = [4.61, 9.21]
    cs = ax.contour(np.log10(M), np.log10(L), dchi2,
                    levels=contour_levels, colors='red', linewidths=2.5)
    
    ax.clabel(cs, contour_levels, inline=True, fontsize=11,
              fmt={4.61: '90% CL', 9.21: '99% CL'})
    
    # Colorbar
    cbar = plt.colorbar(cf, ax=ax, label=r'$\Delta \chi^2$')
    cbar.ax.tick_params(labelsize=11)
    
    # Labels
    ax.set_xlabel(r'$\log_{10}(m_\chi / \mathrm{GeV})$', fontsize=14)
    ax.set_ylabel(r'$\log_{10}(\Lambda / \mathrm{GeV})$', fontsize=14)
    
    suffix = ' (Majorana)' if majorana else ''
    title = f'{dm_type.capitalize()} DM: {operator} operator{suffix}'
    ax.set_title(f'Constraint from Fermi halo excess\n{title}', fontsize=13, pad=10)
    ax.tick_params(labelsize=11)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    suffix_file = '_majorana' if majorana else ''
    filename = f'chi2_contours_{dm_type}_{operator}{suffix_file}.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight', pil_kwargs={'optimize': True}, **current_savefig_kwargs())
    plt.close()
    print(f"Saved: {filename}")


def plot_exclusion_curve_eft(m_chi_arr, Lambda_arr, chi2_grid,
                              dm_type="fermionic", operator="rayleigh_full",
                              c_s=1.0, c_p=1.0, c_phi=1.0, majorana=False,
                              omega_max_for_validity=None, eft_kinematic_factor=1.0):
    """Extract and plot 90% CL exclusion boundary."""
    set_plot_style(style="paper", cmap_name="plasma", base_fontsize=12, linewidth=1.8, n_colors=10)
    Lambda_upper_90 = extract_90cl_boundary(m_chi_arr, Lambda_arr, chi2_grid)
    if omega_max_for_validity is None:
        omega_max_for_validity = float(np.max(E_BINS_GEV))
    save_boundary_npz(
        Lambda_upper_90,
        dm_type,
        operator,
        c_s=c_s,
        c_p=c_p,
        c_phi=c_phi,
        majorana=majorana,
        omega_max_for_validity=float(omega_max_for_validity),
        eft_kinematic_factor=float(eft_kinematic_factor),
    )
    lambda_plot_arr = _paper_y_axis_values(
        Lambda_arr, dm_type, operator, c_s=c_s, c_p=c_p, c_phi=c_phi
    )
    if len(Lambda_upper_90) > 0:
        lambda_plot_boundary = _paper_y_axis_values(
            Lambda_upper_90[:, 1], dm_type, operator, c_s=c_s, c_p=c_p, c_phi=c_phi
        )
        
        fig, ax = plt.subplots(figsize=(9, 6))
        
        # Exclusion region (below the curve is excluded for EFT)
        ax.fill_between(np.log10(Lambda_upper_90[:, 0]),
                        np.log10(lambda_plot_arr[0]),
                        np.log10(lambda_plot_boundary),
                        alpha=0.3, color='red', label='Excluded (90% CL)')
        
        # Boundary line
        ax.plot(np.log10(Lambda_upper_90[:, 0]),
                np.log10(lambda_plot_boundary),
                'r-', lw=2.5, label='90% CL lower limit')

        lam_kin = eft_validity_lambda_curve(
            m_chi_arr,
            omega_max=float(omega_max_for_validity),
            eft_kinematic_factor=float(eft_kinematic_factor),
        )
        kin_good = np.isfinite(lam_kin) & (lam_kin > 0.0)
        if np.any(kin_good):
            kin_plot = _paper_y_axis_values(
                lam_kin[kin_good], dm_type, operator, c_s=c_s, c_p=c_p, c_phi=c_phi
            )
            ax.plot(
                np.log10(np.asarray(m_chi_arr, dtype=float)[kin_good]),
                np.log10(kin_plot),
                color='magenta', lw=1.8, ls='--',
                label='Kinematic EFT validity',
            )

        lam_unit = unitarity_lambda_curve(operator, m_chi_arr)
        unit_good = np.isfinite(lam_unit) & (lam_unit > 0.0)
        if np.any(unit_good):
            unit_plot = _paper_y_axis_values(
                lam_unit[unit_good], dm_type, operator, c_s=c_s, c_p=c_p, c_phi=c_phi
            )
            ax.plot(
                np.log10(np.asarray(m_chi_arr, dtype=float)[unit_good]),
                np.log10(unit_plot),
                color='0.6', lw=1.4, ls=':',
                label='Unitarity guide',
            )
        
        # Formatting
        ax.set_xlabel(r'$\log_{10}(m_\chi / \mathrm{GeV})$', fontsize=14)
        meta = _operator_metadata(dm_type, operator)
        cpow = meta.get("coefficient_power", None)
        if cpow == 0.5:
            ylabel = r'$\log_{10}(\Lambda / c^{1/2})\ [\mathrm{GeV}]$'
        elif cpow == 1.0 / 3.0:
            ylabel = r'$\log_{10}(\Lambda / c^{1/3})\ [\mathrm{GeV}]$'
        else:
            ylabel = r'$\log_{10}(\Lambda / \mathrm{GeV})$'
        ax.set_ylabel(ylabel, fontsize=14)
        
        suffix = ' (Majorana)' if majorana else ''
        title = f'{dm_type.capitalize()} DM: {operator} operator{suffix}'
        ax.set_title(f'Exclusion from Fermi halo excess\n{title}',
                     fontsize=13, pad=10)
        ax.tick_params(labelsize=11)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.legend(loc='best', fontsize=12, framealpha=0.9)
        
        ax.set_xlim(np.log10(m_chi_arr[0]), np.log10(m_chi_arr[-1]))
        ax.set_ylim(np.log10(lambda_plot_arr[0]), np.log10(lambda_plot_arr[-1]))
        
        plt.tight_layout()
        suffix_file = '_majorana' if majorana else ''
        filename = f'exclusion_curve_{dm_type}_{operator}{suffix_file}.png'
        plt.savefig(filename, dpi=150, bbox_inches='tight', pil_kwargs={'optimize': True}, **current_savefig_kwargs())
        plt.close()
        print(f"Saved: {filename}")
    else:
        print("Warning: No 90% CL exclusion boundary found")


# =============================================================================
# DRIVER: RUN SCANS
# =============================================================================

if __name__ == "__main__":
    
    # Grid over Totani's ROI
    l_grid = np.linspace(-60, 60, 15)
    b_grid = np.concatenate([
        np.linspace(-60, -10, 8),
        np.linspace( 10,  60, 8)
    ])
    
    print("=" * 70)
    print("EFT OPERATOR CONSTRAINTS FROM FERMI HALO EXCESS")
    print("=" * 70)
    
    # ========== SCALAR DM ==========
    print("\n" + "=" * 70)
    print("SCALAR DM: Rayleigh-like operator (c_phi = 1)")
    print("=" * 70)
    
    m_chi_arr_scalar = np.logspace(-6, 20, 50)
    Lambda_arr_scalar = np.logspace(-3, 6, 40)   # 100 GeV to 1 PeV
    
    chi2_scalar = chi2_grid_scan_eft(
        m_chi_arr_scalar, Lambda_arr_scalar, E_BINS_GEV, l_grid, b_grid,
        dm_type="scalar", operator="rayleigh", c_phi=1.0
    )
    
    plot_chi2_contours_eft(m_chi_arr_scalar, Lambda_arr_scalar, chi2_scalar,
                           dm_type="scalar", operator="rayleigh", c_phi=1.0)
    plot_exclusion_curve_eft(m_chi_arr_scalar, Lambda_arr_scalar, chi2_scalar,
                             dm_type="scalar", operator="rayleigh", c_phi=1.0)
    run_naive_fermi_constraints(
        m_chi_arr_scalar,
        Lambda_arr_scalar,
        dip_depth=0.01,
        E_bins=load_fermi_spectrum_energies(),
        dm_type="scalar",
        operator="rayleigh",
        c_phi=1.0,
        majorana=False,
    )
    
    # ========== FERMIONIC DM: RAYLEIGH OPERATOR ==========
    print("\n" + "=" * 70)
    print("FERMIONIC DM: Rayleigh operator (c_s = c_p = 1)")
    print("=" * 70)
    
    m_chi_arr_ferm   = np.logspace(-6, 20, 50)
    Lambda_arr_ferm  = np.logspace(-3,  7, 40)
    
    chi2_ferm_rayleigh = chi2_grid_scan_eft(
        m_chi_arr_ferm, Lambda_arr_ferm, E_BINS_GEV, l_grid, b_grid,
        dm_type="fermionic", operator="rayleigh_full", c_s=1.0, c_p=1.0, majorana=False
    )
    
    plot_chi2_contours_eft(m_chi_arr_ferm, Lambda_arr_ferm, chi2_ferm_rayleigh,
                           dm_type="fermionic", operator="rayleigh_full",
                           c_s=1.0, c_p=1.0, majorana=False)
    plot_exclusion_curve_eft(m_chi_arr_ferm, Lambda_arr_ferm, chi2_ferm_rayleigh,
                             dm_type="fermionic", operator="rayleigh_full", majorana=False)
    run_naive_fermi_constraints(
        m_chi_arr_ferm,
        Lambda_arr_ferm,
        dip_depth=0.01,
        E_bins=load_fermi_spectrum_energies(),
        dm_type="fermionic",
        operator="rayleigh_full",
        c_s=1.0,
        c_p=1.0,
        majorana=False,
    )

    print("\n" + "=" * 70)
    print("FERMIONIC DM: Rayleigh-even")
    print("=" * 70)
    chi2_ferm_rayleigh_even = chi2_grid_scan_eft(
        m_chi_arr_ferm, Lambda_arr_ferm, E_BINS_GEV, l_grid, b_grid,
        dm_type="fermionic", operator="rayleigh_even", c_s=1.0, c_p=0.0, majorana=False
    )
    plot_chi2_contours_eft(m_chi_arr_ferm, Lambda_arr_ferm, chi2_ferm_rayleigh_even,
                        dm_type="fermionic", operator="rayleigh_even",
                        c_s=1.0, c_p=0.0, majorana=False)
    plot_exclusion_curve_eft(
        m_chi_arr_ferm, Lambda_arr_ferm, chi2_ferm_rayleigh_even,
        dm_type="fermionic", operator="rayleigh_even", c_s=1.0, c_p=0.0, majorana=False
    )
    run_naive_fermi_constraints(
        m_chi_arr_ferm,
        Lambda_arr_ferm,
        dip_depth=0.01,
        E_bins=load_fermi_spectrum_energies(),
        dm_type="fermionic",
        operator="rayleigh_even",
        c_s=1.0,
        c_p=0.0,
        majorana=False,
    )

    print("\n" + "=" * 70)
    print("FERMIONIC DM: Rayleigh-odd")
    print("=" * 70)
    chi2_ferm_rayleigh_odd = chi2_grid_scan_eft(
        m_chi_arr_ferm, Lambda_arr_ferm, E_BINS_GEV, l_grid, b_grid,
        dm_type="fermionic", operator="rayleigh_odd", c_s=0.0, c_p=1.0, majorana=False
    )
    plot_chi2_contours_eft(
        m_chi_arr_ferm, Lambda_arr_ferm, chi2_ferm_rayleigh_odd,
        dm_type="fermionic", operator="rayleigh_odd", c_s=0.0, c_p=1.0, majorana=False
    )
    plot_exclusion_curve_eft(
        m_chi_arr_ferm, Lambda_arr_ferm, chi2_ferm_rayleigh_odd,
        dm_type="fermionic", operator="rayleigh_odd", c_s=0.0, c_p=1.0, majorana=False
    )
    run_naive_fermi_constraints(
        m_chi_arr_ferm,
        Lambda_arr_ferm,
        dip_depth=0.01,
        E_bins=load_fermi_spectrum_energies(),
        dm_type="fermionic",
        operator="rayleigh_odd",
        c_s=0.0,
        c_p=1.0,
        majorana=False,
    )
    
    # ========== FERMIONIC DM: MAGNETIC DIPOLE ==========
    print("\n" + "=" * 70)
    print("FERMIONIC DM: Magnetic dipole (c_s = 1)")
    print("=" * 70)
    
    Lambda_arr_dipole = np.logspace(-3,  7, 40)  # 1 GeV to 10 TeV
    
    chi2_ferm_dipole = chi2_grid_scan_eft(
        m_chi_arr_ferm, Lambda_arr_dipole, E_BINS_GEV, l_grid, b_grid,
        dm_type="fermionic", operator="dipole_magnetic", c_s=1.0, c_p=0.0, majorana=False
    )
    
    plot_chi2_contours_eft(m_chi_arr_ferm, Lambda_arr_dipole, chi2_ferm_dipole,
                           dm_type="fermionic", operator="dipole_magnetic",
                           c_s=1.0, c_p=0.0, majorana=False)
    plot_exclusion_curve_eft(m_chi_arr_ferm, Lambda_arr_dipole, chi2_ferm_dipole,
                             dm_type="fermionic", operator="dipole_magnetic",
                             c_s=1.0, c_p=0.0, majorana=False)

    print("\n" + "=" * 70)
    print("FERMIONIC DM: Electric dipole (c_p = 1)")
    print("=" * 70)
    chi2_ferm_edm = chi2_grid_scan_eft(
        m_chi_arr_ferm, Lambda_arr_dipole, E_BINS_GEV, l_grid, b_grid,
        dm_type="fermionic", operator="dipole_electric", c_s=0.0, c_p=1.0, majorana=False
    )
    plot_chi2_contours_eft(
        m_chi_arr_ferm, Lambda_arr_dipole, chi2_ferm_edm,
        dm_type="fermionic", operator="dipole_electric",
        c_s=0.0, c_p=1.0, majorana=False
    )
    plot_exclusion_curve_eft(
        m_chi_arr_ferm, Lambda_arr_dipole, chi2_ferm_edm,
        dm_type="fermionic", operator="dipole_electric",
        c_s=0.0, c_p=1.0, majorana=False
    )

    print("\n" + "=" * 70)
    print("FERMIONIC DM: Charge radius (c_s = 1)")
    print("=" * 70)
    chi2_ferm_cr = chi2_grid_scan_eft(
        m_chi_arr_ferm, Lambda_arr_dipole, E_BINS_GEV, l_grid, b_grid,
        dm_type="fermionic", operator="charge_radius", c_s=1.0, c_p=0.0, majorana=False
    )
    plot_chi2_contours_eft(
        m_chi_arr_ferm, Lambda_arr_dipole, chi2_ferm_cr,
        dm_type="fermionic", operator="charge_radius",
        c_s=1.0, c_p=0.0, majorana=False
    )
    plot_exclusion_curve_eft(
        m_chi_arr_ferm, Lambda_arr_dipole, chi2_ferm_cr,
        dm_type="fermionic", operator="charge_radius",
        c_s=1.0, c_p=0.0, majorana=False
    )

    print("\n" + "=" * 70)
    print("FERMIONIC DM: Anapole (c_p = 1)")
    print("=" * 70)
    chi2_ferm_anapole = chi2_grid_scan_eft(
        m_chi_arr_ferm, Lambda_arr_dipole, E_BINS_GEV, l_grid, b_grid,
        dm_type="fermionic", operator="anapole", c_s=0.0, c_p=1.0, majorana=False
    )
    plot_chi2_contours_eft(
        m_chi_arr_ferm, Lambda_arr_dipole, chi2_ferm_anapole,
        dm_type="fermionic", operator="anapole",
        c_s=0.0, c_p=1.0, majorana=False
    )
    plot_exclusion_curve_eft(
        m_chi_arr_ferm, Lambda_arr_dipole, chi2_ferm_anapole,
        dm_type="fermionic", operator="anapole",
        c_s=0.0, c_p=1.0, majorana=False
    )

    E_bins_fermi = load_fermi_spectrum_energies()
    run_naive_fermi_constraints(
        m_chi_arr_ferm,
        Lambda_arr_dipole,
        dip_depth=0.01,
        E_bins=E_bins_fermi,
        dm_type="fermionic",
        operator="dipole_magnetic",
        c_s=1.0,
        c_p=0.0,
        majorana=False,
    )
    run_naive_fermi_constraints(
        m_chi_arr_ferm,
        Lambda_arr_dipole,
        dip_depth=0.01,
        E_bins=E_bins_fermi,
        dm_type="fermionic",
        operator="dipole_electric",
        c_s=0.0,
        c_p=1.0,
        majorana=False,
    )
    run_naive_fermi_constraints(
        m_chi_arr_ferm,
        Lambda_arr_dipole,
        dip_depth=0.01,
        E_bins=E_bins_fermi,
        dm_type="fermionic",
        operator="charge_radius",
        c_s=1.0,
        c_p=0.0,
        majorana=False,
    )
    run_naive_fermi_constraints(
        m_chi_arr_ferm,
        Lambda_arr_dipole,
        dip_depth=0.01,
        E_bins=E_bins_fermi,
        dm_type="fermionic",
        operator="anapole",
        c_s=0.0,
        c_p=1.0,
        majorana=False,
    )

    # ========== MAJORANA FERMIONIC DM ==========
    print("\n" + "=" * 70)
    print("MAJORANA FERMIONIC DM: Rayleigh-even")
    print("=" * 70)
    chi2_majorana_rayleigh_even = chi2_grid_scan_eft(
        m_chi_arr_ferm, Lambda_arr_ferm, E_BINS_GEV, l_grid, b_grid,
        dm_type="fermionic", operator="rayleigh_even", c_s=1.0, c_p=0.0, majorana=True
    )
    plot_chi2_contours_eft(
        m_chi_arr_ferm, Lambda_arr_ferm, chi2_majorana_rayleigh_even,
        dm_type="fermionic", operator="rayleigh_even", c_s=1.0, c_p=0.0, majorana=True
    )
    plot_exclusion_curve_eft(
        m_chi_arr_ferm, Lambda_arr_ferm, chi2_majorana_rayleigh_even,
        dm_type="fermionic", operator="rayleigh_even", c_s=1.0, c_p=0.0, majorana=True
    )
    run_naive_fermi_constraints(
        m_chi_arr_ferm,
        Lambda_arr_ferm,
        dip_depth=0.01,
        E_bins=load_fermi_spectrum_energies(),
        dm_type="fermionic",
        operator="rayleigh_even",
        c_s=1.0,
        c_p=0.0,
        majorana=True,
    )

    print("\n" + "=" * 70)
    print("MAJORANA FERMIONIC DM: Rayleigh-odd")
    print("=" * 70)
    chi2_majorana_rayleigh_odd = chi2_grid_scan_eft(
        m_chi_arr_ferm, Lambda_arr_ferm, E_BINS_GEV, l_grid, b_grid,
        dm_type="fermionic", operator="rayleigh_odd", c_s=0.0, c_p=1.0, majorana=True
    )
    plot_chi2_contours_eft(
        m_chi_arr_ferm, Lambda_arr_ferm, chi2_majorana_rayleigh_odd,
        dm_type="fermionic", operator="rayleigh_odd", c_s=0.0, c_p=1.0, majorana=True
    )
    plot_exclusion_curve_eft(
        m_chi_arr_ferm, Lambda_arr_ferm, chi2_majorana_rayleigh_odd,
        dm_type="fermionic", operator="rayleigh_odd", c_s=0.0, c_p=1.0, majorana=True
    )
    run_naive_fermi_constraints(
        m_chi_arr_ferm,
        Lambda_arr_ferm,
        dip_depth=0.01,
        E_bins=load_fermi_spectrum_energies(),
        dm_type="fermionic",
        operator="rayleigh_odd",
        c_s=0.0,
        c_p=1.0,
        majorana=True,
    )

    print("\n" + "=" * 70)
    print("MAJORANA FERMIONIC DM: Anapole")
    print("=" * 70)
    chi2_majorana_anapole = chi2_grid_scan_eft(
        m_chi_arr_ferm, Lambda_arr_dipole, E_BINS_GEV, l_grid, b_grid,
        dm_type="fermionic", operator="anapole", c_s=0.0, c_p=1.0, majorana=True
    )
    plot_chi2_contours_eft(
        m_chi_arr_ferm, Lambda_arr_dipole, chi2_majorana_anapole,
        dm_type="fermionic", operator="anapole", c_s=0.0, c_p=1.0, majorana=True
    )
    plot_exclusion_curve_eft(
        m_chi_arr_ferm, Lambda_arr_dipole, chi2_majorana_anapole,
        dm_type="fermionic", operator="anapole", c_s=0.0, c_p=1.0, majorana=True
    )

    run_naive_fermi_constraints(
        m_chi_arr_ferm,
        Lambda_arr_dipole,
        dip_depth=0.01,
        E_bins=E_bins_fermi,
        dm_type="fermionic",
        operator="anapole",
        c_s=0.0,
        c_p=1.0,
        majorana=True,
    )

    m_chi_arr_scalar = np.logspace(-6, 20, 20)
    Lambda_arr_scalar = np.logspace(-3, 6, 15)
    run_naive_fermi_constraints(
        m_chi_arr_scalar,
        Lambda_arr_scalar,
        dip_depth=0.01,
        E_bins=E_bins_fermi,
        dm_type="scalar",
        operator="rayleigh",
        c_phi=1.0,
    )
    
    print("\n" + "=" * 70)
    print("ALL SCANS COMPLETE (INCLUDING MAJORANA DM)")
    print("=" * 70)
