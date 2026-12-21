"""Photon transport for emission co-spatial with the scatterers.

Discrete energy-flux transfer on the analysis grid. Along a column dN
[GeV cm^-2] of dark matter of mass m_chi [GeV],

    dPhi/dN = -A Phi,    A = (1 - K_E) diag(sigma) / m_chi,

with sigma_i [cm^2] the full elastic cross section of bin i and K_E the
energy-flux redistribution kernel, K_E[i, j] = (E_i / E_j) K[i, j]. K is the
photon-number kernel including the ROI recovery weight w(theta) (column sums
<= 1; the deficit is photons deflected out of the ROI or below the grid). This
is the convention of core.spectral_reshaping.apply_single_scatter_transfer,
summed to all orders: the first-order expansion of exp(-N A) is
e^{-tau} + K_E tau e^{-tau} + O(tau^2).

Photons produced at column N from the observer arrive with exp(-N A) Phi_src.
For emission co-spatial with the scatterers the observed spectrum is the
emissivity-weighted average over the ROI,

    Phi_obs = Sum_k P_k exp(-N_k A) Phi_src,

with (N_k, P_k) a quadrature of the emissivity-weighted distribution of N. The
attenuation-only analogue drops K_E and uses the removal cross section.

Every cross section of the scanned operators scales as Lambda^-p (p = 4 for
dimension 5 and 6, p = 6 for dimension 7), so A(Lambda) = Lambda^-p A(1). One
eigendecomposition of the upper-triangular A(1) per mass serves every Lambda
and every column node; points where the eigenvectors are badly conditioned
fall back to scipy.linalg.expm.

Not included: photons scattered into the ROI from outside it, and the
approximation inside w(theta) that displaces a photon by the full scattering
angle.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from scipy.linalg import expm

from core import attenuation_eft as ae

LAMBDA_POWER = {
    "dipole_magnetic": 4, "dipole_electric": 4, "scalar_rayleigh": 4,
    "rayleigh_even": 6, "rayleigh_odd": 6, "rayleigh_full": 6,
}

# ReshapingConfig settings the transport operators are defined for.
DEFAULT_CFG_KWARGS = dict(sigma_model="closed_form", kernel_nodes="exact_u",
                          roi_recovery_model="template")

ARMS = ("attenuation_exact", "transport")
# Attenuation on the mean column of the chosen column model: exp(-tau) with
# tau = K_mean sigma_rem / m_chi. It needs neither the column distribution nor
# the transfer matrix, so it is provided by scan_attenuation_mean, not by
# scan_transport.
MEAN_ARM = "attenuation_mean"
COLUMN_MODELS_MEAN_ARM = ("cospatial", "cospatial_unweighted", "full_v1")


# ---------------------------------------------------------------------------
# Column distribution
# ---------------------------------------------------------------------------

def column_distribution(power: float, l_grid, b_grid, *, n_nodes: int = 4000, n_quad: int = 256,
                        weighting: str = "solid_angle", n_gl: int = ae.ROI_GL_NODES,
                        density_constant: str = "standard"):
    """Emissivity-weighted distribution of the column N between emission point and observer.

    Returns (N_k, P_k): n_quad equal-probability nodes (the conditional mean of N
    within each quantile slice) and their weights (all 1/n_quad). By construction
    Sum P_k N_k equals the co-spatial mean column of roi_tau_prefactor, which uses
    the same sightlines and weights (ae.roi_sightlines): solid-angle (cos b)
    weighting by default, weighting="uniform" for equal weights on the nodes of
    l_grid x b_grid. density_constant selects the Msun kpc^-3 to GeV cm^-3
    constant ("standard" or "v1", core/units.py); the nodes are linear in it.
    """
    vals, wts = [], []
    l_s, b_s, om_s = ae.roi_sightlines(l_grid, b_grid, weighting, n_gl)
    for l, b, om in zip(l_s, b_s, om_s):
        L = ae.los_length_cm(l, b)
        ell = np.concatenate([[0.0], np.geomspace(1e-4 * ae.KPC_TO_CM, L, n_nodes)])
        rho = ae.nfw_density_GeV_cm3(ae.galactocentric_radius_cm(ell, l, b), density_constant)
        n_cum = np.concatenate([[0.0], np.cumsum(0.5 * (rho[1:] + rho[:-1]) * np.diff(ell))])
        eps = rho**power
        # trapezoid weights for Int eps(l) f(N(l)) dl
        dl = np.diff(ell)
        w = np.zeros_like(ell)
        w[:-1] += 0.5 * dl
        w[1:] += 0.5 * dl
        vals.append(n_cum)
        wts.append(om * eps * w)
    vals = np.concatenate(vals)
    wts = np.concatenate(wts)
    order = np.argsort(vals)
    vals, wts = vals[order], wts[order] / wts.sum()
    cdf = np.cumsum(wts)
    edges = np.linspace(0.0, 1.0, n_quad + 1)
    idx = np.searchsorted(cdf, edges[1:-1])
    groups = np.split(np.arange(len(vals)), idx)
    nodes = np.array([np.sum(vals[g] * wts[g]) / np.sum(wts[g]) for g in groups])
    weights = np.array([np.sum(wts[g]) for g in groups])
    return nodes, weights / weights.sum()


# ---------------------------------------------------------------------------
# Transfer operators
# ---------------------------------------------------------------------------

def energy_flux_kernel(K_photon, E_bins):
    K_photon = np.asarray(K_photon, dtype=float)
    E_bins = np.asarray(E_bins, dtype=float)
    return K_photon * (E_bins[:, None] / E_bins[None, :])


def transfer_matrix(sigma_cm2, K_photon, E_bins, m_chi):
    """A per unit column [cm^2 GeV^-1] so that N [GeV cm^-2] * A is dimensionless."""
    s = np.asarray(sigma_cm2, dtype=float) / float(m_chi)
    K_E = energy_flux_kernel(K_photon, E_bins)
    return np.diag(s) - K_E * s[None, :]


def transport(phi_src, A, nodes, weights):
    """Sum_k P_k expm(-N_k A) phi_src."""
    phi_src = np.asarray(phi_src, dtype=float)
    out = np.zeros_like(phi_src)
    for n_k, p_k in zip(nodes, weights):
        out += p_k * (expm(-n_k * A) @ phi_src)
    return out


def attenuation_cospatial(phi_src, sigma_rem_cm2, m_chi, nodes, weights):
    """Attenuation averaged over the column distribution: Sum_k P_k exp(-N_k sigma/m) phi."""
    s = np.asarray(sigma_rem_cm2, dtype=float) / float(m_chi)
    return np.asarray(phi_src, dtype=float) * (np.asarray(weights) @ np.exp(-np.outer(nodes, s)))


def single_scatter_expansion(phi_src, tau, K_photon, E_bins):
    """First-order (single-scatter) spectrum, phi e^-tau + K_E (tau phi e^-tau)."""
    K_E = energy_flux_kernel(K_photon, E_bins)
    phi_src = np.asarray(phi_src, dtype=float)
    tau = np.asarray(tau, dtype=float)
    return phi_src * np.exp(-tau) + K_E @ (tau * phi_src * np.exp(-tau))


# ---------------------------------------------------------------------------
# Independent Monte Carlo (validation only)
# ---------------------------------------------------------------------------

def monte_carlo(phi_src, sigma_cm2, K_photon, E_bins, m_chi, nodes, weights, *,
                n_photons: int = 200_000, seed: int = 20261111):
    """Photon-by-photon transport, independent of the matrix exponential.

    Each photon starts in bin j with probability proportional to its photon
    number phi_src_j / E_j, at a column N drawn from (nodes, weights). It travels
    exponential distances in column with rate sigma_j / m; at each interaction
    it moves to bin i with probability K[i, j] or is lost with probability
    1 - sum_i K[i, j]. Returns the observed energy flux per bin, normalised so
    that the unscattered limit reproduces phi_src.
    """
    rng = np.random.default_rng(seed)
    E = np.asarray(E_bins, dtype=float)
    n_src = np.asarray(phi_src, dtype=float) / E
    p_start = n_src / n_src.sum()
    rate = np.asarray(sigma_cm2, dtype=float) / float(m_chi)
    K = np.asarray(K_photon, dtype=float)
    stay = K.sum(axis=0)
    cum_K = np.cumsum(K, axis=0)
    counts = np.zeros_like(E)
    start = rng.choice(len(E), size=n_photons, p=p_start)
    col = rng.choice(nodes, size=n_photons, p=weights)
    for b0, n_left in zip(start, col):
        b = b0
        while True:
            step = rng.exponential(1.0 / rate[b]) if rate[b] > 0 else np.inf
            if step >= n_left:
                counts[b] += 1
                break
            n_left -= step
            u = rng.random()
            if u >= stay[b]:
                break
            b = int(np.searchsorted(cum_K[:, b], u, side="right"))
    # convert photon counts back to energy flux with the source normalisation
    return counts * E * (n_src.sum() / n_photons)


# ---------------------------------------------------------------------------
# Scan machinery
# ---------------------------------------------------------------------------

def transported_spectra(A0, phi, x):
    """expm(-x A0) phi for an array of x >= 0. Returns ((len(x), nE), eigenvector condition)."""
    lam, V = np.linalg.eig(A0)
    lam, V = lam.real, V.real
    cond = np.linalg.cond(V)
    if np.isfinite(cond) and cond < 1e8:
        c = np.linalg.solve(V, phi)
        return (np.exp(-np.outer(x, lam)) * c[None, :]) @ V.T, cond
    return np.array([expm(-xi * A0) @ phi for xi in x]), cond


def source_grid_with_above_band(E_all, phi_all, fit_mask, *, drop_lowest_bins):
    """Source grid that also carries the bins above the fit ceiling.

    Parameters are the native-grid energies and fluxes and the boolean mask of
    the bins that enter the fit. The lowest ``drop_lowest_bins`` native bins are
    removed. Bins above the fit ceiling then enter only as sources that can
    scatter down into the fitted band; non-positive or non-finite central
    values are set to 0.

    Returns (E_src, phi_src, fit), with ``fit`` the boolean mask of E_src that
    selects the fitted bins.
    """
    E_all = np.asarray(E_all, dtype=float)
    phi_all = np.asarray(phi_all, dtype=float)
    keep = np.ones(len(E_all), dtype=bool)
    keep[np.argsort(E_all)[: int(drop_lowest_bins)]] = False
    E_src = E_all[keep]
    phi_keep = phi_all[keep]
    phi_src = np.where(np.isfinite(phi_keep) & (phi_keep > 0), phi_keep, 0.0)
    fit = np.asarray(fit_mask, dtype=bool)[keep]
    return E_src, phi_src, fit


def _check_density_constant(cfg_kwargs, density_constant):
    """The density constant is set by the argument; a different one in cfg_kwargs is refused."""
    given = (cfg_kwargs or {}).get("density_constant", density_constant)
    if given != density_constant:
        raise ValueError(f"cfg_kwargs density_constant {given!r} differs from density_constant "
                         f"{density_constant!r}; pass it as the argument")


def _config(m_chi, operator, dm_type, majorana, couplings, E, phi, err, power, cfg_kwargs):
    from core.spectral_reshaping import ReshapingConfig

    cs, cp, cphi = couplings
    kw = dict(DEFAULT_CFG_KWARGS)
    kw.update(cfg_kwargs or {})
    column_model = kw.pop("column_model", "cospatial")
    return ReshapingConfig(
        m_chi=float(m_chi), Lambda=1.0, operator=operator, dm_type=dm_type,
        c_s=cs, c_p=cp, c_phi=cphi, majorana=majorana,
        E_bins=E, phi_0=phi, phi_data=phi, phi_err=err,
        roi_emissivity_power=power, column_model=column_model,
        require_lambda_gt_mdm=False, **kw)


def per_mass_operators(m_chi, operator, dm_type, majorana, couplings, E, phi, err, power,
                       cfg_kwargs=None):
    """Return (sigma_rem/m, A0) at Lambda = 1, per (GeV cm^-2) of column."""
    from core.spectral_reshaping import build_kernel, compute_tau_spectrum, roi_column_prefactor

    cfg = _config(m_chi, operator, dm_type, majorana, couplings, E, phi, err, power, cfg_kwargs)
    K = roi_column_prefactor(cfg)
    s_rem = compute_tau_spectrum(cfg, arm="attenuation") / K          # sigma_rem / m
    s_el = compute_tau_spectrum(cfg, arm="reshaping") / K             # sigma_el / m
    K_photon = build_kernel(cfg)
    A0 = np.diag(s_el) - energy_flux_kernel(K_photon, E) * s_el[None, :]
    return s_rem, A0


def chi2_and_norm(model, data, err, *, fit_normalization=True):
    """chi^2 with the source normalisation profiled analytically (or fixed to 1)."""
    from core.spectral_reshaping import best_fit_normalization

    a = 1.0
    if fit_normalization:
        a = best_fit_normalization(model, data, err, np.ones(len(data), dtype=bool))
        if not np.isfinite(a):
            a = 1.0
    return float(np.sum(((a * model - data) / err) ** 2)), float(a)


def scan_transport(
    m_grid, lam_grid, *, operator, dm_type, majorana, couplings, E, phi, err, power,
    arms=ARMS, E_src=None, phi_src=None, fit=None, fit_normalization=True,
    cfg_kwargs=None, l_grid=None, b_grid=None, n_quad=256, n_nodes=4000,
    require_lambda_gt_mdm=False, verbose=False, column_model="cospatial", density_constant="standard",
):
    """(m_chi, Lambda) chi^2 grids for the co-spatial arms.

    ``E, phi, err`` are the fitted bins. ``E_src, phi_src, fit`` optionally give
    a source grid that also holds bins above the fit ceiling (see
    source_grid_with_above_band); ``fit`` selects the fitted bins inside it. The
    attenuation arm has no in-scatter and ignores sources outside the fit.

    Returns a dict with, for each requested arm in ``arms``,
    ``chi2_<arm>`` and ``norm_<arm>`` of shape (len(m_grid), len(lam_grid)),
    plus ``tau_grid`` (len(m_grid), len(lam_grid), nE): the optical depth of the
    removal cross section on the mean co-spatial column, and the column
    distribution (``nodes``, ``weights``).

    ``column_model`` is "cospatial" (sightlines weighted by solid angle, the
    production column) or "cospatial_unweighted" (equal weights on the nodes of
    l_grid x b_grid, the previous column); the mean column and the column
    distribution use the same sightline weighting. ``density_constant`` is the
    Msun kpc^-3 to GeV cm^-3 constant of the column ("standard", or "v1" for
    reproducing results made with the v1 constant).
    """
    from core.spectral_reshaping import ReshapingConfig

    if column_model not in ("cospatial", "cospatial_unweighted"):
        raise ValueError("column_model must be 'cospatial' or 'cospatial_unweighted'")
    weighting = "solid_angle" if column_model == "cospatial" else "uniform"
    _check_density_constant(cfg_kwargs, density_constant)
    cfg_kwargs = {**(cfg_kwargs or {}), "column_model": column_model, "density_constant": density_constant}

    unknown = set(arms) - set(ARMS)
    if unknown:
        raise ValueError(f"unknown transport arm(s) {sorted(unknown)}; choose from {ARMS}")
    if cfg_kwargs is not None and cfg_kwargs.get("sigma_model", "closed_form") != "closed_form":
        raise ValueError("transport arms need sigma_model='closed_form': the legacy quadrature "
                         "returns one cross section for both arms")
    if l_grid is None or b_grid is None:
        defaults = {f.name: f.default_factory() for f in dataclasses.fields(ReshapingConfig)
                    if f.name in ("l_grid", "b_grid")}
        l_grid = defaults["l_grid"] if l_grid is None else l_grid
        b_grid = defaults["b_grid"] if b_grid is None else b_grid

    E = np.asarray(E, dtype=float)
    phi = np.asarray(phi, dtype=float)
    err = np.asarray(err, dtype=float)
    m_grid = np.asarray(m_grid, dtype=float)
    lam_grid = np.asarray(lam_grid, dtype=float)
    shared_grid = E_src is None
    if shared_grid:
        E_src, phi_src, fit = E, phi, np.ones(len(E), dtype=bool)
    else:
        E_src, phi_src, fit = np.asarray(E_src, float), np.asarray(phi_src, float), np.asarray(fit, bool)
        if not (np.allclose(E_src[fit], E) and np.allclose(phi_src[fit], phi)):
            raise ValueError("fitted bins of the source grid differ from the fitted spectrum")

    p = LAMBDA_POWER[operator]
    nodes, w = column_distribution(power, l_grid, b_grid, n_nodes=n_nodes, n_quad=n_quad,
                                  weighting=weighting, density_constant=density_constant)
    K_mean = float(nodes @ w)
    scale = lam_grid ** (-p)
    shape = (len(m_grid), len(lam_grid))
    out = {f"{k}_{a}": np.full(shape, np.nan) for a in arms for k in ("chi2", "norm")}
    tau_grid = np.full(shape + (len(E),), np.nan)
    conds = np.zeros(len(m_grid))

    for i, m in enumerate(m_grid):
        s_rem, A_fit = per_mass_operators(m, operator, dm_type, majorana, couplings, E, phi, err,
                                          power, cfg_kwargs)
        if "transport" in arms:
            if shared_grid:
                A0 = A_fit
            else:
                _, A0 = per_mass_operators(m, operator, dm_type, majorana, couplings, E_src,
                                           np.where(phi_src > 0, phi_src, 1.0), np.ones_like(E_src),
                                           power, cfg_kwargs)
            x = np.outer(scale, nodes).ravel()                          # (nL * nq)
            F, conds[i] = transported_spectra(A0, phi_src, x)
            F = F.reshape(len(lam_grid), len(nodes), len(E_src))
            phi_tr = np.einsum("lke,k->le", F, w)[:, fit]
        if "attenuation_exact" in arms:
            att = np.exp(-np.einsum("l,k,e->lke", scale, nodes, s_rem))
            phi_att = phi[None, :] * np.einsum("lke,k->le", att, w)
        tau_grid[i] = (scale * K_mean)[:, None] * s_rem[None, :]
        for j in range(len(lam_grid)):
            if require_lambda_gt_mdm and lam_grid[j] <= m:
                continue
            if "attenuation_exact" in arms:
                c, a = chi2_and_norm(phi_att[j], phi, err, fit_normalization=fit_normalization)
                out["chi2_attenuation_exact"][i, j], out["norm_attenuation_exact"][i, j] = c, a
            if "transport" in arms:
                c, a = chi2_and_norm(phi_tr[j], phi, err, fit_normalization=fit_normalization)
                out["chi2_transport"][i, j], out["norm_transport"][i, j] = c, a
        if verbose:
            print(f"    m_chi = {m:.3e} GeV  ({i + 1}/{len(m_grid)})", flush=True)

    out.update(tau_grid=tau_grid, eig_cond=conds, nodes=nodes, weights=w, K_mean=K_mean,
               density_constant=density_constant,
               lambda_power=p, emissivity_power=float(power), E_source=E_src, phi_source=phi_src,
               fit_source=fit)
    return out


def scan_attenuation_mean(
    m_grid, lam_grid, *, operator, dm_type, majorana, couplings, E, phi, err, power,
    fit_normalization=True, cfg_kwargs=None, require_lambda_gt_mdm=False, verbose=False,
    column_model="cospatial", density_constant="standard",
):
    """(m_chi, Lambda) chi^2 grid of the attenuation arm on the mean column.

    The model is Phi_obs = Phi exp(-tau), tau = (K_mean / m_chi) sigma_rem(Lambda), with
    the removal cross section of the closed-form operator and the mean column K_mean of
    ``column_model`` ("cospatial" solid-angle weighted, "cospatial_unweighted", or
    "full_v1", the whole sightline column of the first release) and the Msun kpc^-3 to
    GeV cm^-3 constant ``density_constant`` ("standard", or "v1", which with "full_v1"
    reproduces the first release). sigma_rem scales as Lambda^-p, so it is evaluated
    once per mass.

    Returns a dict with ``chi2_attenuation_mean`` and ``norm_attenuation_mean`` of shape
    (len(m_grid), len(lam_grid)), ``tau_grid`` (len(m_grid), len(lam_grid), nE), the mean
    column ``K_mean`` [GeV cm^-2] and ``lambda_power``; ``nodes`` and ``weights`` hold
    the mean column as a single node, so a caller that records the column distribution
    sees a point mass.
    """
    from core.spectral_reshaping import compute_tau_spectrum, roi_column_prefactor

    if column_model not in COLUMN_MODELS_MEAN_ARM:
        raise ValueError(f"column_model must be one of {COLUMN_MODELS_MEAN_ARM}")
    _check_density_constant(cfg_kwargs, density_constant)
    cfg_kwargs = {**(cfg_kwargs or {}), "column_model": column_model, "density_constant": density_constant}
    if cfg_kwargs.get("sigma_model", "closed_form") != "closed_form":
        raise ValueError("the attenuation_mean arm needs sigma_model='closed_form'")
    E = np.asarray(E, dtype=float)
    phi = np.asarray(phi, dtype=float)
    err = np.asarray(err, dtype=float)
    m_grid = np.asarray(m_grid, dtype=float)
    lam_grid = np.asarray(lam_grid, dtype=float)
    p = LAMBDA_POWER[operator]
    scale = lam_grid ** (-p)
    shape = (len(m_grid), len(lam_grid))
    chi2 = np.full(shape, np.nan)
    norm = np.full(shape, np.nan)
    tau_grid = np.full(shape + (len(E),), np.nan)
    K_mean = float(roi_column_prefactor(
        _config(m_grid[0], operator, dm_type, majorana, couplings, E, phi, err, power, cfg_kwargs)))
    for i, m in enumerate(m_grid):
        cfg = _config(m, operator, dm_type, majorana, couplings, E, phi, err, power, cfg_kwargs)
        tau1 = compute_tau_spectrum(cfg, arm="attenuation")            # tau at Lambda = 1
        tau_grid[i] = np.outer(scale, tau1)
        models = phi[None, :] * np.exp(-tau_grid[i])
        for j in range(len(lam_grid)):
            if require_lambda_gt_mdm and lam_grid[j] <= m:
                continue
            chi2[i, j], norm[i, j] = chi2_and_norm(models[j], phi, err,
                                                   fit_normalization=fit_normalization)
        if verbose:
            print(f"    m_chi = {m:.3e} GeV  ({i + 1}/{len(m_grid)})", flush=True)
    return {f"chi2_{MEAN_ARM}": chi2, f"norm_{MEAN_ARM}": norm, "tau_grid": tau_grid,
            "K_mean": K_mean, "density_constant": density_constant, "lambda_power": p, "emissivity_power": float(power),
            "nodes": np.array([K_mean]), "weights": np.array([1.0])}
