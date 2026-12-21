#!/usr/bin/env python3
"""
Data-driven DM-photon scattering limits from the Totani_paper_check MCMC halo spectrum.

This replaces the old hand-digitized PHI_TOTANI/SIGMA_TOTANI arrays with the
halo-component posterior spectrum stored in Totani_paper_check/mcmc results.

Important scope
---------------
These products are halo-component transfer limits. They apply photon-DM
scattering to the extracted NFW/PPPC halo component only, not to the full
gamma-ray sky. That is useful as a template-space distortion test, but a fully
physical calculation should propagate every photon component with its own
geometry. spectral_reshaping.PhotonTransferComponent and
transfer_photon_components are the scaffold for that next step.

Two limit definitions are produced:

  raw_attenuation
      Phi_obs(E) = Phi_source(E) exp[-tau(E)].
      No angular/energy redistribution is added.

  halo_component_reshaping
      Phi_obs(E) = surviving flux + one-scatter in-scatter flux from the
      redistribution kernel in spectral_reshaping.py.

The default source model is "halo": the intrinsic source spectrum is set equal
to the MCMC-derived halo spectrum and the normalization is held fixed. This is a
model-independent distortion/preservation limit. For annihilation-model limits,
use --source pppc --channel ... --ann-mass ..., which fits the PPPC template
normalization at every scattering point.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
_WORKSPACE = _ROOT.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_WORKSPACE))

from core.attenuation_eft import (  # noqa: E402
    _operator_metadata,
    _paper_y_axis_values,
    extract_90cl_boundary,
)
from core.eft_validity import (  # noqa: E402
    unitarity_lambda_curve as shared_unitarity_lambda_curve,
    validity_mask as shared_validity_mask,
)
from helpers.trinity_plotting import save_figure, set_plot_style  # noqa: E402
from core.spectral_reshaping import (  # noqa: E402
    ReshapingConfig,
    clip_boundary_to_removal_support,
    pppc_energy_flux_template,
    scan_reshaping_chi2,
    smooth_nfw_sigma_v_from_norm,
)
from core.spectrum_source import (  # noqa: E402
    SpectrumSource,
    load_spectrum_source,
    wrap_halo_as_source,
)
from core.totani_data_loader import _MCMC_DIRS, load_halo_spectrum  # noqa: E402
from core.units import msun_kpc3_to_gev_cm3  # noqa: E402


OUTDIR = _ROOT / "constraint_boundaries"
PLOTDIR = _ROOT / "plots"

RUN_ALL_SPECS = [
    dict(dm_type="fermionic", operator="dipole_magnetic", majorana=False),
    dict(dm_type="fermionic", operator="dipole_electric", majorana=False),
    dict(dm_type="fermionic", operator="charge_radius", majorana=False),
    dict(dm_type="fermionic", operator="anapole", majorana=False),
    dict(dm_type="fermionic", operator="anapole", majorana=True),
    dict(dm_type="fermionic", operator="rayleigh_full", majorana=False),
    dict(dm_type="fermionic", operator="rayleigh_full", majorana=True),
    dict(dm_type="fermionic", operator="rayleigh_even", majorana=False),
    dict(dm_type="fermionic", operator="rayleigh_odd", majorana=False),
    dict(dm_type="fermionic", operator="rayleigh_even", majorana=True),
    dict(dm_type="fermionic", operator="rayleigh_odd", majorana=True),
    dict(dm_type="scalar", operator="scalar_rayleigh", majorana=False),
]

MAJORANA_FORBIDDEN = {"dipole_magnetic", "dipole_electric", "charge_radius"}


def get_s_max_lab_dmrest(mchi: float, omega_max: float) -> float:
    mchi = np.asarray(mchi, dtype=float)
    return mchi**2 + 2.0 * mchi * float(omega_max)


def get_t_abs_max_lab_dmrest(mchi: float, omega_max: float) -> float:
    mchi = np.asarray(mchi, dtype=float)
    denom = 1.0 + (2.0 * float(omega_max) / mchi)
    return 4.0 * float(omega_max)**2 / denom


def eft_validity_mask(
    mchi_grid: np.ndarray,
    lambda_grid: np.ndarray,
    *,
    omega_max: float,
    eft_kinematic_factor: float,
) -> np.ndarray:
    mchi_grid = np.asarray(mchi_grid, dtype=float)
    lambda_grid = np.asarray(lambda_grid, dtype=float)
    q2_max = np.maximum(
        get_s_max_lab_dmrest(mchi_grid[:, None], omega_max),
        get_t_abs_max_lab_dmrest(mchi_grid[:, None], omega_max),
    )
    return (lambda_grid[None, :] ** 2) >= (float(eft_kinematic_factor) * q2_max)


def unitarity_lambda_curve(operator: str, mchi_grid: np.ndarray) -> np.ndarray:
    mchi_grid = np.asarray(mchi_grid, dtype=float)
    xgrid = np.where(mchi_grid > 0.0, mchi_grid, np.nan)
    if operator in ("dipole_magnetic", "dipole_electric"):
        return np.sqrt(16.0 * np.pi * xgrid)
    if operator in ("charge_radius", "anapole"):
        return (16.0 * np.pi * xgrid**2) ** 0.25
    # scalar_rayleigh is Lambda^-2 (lambda_power_in_cross_section=4) and must
    # NOT fall through to this dimension-7 branch by substring match.
    if str(operator) == "scalar_rayleigh":
        return (16.0 * np.pi * xgrid**2) ** 0.25
    if "rayleigh" in str(operator):
        return (128.0 * np.pi**2 * xgrid**2) ** (1.0 / 6.0)
    return np.full_like(xgrid, np.nan)


def validity_masks(args, energy_bins: np.ndarray) -> dict[str, np.ndarray]:
    omega_max = float(np.max(np.asarray(energy_bins, dtype=float)))
    eft_mask = shared_validity_mask(
        args.operator,
        args.m_chi_grid,
        args.lambda_grid,
        omega_max=omega_max,
        dm_type=args.dm_type,
        eft_kinematic_factor=float(args.eft_kinematic_factor),
        require_lambda_gt_mdm=bool(args.require_lambda_gt_mdm),
        include_kinematic=True,
        include_unitarity=False,
    )
    lam_unit = shared_unitarity_lambda_curve(args.operator, args.m_chi_grid)
    unitary_mask = args.lambda_grid[None, :] >= lam_unit[:, None]
    if bool(args.require_lambda_gt_mdm):
        unitary_mask &= args.lambda_grid[None, :] > args.m_chi_grid[:, None]
    return {
        "omega_max": omega_max,
        "eft_mask": np.asarray(eft_mask, dtype=bool),
        "unitary_mask": np.asarray(unitary_mask, dtype=bool),
        "combined_mask": np.asarray(eft_mask & unitary_mask, dtype=bool),
        "lam_unit": lam_unit,
    }


def masked_chi2_grid(chi2_grid: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    chi2_grid = np.asarray(chi2_grid, dtype=float)
    out = np.array(chi2_grid, copy=True)
    out[~np.asarray(valid_mask, dtype=bool)] = np.nan
    return out


def operator_couplings(operator: str, dm_type: str) -> tuple[float, float, float]:
    """Return the one-coefficient-at-a-time convention used by the overlay scripts."""
    if dm_type == "scalar" or operator in ("scalar_rayleigh", "rayleigh"):
        return 0.0, 0.0, 1.0
    if operator in ("dipole_magnetic", "charge_radius", "rayleigh_even"):
        return 1.0, 0.0, 1.0
    if operator in ("dipole_electric", "anapole", "rayleigh_odd"):
        return 0.0, 1.0, 1.0
    if operator == "rayleigh_full":
        return 1.0, 1.0, 1.0
    return 1.0, 0.0, 1.0


def scalar_str(value) -> str:
    arr = np.asarray(value)
    return str(arr.item()) if arr.shape == () else str(value)


def finite_float32(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=float)
    arr = np.where(np.isfinite(arr), arr, np.nan)
    return arr.astype(np.float32)


def normalize_operator_choice(args) -> None:
    requested = str(args.operator)
    args.requested_operator = requested
    if args.dm_type == "fermionic" and bool(args.majorana) and requested == "charge_radius":
        print(
            "  [note] Majorana 'charge_radius' is being interpreted as the axial charge radius,"
            " i.e. the anapole operator, for the scattering run."
        )
        args.operator = "anapole"


def validate_operator_choice(args) -> None:
    if args.dm_type != "fermionic" or not bool(args.majorana):
        return
    if args.operator in MAJORANA_FORBIDDEN:
        allowed = "anapole, rayleigh_full, rayleigh_even, rayleigh_odd"
        raise ValueError(
            f"Operator '{args.operator}' vanishes for Majorana DM in this EFT setup. "
            f"Use one of: {allowed}."
        )


def source_spectrum(args, spectrum):
    """Build the intrinsic spectrum used before scattering.

    Two modes:

    * ``--source measured`` (aliases: ``halo``) — use the dataset's own measured
      spectrum ``spectrum.phi`` as the intrinsic pre-scattering template with the
      normalisation held fixed. This is a distortion-preservation test: which
      scattering models leave the measured spectrum's shape intact? Sensible when
      the dataset is a real detection (halo posterior, IGRB); degenerate when the
      dataset is null-like (dSph SED), in which case the profile fit trivially
      absorbs any τ by driving the intrinsic normalisation to zero.

    * ``--source pppc --channel X --ann-mass M`` — assume the observed dataset is
      sourced by DM annihilation with a PPPC(m_ann, channel) spectrum, then ask
      whether scattering-attenuated propagation reshapes it enough to be
      inconsistent with the measurement. This is the two-component dark-sector
      scenario (heavy annihilator + light scatterer) and the natural analogue
      of the standard Fermi-LAT dSph annihilation analyses for datasets whose
      SEDs are consistent with null. The intrinsic normalisation is analytically
      profiled at each grid point.

    Works uniformly for every dataset that presents a :class:`SpectrumSource`.
    """
    src_kind = str(args.source).lower()
    if src_kind in ("halo", "measured"):
        return spectrum.phi.copy(), f"measured spectrum ({spectrum.source_label})", False, None

    table = args.pppc_gamma_table
    source = pppc_energy_flux_template(
        spectrum.E_bins_GeV,
        args.ann_mass,
        channel=args.channel,
        table_path=table,
        normalise=False,
    )
    sigmav_ref = smooth_nfw_sigma_v_from_norm(1.0, args.ann_mass,
                                              density_constant=getattr(args, "density_constant", "standard"))
    label = f"PPPC {args.channel}, m_ann={args.ann_mass:g} GeV"
    return source, label, True, sigmav_ref


def _column_K_used(args, spectrum) -> float:
    """The column prefactor K [GeV/cm^2] this run's tau used, for the output record."""
    if spectrum.tau_prefactor_K is not None:
        return float(spectrum.tau_prefactor_K)
    from core.attenuation_eft import roi_tau_prefactor
    from core.spectral_reshaping import ReshapingConfig
    import dataclasses
    grids = {f.name: f.default_factory() for f in dataclasses.fields(ReshapingConfig)
             if f.name in ("l_grid", "b_grid")}
    dc = getattr(args, "density_constant", "standard")
    if args.column_model == "full_v1":
        return roi_tau_prefactor(grids["l_grid"], grids["b_grid"], column="full", power=2.0,
                                 density_constant=dc)
    return roi_tau_prefactor(grids["l_grid"], grids["b_grid"], column="cospatial",
                             power=float(args.emissivity_power),
                             weighting=_column_weighting(args, spectrum), density_constant=dc)


def _column_weighting(args, spectrum) -> str:
    """Sightline weighting of the column this run used, for the output record."""
    if spectrum.tau_prefactor_K is not None:
        return "override"
    if args.column_model == "full_v1":
        return "v1_nodes"
    return "uniform" if args.column_model == "cospatial_unweighted" else "solid_angle"


def save_boundary(
    *,
    boundary: np.ndarray,
    args,
    model_kind: str,
    source_label: str,
    halo,
    spectrum: SpectrumSource,
    chi2_grid: np.ndarray,
    norm_grid: np.ndarray,
    tau_grid: np.ndarray,
    valid_mask: np.ndarray,
    validity_meta: dict,
    extra_meta: dict | None = None,
) -> Path | None:
    if boundary.size == 0:
        print(f"  [WARN] No {model_kind} 90% CL contour found.")
        return None

    outdir = Path(args.out_dir) if getattr(args, "out_dir", None) else OUTDIR
    outdir.mkdir(parents=True, exist_ok=True)
    suffix = "_majorana" if args.majorana else ""

    # Filename convention:
    #   halo/measured  → mcmc_{halo_profile}_halo_{model_kind}_..._90cl.npz  (unchanged legacy)
    #   halo/pppc      → mcmc_{halo_profile}_pppc_{ch}_mann{m}_..._90cl.npz  (unchanged legacy)
    #   dsph/measured  → dsph_{selection}_measured_..._90cl.npz
    #   dsph/pppc      → dsph_{selection}_pppc_{ch}_mann{m}_..._90cl.npz
    #   igrb/measured  → igrb_ackermann2015a_measured_..._90cl.npz
    #   igrb/pppc      → igrb_ackermann2015a_pppc_{ch}_mann{m}_..._90cl.npz
    src_kind = str(args.source).lower()
    if src_kind in ("halo", "measured"):
        source_tag = "halo" if args.dataset == "halo" else "measured"
    else:  # pppc
        source_tag = f"pppc_{args.channel}_mann{args.ann_mass:g}"

    if args.dataset == "halo":
        stem = f"mcmc_{args.halo_profile}_{source_tag}"
    elif args.dataset == "igrb":
        stem = f"igrb_ackermann2015a_{source_tag}"
    elif args.dataset == "dsph":
        sel = str(args.dsph_selection).replace(",", "_").replace(" ", "")
        stem = f"dsph_{sel}_{source_tag}"
    else:
        stem = f"{args.dataset}_{source_tag}"

    # --out-suffix lets a variant run (e.g. profiled-normalisation) be written
    # alongside the production grids instead of overwriting them.
    out_suffix = getattr(args, "out_suffix", "") or ""
    out = outdir / (
        f"{stem}_{model_kind}_"
        f"{args.dm_type}_{args.operator}{suffix}{out_suffix}_90cl.npz"
    )

    lambda_raw = boundary[:, 1]
    lambda_plot = _paper_y_axis_values(
        lambda_raw,
        args.dm_type,
        args.operator,
        c_s=args.c_s,
        c_p=args.c_p,
        c_phi=args.c_phi,
    )
    meta = _operator_metadata(args.dm_type, args.operator)
    valid_chi2 = chi2_grid[np.isfinite(chi2_grid)]
    chi2_min = float(np.min(valid_chi2)) if valid_chi2.size else np.nan
    tau_max_grid = np.nanmax(tau_grid, axis=2) if tau_grid.ndim == 3 else np.full_like(chi2_grid, np.nan)

    np.savez_compressed(
        out,
        mchi_GeV=boundary[:, 0].astype(np.float32),
        lambda_GeV=lambda_raw.astype(np.float32),
        lambda_plot_GeV=lambda_plot.astype(np.float32),
        chi2_grid=finite_float32(chi2_grid),
        norm_grid=finite_float32(norm_grid),
        tau_max_grid=finite_float32(tau_max_grid),
        grid_mchi_GeV=args.m_chi_grid.astype(np.float32),
        grid_lambda_GeV=args.lambda_grid.astype(np.float32),
        paper_label=meta["paper_label"],
        dm_type=args.dm_type,
        operator=args.operator,
        model_kind=model_kind,
        dataset=args.dataset,
        data_source=spectrum.source_label,
        halo_profile=args.halo_profile if args.dataset == "halo" else "",
        nfw_label=halo.nfw_label if halo is not None else "",
        tau_prefactor_K=np.float32(_column_K_used(args, spectrum)),
        column_model=(str(args.column_model) if spectrum.tau_prefactor_K is None else "override"),
        column_weighting=_column_weighting(args, spectrum),
        density_constant=(str(getattr(args, "density_constant", "standard"))
                          if spectrum.tau_prefactor_K is None else "override"),
        msun_kpc3_to_gev_cm3=np.float64(msun_kpc3_to_gev_cm3(getattr(args, "density_constant", "standard"))),
        source_model=args.source,
        source_label=source_label,
        fit_normalization=bool(args.fit_normalization),
        delta_chi2_threshold=np.float32(args.delta_chi2),
        chi2_min=np.float32(chi2_min),
        chi2_grid_valid=finite_float32(masked_chi2_grid(chi2_grid, valid_mask)),
        eft_valid_mask=np.asarray(validity_meta["eft_mask"], dtype=np.uint8),
        unitary_valid_mask=np.asarray(validity_meta["unitary_mask"], dtype=np.uint8),
        combined_valid_mask=np.asarray(valid_mask, dtype=np.uint8),
        omega_max_for_validity=np.float32(validity_meta["omega_max"]),
        eft_kinematic_factor=np.float32(args.eft_kinematic_factor),
        err_mode=args.err_mode,
        positive_only=bool(not args.include_nonpositive_bins),
        c_s=np.float32(args.c_s),
        c_p=np.float32(args.c_p),
        c_phi=np.float32(args.c_phi),
        majorana=bool(args.majorana),
        max_tau_single_scatter=np.float32(args.max_tau_single_scatter),
        require_lambda_gt_mdm=bool(args.require_lambda_gt_mdm),
        validity_guides="kinematic_eft_and_unitarity",
        boundary_extraction="unfiltered_scan_contour",
        roi_recovery_model=str(args.roi_recovery_model),
        roi_emissivity_power=np.float32(args.emissivity_power),
        sigma_model=str(args.sigma_model),
        kernel_nodes=str(args.kernel_nodes),
        # Bin geometry of the fitted spectrum. Recorded since 2026-09-18: before
        # that f_bin was a hard-coded 0.231 (the halo value) for every dataset
        # and no output said which f had been used.
        f_bin=np.asarray(
            args.bin_geometry["f_bin"] if args.f_bin is None
            else np.full_like(args.bin_geometry["f_bin"], float(args.f_bin)),
            dtype=np.float32),
        f_bin_mode=("derived" if args.f_bin is None else "override"),
        f_bin_median=np.float32(args.bin_geometry["f_bin_median"] if args.f_bin is None
                                else float(args.f_bin)),
        bin_ratio_median=np.float32(args.bin_geometry["bin_ratio_median"]),
        bin_ratio_min=np.float32(args.bin_geometry["bin_ratio_min"]),
        bin_ratio_max=np.float32(args.bin_geometry["bin_ratio_max"]),
        bin_grid_uniform=bool(args.bin_geometry["uniform"]),
        **(extra_meta or {}),
    )
    print(f"  saved {model_kind}: {out}")
    return out


def make_plot(boundaries: dict[str, np.ndarray], args, halo, source_label: str, validity_meta: dict):
    PLOTDIR.mkdir(parents=True, exist_ok=True)
    set_plot_style(style="light", cmap_name="plasma", base_fontsize=13, linewidth=2.0)

    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    colors = {
        "raw_attenuation": "C3",
        "spectral_reshaping": "C0",
        "attenuation_exact": "C2",
        "transport": "C1",
        "transport_aboveband": "C4",
    }
    labels = {
        "raw_attenuation": "Halo-component raw attenuation only",
        "spectral_reshaping": "Halo-component transfer: survival + in-scatter",
        "attenuation_exact": "Attenuation, co-spatial column distribution",
        "transport": "All-order transport, co-spatial column distribution",
        "transport_aboveband": "All-order transport, with sources above the fit band",
    }

    for key, boundary in boundaries.items():
        if boundary is None or boundary.size == 0:
            continue
        y = _paper_y_axis_values(
            boundary[:, 1],
            args.dm_type,
            args.operator,
            c_s=args.c_s,
            c_p=args.c_p,
            c_phi=args.c_phi,
        )
        ax.loglog(boundary[:, 0], y, lw=2.4, color=colors.get(key), label=labels.get(key, key))

    xguide = np.logspace(np.log10(args.m_chi_grid.min()), np.log10(args.m_chi_grid.max()), 300)
    ax.loglog(xguide, xguide, color="0.35", lw=1.1, ls=":", label=r"EFT guide $\Lambda/c^{1/n}=m_\chi$")
    q2_max = np.maximum(
        get_s_max_lab_dmrest(xguide, validity_meta["omega_max"]),
        get_t_abs_max_lab_dmrest(xguide, validity_meta["omega_max"]),
    )
    lam_kin = np.sqrt(float(args.eft_kinematic_factor) * q2_max)
    kin_good = np.isfinite(lam_kin) & (lam_kin > 0.0)
    if np.any(kin_good):
        ax.loglog(xguide[kin_good], lam_kin[kin_good], color="r", lw=1.5, ls="--", label="Kinematic EFT validity")
    lam_unit = np.asarray(validity_meta["lam_unit"], dtype=float)
    unit_good = np.isfinite(lam_unit) & (lam_unit > 0.0)
    if np.any(unit_good):
        ax.loglog(args.m_chi_grid[unit_good], lam_unit[unit_good], color="0.55", lw=1.2, ls=":", label="Unitarity guide")

    meta = _operator_metadata(args.dm_type, args.operator)
    ax.set_xlabel(r"$m_\chi$ [GeV]")
    ax.set_ylabel(r"$\Lambda/(c^{1/n} f_{\rm scat}^{1/p})$ [GeV]")
    ax.set_title(
        f"Halo-component scattering limits: {args.operator}\n"
        f"{args.halo_profile}, source={source_label}"
    )
    ax.text(0.04, 0.95, scalar_str(meta["paper_label"]), transform=ax.transAxes, va="top")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=9)

    source_tag = "halo" if args.source == "halo" else f"pppc_{args.channel}_mann{args.ann_mass:g}"
    suffix = "_majorana" if args.majorana else ""
    outbase = PLOTDIR / (
        f"mcmc_{args.halo_profile}_{source_tag}_limits_"
        f"{args.dm_type}_{args.operator}{suffix}"
    )
    save_figure(fig, str(outbase))
    plt.close(fig)
    print(f"  saved plot: {outbase}.png/.pdf")


def extract_boundary_from_grid(m_grid: np.ndarray, lam_grid: np.ndarray, chi2_grid: np.ndarray, threshold: float):
    if threshold == 4.61:
        return extract_90cl_boundary(m_grid, lam_grid, chi2_grid)

    valid = np.isfinite(chi2_grid)
    if not np.any(valid):
        return np.empty((0, 2))
    shifted = chi2_grid - np.nanmin(chi2_grid) + (4.61 - float(threshold))
    return extract_90cl_boundary(m_grid, lam_grid, shifted)


def parse_args():
    p = argparse.ArgumentParser(
        description="Make raw-attenuation and spectral-reshaping limits using Totani_paper_check MCMC data.",
    )
    p.add_argument(
        "--dataset", default="halo", choices=["halo", "dsph", "igrb"],
        help="Which photon-flux measurement drives the scan. "
             "'halo' = pixel-level Fermi-LAT galactic-centre halo posterior "
             "(unchanged legacy path; requires --halo-profile). "
             "'igrb' = Ackermann+ 2015 isotropic extragalactic background. "
             "'dsph' = McDaniel 2024 dwarf-spheroidal SED stack.",
    )
    p.add_argument("--halo-profile", default="rho2", choices=sorted(_MCMC_DIRS.keys()))
    p.add_argument("--nfw-label", default=None)
    p.add_argument("--counts-path", default=None)
    p.add_argument("--err-mode", default="sym", choices=["sym", "lo", "hi", "max"])
    p.add_argument("--include-nonpositive-bins", action="store_true")
    # Dataset-specific loader options
    p.add_argument("--dsph-root", default=None,
                   help="Path to the McDaniel 2024 dSph release root "
                        "(the directory containing dSphs.csv and dSphs/SEDs/). "
                        "Only used when --dataset=dsph.")
    p.add_argument("--dsph-selection", default="all",
                   help="Which dSphs to combine at the likelihood level. "
                        "'all' or a comma-separated name list. "
                        "Only used when --dataset=dsph.")

    p.add_argument(
        "--source", default="measured", choices=["halo", "measured", "pppc"],
        help="Intrinsic pre-scattering source template. "
             "'measured' (or legacy alias 'halo') = the dataset's own SED "
             "(single-component scattering-only test). "
             "'pppc --channel X --ann-mass M' = assumed DM-annihilation source "
             "(two-component dark-sector: heavy annihilator + light scatterer). "
             "Works for --dataset {halo,dsph,igrb}.",
    )
    p.add_argument("--channel", default="WW")
    p.add_argument("--ann-mass", type=float, default=700.0)
    p.add_argument("--pppc-gamma-table", default=None)

    p.add_argument("--dm-type", default="fermionic", choices=["fermionic", "scalar"])
    p.add_argument("--operator", default="dipole_magnetic")
    p.add_argument("--majorana", action="store_true")
    p.add_argument("--c-s", type=float, default=None)
    p.add_argument("--c-p", type=float, default=None)
    p.add_argument("--c-phi", type=float, default=None)

    p.add_argument("--mchi-min", type=float, default=1e-6)
    p.add_argument("--mchi-max", type=float, default=1e8)
    # 100x100 is the production grid for the paper figures (was 32x32).
    p.add_argument("--nm", type=int, default=100)
    p.add_argument("--lambda-min", type=float, default=1e-3)
    p.add_argument("--lambda-max", type=float, default=1e7)
    p.add_argument("--nl", type=int, default=100)

    p.add_argument("--n-theta", type=int, default=160)
    p.add_argument("--no-roi-weight", action="store_true")
    p.add_argument("--roi-half-angle", type=float, default=60.0)
    p.add_argument("--max-tau-single-scatter", type=float, default=0.3)
    # --- Numerics of the redistribution kernel and the removal cross section.
    # Defaults reproduce every published grid byte for byte; the alternatives
    # are the corrected paths (see core/kinematics.build_redistribution_matrix_exact
    # and core/sigma_closed_form).
    p.add_argument("--kernel-nodes", default="linear_cos",
                   choices=["linear_cos", "exact_u"],
                   help="linear_cos: published linear cos(theta) grid with a hard "
                        "forward cut (column sums up to 1.9997 below ~1 GeV). "
                        "exact_u: analytic per-bin u-intervals, log-u Gauss-Legendre.")
    p.add_argument("--roi-recovery-model", default="cone",
                   choices=["cone", "template", "unity"],
                   help="cone: circular cone of --roi-half-angle (published). "
                        "template: w(theta) computed from the rho^2 template over "
                        "the real box ROI (halo). unity: w == 1, energy migration "
                        "only -- the correct IGRB treatment, since an isotropic "
                        "source against an isotropic scatterer has no boundary to "
                        "be deflected across.")
    p.add_argument("--emissivity-power", type=float, default=None,
                   help="Emissivity power p of the halo template that weights the "
                        "template ROI recovery w(theta). Default: read from "
                        "--halo-profile (rho2 -> 2, rho2.5 -> 2.5) when "
                        "--roi-recovery-model template, else 2. Recorded in the output.")
    p.add_argument("--column-model", default="cospatial", choices=["cospatial", "cospatial_unweighted", "full_v1"],
                   help="Halo dark matter column: 'cospatial' (photons cross only the column "
                        "between their production point and the observer, weighted by the "
                        "halo emissivity rho^p, sightlines weighted by solid angle cos b), "
                        "'cospatial_unweighted' (the same with equal weights on the 15 x 16 "
                        "grid nodes, the previous column) or 'full_v1' (whole sightline, "
                        "rho^2 weight; reproduces arXiv:2608.29546 v1). Recorded in the "
                        "output together with the sightline weighting.")
    p.add_argument("--density-constant", default="standard", choices=["standard", "v1"],
                   help="Msun kpc^-3 to GeV cm^-3 constant of the halo column: 'standard' "
                        "(from CODATA/IAU constants, 3.796434901e-8) or 'v1' (3.817e-8, the v1 "
                        "constant for reproducing the published grids; with --column-model "
                        "full_v1 it reproduces arXiv:2608.29546 v1). Recorded in the output.")
    p.add_argument("--sigma-model", default="linear_grid",
                   choices=["linear_grid", "closed_form"],
                   help="linear_grid: published quadrature. closed_form: analytic "
                        "sigma_tot, no angular grid.")
    p.add_argument("--x-roi", type=float, default=None,
                   help="1-cos(theta_ROI) for the hard-cut removal criterion; "
                        "only used with --sigma-model closed_form.")
    p.add_argument(
        "--f-bin", type=float, default=None,
        help="Override the energy-migration fraction f. Default (unset) derives "
             "it per bin from the loaded spectrum's own bin edges: 0.2305 on the "
             "halo grid (ratio 1.6890), 0.1591 on the IGRB grid (ratio 1.4142). "
             "Pass 0.231 to reproduce grids built before 2026-09-18, when f was "
             "hard-coded to the halo value for every dataset.")
    p.add_argument("--require-lambda-gt-mdm", action="store_true")
    p.add_argument("--delta-chi2", type=float, default=4.61)
    p.add_argument("--eft-kinematic-factor", type=float, default=1.0)
    # Profiling over the source normalisation A. Default None = "use whatever
    # this source kind implies" (measured/halo -> fixed A=1, PPPC -> profiled),
    # which reproduces historical behaviour. Pass either flag to force it.
    p.add_argument(
        "--fit-normalization", dest="fit_normalization", action="store_true",
        default=None,
        help="Profile the test statistic over the source normalisation A "
             "(analytic weighted least squares). Default: on for --source pppc, "
             "off for --source measured/halo.",
    )
    p.add_argument(
        "--no-fit-normalization", dest="fit_normalization", action="store_false",
        help="Hold the source normalisation fixed at A=1.",
    )
    p.add_argument(
        "--out-suffix", default="",
        help="Extra tag inserted before '_90cl' in the output filename, so a "
             "variant run (e.g. --fit-normalization --out-suffix _profnorm) is "
             "written alongside the production grids rather than over them.",
    )
    p.add_argument(
        "--drop-lowest-bins", type=int, default=0,
        help="Drop the N lowest-energy bins of the native grid before fitting. "
             "Counted on the native grid, so it is unaffected by the positivity "
             "and energy-ceiling cuts.",
    )
    p.add_argument(
        "--e-max-fit", type=float, default=200.0,
        help="Photon-energy ceiling [GeV]. Bins above this are dropped from the "
             "fit for every dataset/source, and the EFT-validity omega_max is "
             "recomputed from the surviving bins. Default: no cut (use the "
             "dataset's full band).",
    )
    p.add_argument(
        "--out-dir", default=None,
        help="Directory for the boundary files. Default: constraint_boundaries/ of this checkout.",
    )
    p.add_argument(
        "--arms", nargs="+", default=None, metavar="ARM",
        help="Which arms to compute, space- or comma-separated. Choices: "
             "raw_attenuation and spectral_reshaping (the single-scatter arms; "
             "default when --arms is not given), attenuation_exact (attenuation "
             "averaged over the distribution of the co-spatial column, no in-scatter) "
             "and transport (all-order transport along that column distribution), "
             "and attenuation_mean (attenuation on the mean column of --column-model, "
             "any of its three values; writes *_halo_attenuation_mean_* files). "
             "The two co-spatial arms use the per-mass eigendecomposition, need "
             "--dataset halo --source measured --column-model cospatial "
             "--sigma-model closed_form, and write *_halo_attenuation_exact_* / "
             "*_halo_transport_* files with the same keys as the other arms.",
    )
    p.add_argument(
        "--above-band-sources", action="store_true",
        help="transport arm only: also carry the native bins above --e-max-fit as "
             "sources that can scatter into the fitted band (measured central "
             "values, non-positive set to 0). Recorded in the output; the file "
             "name carries '_aboveband'.",
    )
    p.add_argument(
        "--transport-n-quad", type=int, default=256,
        help="Number of equal-probability nodes of the column distribution used by "
             "the co-spatial arms (default 256).",
    )
    p.add_argument("--run-all", action="store_true", help="Run the standard full operator set instead of a single operator.")
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--quiet", action="store_true")
    p.add_argument(
        "--style",
        default=None,
        help="Plot style: paper, conference/dark_transparent, or conference_light/light_transparent.",
    )
    return p.parse_args()


LEGACY_ARMS = ("raw_attenuation", "spectral_reshaping")
TRANSPORT_ARMS = ("attenuation_exact", "transport")
MEAN_ARM = "attenuation_mean"


def requested_arms(args) -> list[str]:
    """Arms to compute. Without --arms: the two single-scatter arms, as before."""
    raw = getattr(args, "arms", None)
    if not raw:
        return list(LEGACY_ARMS)
    arms = [a for chunk in raw for a in str(chunk).split(",") if a]
    choices = LEGACY_ARMS + TRANSPORT_ARMS + (MEAN_ARM,)
    unknown = [a for a in arms if a not in choices]
    if unknown:
        raise SystemExit(f"--arms: unknown {unknown}; choose from {choices}")
    return list(dict.fromkeys(arms))


def validate_transport_request(args, arms: list[str]) -> None:
    """Refuse a configuration the co-spatial arms are not defined for."""
    from core.transport_cospatial import LAMBDA_POWER

    if getattr(args, "above_band_sources", False) and "transport" not in arms:
        raise SystemExit("--above-band-sources applies to the transport arm only")
    if not any(a in TRANSPORT_ARMS + (MEAN_ARM,) for a in arms):
        return
    problems = []
    if args.dataset != "halo":
        problems.append("--dataset halo")
    if str(args.source).lower() not in ("halo", "measured"):
        problems.append("--source measured")
    if any(a in TRANSPORT_ARMS for a in arms):
        if args.column_model not in ("cospatial", "cospatial_unweighted"):
            problems.append("--column-model cospatial (or cospatial_unweighted)")
    if args.sigma_model != "closed_form":
        problems.append("--sigma-model closed_form")
    if args.operator not in LAMBDA_POWER:
        problems.append(f"an operator in {sorted(LAMBDA_POWER)}")
    if problems:
        raise SystemExit("the co-spatial arms need " + ", ".join(problems))


def run_transport_arms(args, arms, *, spectrum, fit_mask, E, phi_data, err, source):
    """Co-spatial arms on this run's fitted spectrum. Returns (result dict, extra metadata)."""
    import subprocess

    from core.transport_cospatial import scan_transport, source_grid_with_above_band

    if not np.allclose(source, phi_data):
        raise SystemExit("the co-spatial arms take the measured spectrum as the source")
    cfg_kwargs = dict(
        sigma_model=args.sigma_model, kernel_nodes=args.kernel_nodes,
        roi_recovery_model=args.roi_recovery_model, f_bin=args.f_bin, x_roi=args.x_roi,
        n_theta=args.n_theta, apply_roi_weight=not args.no_roi_weight,
        roi_half_angle_deg=args.roi_half_angle,
    )
    kw = {}
    if args.above_band_sources:
        E_src, phi_src, fit = source_grid_with_above_band(
            spectrum.E_bins_GeV, spectrum.phi, fit_mask,
            drop_lowest_bins=int(getattr(args, "drop_lowest_bins", 0)))
        kw = dict(E_src=E_src, phi_src=phi_src, fit=fit)
    result = scan_transport(
        args.m_chi_grid, args.lambda_grid, operator=args.operator, dm_type=args.dm_type,
        majorana=args.majorana, couplings=(args.c_s, args.c_p, args.c_phi), E=E, phi=phi_data,
        err=err, power=float(args.emissivity_power),
        arms=[a for a in arms if a in TRANSPORT_ARMS], fit_normalization=bool(args.fit_normalization),
        cfg_kwargs=cfg_kwargs, n_quad=int(args.transport_n_quad),
        require_lambda_gt_mdm=bool(args.require_lambda_gt_mdm), verbose=not args.quiet,
        column_model=args.column_model, density_constant=getattr(args, "density_constant", "standard"),
        **kw)
    try:
        commit = subprocess.check_output(["git", "-C", str(_ROOT), "rev-parse", "HEAD"],
                                         text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # not a git checkout
        commit = "unknown"
    meta = dict(
        co_spatial_column_distribution=True,
        transport_n_quad=np.int32(args.transport_n_quad),
        column_mean_GeV_cm2=np.float64(result["K_mean"]),
        column_nodes_GeV_cm2=result["nodes"].astype(np.float64),
        column_weights=result["weights"].astype(np.float64),
        above_band_sources=bool(args.above_band_sources),
        source_energies_GeV=np.asarray(result["E_source"], dtype=np.float64),
        source_flux=np.asarray(result["phi_source"], dtype=np.float64),
        source_fit_mask=np.asarray(result["fit_source"], dtype=np.uint8),
        eigenvector_condition_max=np.float64(np.max(result["eig_cond"])),
        tau_max_grid_definition="removal optical depth on the mean co-spatial column",
        single_scatter_cap_applied=False,
        code_commit=commit,
    )
    return result, meta


def run_mean_arm(args, *, fit_mask, E, phi_data, err, source):
    """attenuation_mean on this run's fitted spectrum. Returns (result dict, extra metadata)."""
    import subprocess

    from core.transport_cospatial import scan_attenuation_mean

    if not np.allclose(source, phi_data):
        raise SystemExit("the attenuation_mean arm takes the measured spectrum as the source")
    cfg_kwargs = dict(
        sigma_model=args.sigma_model, kernel_nodes=args.kernel_nodes,
        roi_recovery_model=args.roi_recovery_model, f_bin=args.f_bin, x_roi=args.x_roi,
        n_theta=args.n_theta, apply_roi_weight=not args.no_roi_weight,
        roi_half_angle_deg=args.roi_half_angle,
    )
    result = scan_attenuation_mean(
        args.m_chi_grid, args.lambda_grid, operator=args.operator, dm_type=args.dm_type,
        majorana=args.majorana, couplings=(args.c_s, args.c_p, args.c_phi), E=E, phi=phi_data,
        err=err, power=float(args.emissivity_power), fit_normalization=bool(args.fit_normalization),
        cfg_kwargs=cfg_kwargs, require_lambda_gt_mdm=bool(args.require_lambda_gt_mdm),
        verbose=not args.quiet, column_model=args.column_model,
        density_constant=getattr(args, "density_constant", "standard"))
    try:
        commit = subprocess.check_output(["git", "-C", str(_ROOT), "rev-parse", "HEAD"],
                                         text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # not a git checkout
        commit = "unknown"
    meta = dict(
        co_spatial_column_distribution=False,
        column_mean_GeV_cm2=np.float64(result["K_mean"]),
        tau_max_grid_definition="removal optical depth on the mean column of column_model",
        single_scatter_cap_applied=False,
        code_commit=commit,
    )
    return result, meta


def run_single(args) -> int:
    if getattr(args, "style", None):
        os.environ["TRINITY_PLOT_STYLE"] = args.style
    normalize_operator_choice(args)
    validate_operator_choice(args)
    arms = requested_arms(args)
    validate_transport_request(args, arms)

    cs0, cp0, cphi0 = operator_couplings(args.operator, args.dm_type)
    args.c_s = cs0 if args.c_s is None else float(args.c_s)
    args.c_p = cp0 if args.c_p is None else float(args.c_p)
    args.c_phi = cphi0 if args.c_phi is None else float(args.c_phi)

    args.m_chi_grid = np.logspace(np.log10(args.mchi_min), np.log10(args.mchi_max), args.nm)
    args.lambda_grid = np.logspace(np.log10(args.lambda_min), np.log10(args.lambda_max), args.nl)

    # -------------------------------------------------------------------------
    # Dataset-agnostic spectrum loading
    # -------------------------------------------------------------------------
    # The halo path also keeps its HaloSpectrum object around so PPPC-source
    # scans (which read halo.E_bins_GeV / halo.iso_target_e2) continue to work.
    if args.dataset == "halo":
        halo = load_halo_spectrum(
            _MCMC_DIRS[args.halo_profile],
            nfw_label=args.nfw_label,
            counts_path=args.counts_path,
        )
        spectrum = wrap_halo_as_source(
            halo,
            source_label=f"MCMC halo posterior ({args.halo_profile})",
            err_mode=args.err_mode,
        )
    else:
        halo = None
        spectrum = load_spectrum_source(
            args.dataset,
            dsph_root=args.dsph_root,
            dsph_selection=args.dsph_selection,
        )

    phi_err = spectrum.phi_err_sym
    fit_mask = spectrum.finite_mask
    if not args.include_nonpositive_bins:
        fit_mask = fit_mask & spectrum.positive_mask

    # Optional photon-energy ceiling. Applied to the FIT MASK, so it truncates
    # the data, the errors, the intrinsic source template and the energy grid
    # together -- and because validity_masks() takes omega_max = max(E) of the
    # retained bins, the EFT-validity ceiling is then derived from the same
    # truncated band rather than being asserted separately. Without this the
    # exclusion curves are built from photons the validity guide excludes.
    # Drop the N lowest-energy bins of the NATIVE grid, before any other cut.
    # Counted on the native grid (not on the surviving set) so the meaning does
    # not change when the positivity or energy-ceiling cuts change.
    if int(getattr(args, "drop_lowest_bins", 0)) > 0:
        n_drop = int(args.drop_lowest_bins)
        order = np.argsort(np.asarray(spectrum.E_bins_GeV, dtype=float))
        drop_idx = order[:n_drop]
        keep_low = np.ones_like(fit_mask, dtype=bool)
        keep_low[drop_idx] = False
        dropped_E = np.asarray(spectrum.E_bins_GeV, float)[drop_idx]
        fit_mask = fit_mask & keep_low
        print(f"  low-E cut      : dropped {n_drop} lowest native bin(s) at "
              f"E = {', '.join(f'{e:.3g}' for e in dropped_E)} GeV")

    if args.e_max_fit is not None:
        keep = spectrum.E_bins_GeV <= float(args.e_max_fit)
        n_drop = int((fit_mask & ~keep).sum())
        fit_mask = fit_mask & keep
        if not np.any(fit_mask):
            raise SystemExit(
                f"--e-max-fit {args.e_max_fit} GeV removes every usable bin "
                f"from dataset {args.dataset!r}."
            )
        print(f"  energy ceiling : E <= {float(args.e_max_fit):g} GeV "
              f"({n_drop} bin(s) dropped)")

    E = spectrum.E_bins_GeV[fit_mask]
    phi_data = spectrum.phi[fit_mask]
    err = phi_err[fit_mask]

    # Intrinsic pre-scattering source template. Works uniformly across
    # datasets via the SpectrumSource abstraction:
    #   --source measured (or 'halo') → use the dataset's own SED (default)
    #   --source pppc               → assumed DM-annihilation template
    # See docstring of :func:`source_spectrum` for the physics interpretation
    # of each mode.
    source, source_label, source_fits_norm, sigmav_ref = source_spectrum(args, spectrum)
    source = source[fit_mask]
    # source_spectrum() reports whether this source TYPE normally profiles over
    # the amplitude A: False for the measured/halo templates (the data are their
    # own source, so A is degenerate with the data at tau=0), True for PPPC.
    # That used to be a hard assignment, which meant the measured/halo grids
    # were always computed at A fixed to 1 with no way to ask for profiling.
    # It is now only the DEFAULT: --fit-normalization / --no-fit-normalization
    # override it explicitly. Leaving the flag unset reproduces the previous
    # behaviour exactly, for either source kind.
    if args.fit_normalization is None:
        args.fit_normalization = bool(source_fits_norm)
    else:
        args.fit_normalization = bool(args.fit_normalization)
        if args.fit_normalization != bool(source_fits_norm):
            print(f"  [override] fit_normalization={args.fit_normalization} "
                  f"(default for source={str(args.source).lower()!r} is {bool(source_fits_norm)})")

    print("Data-driven scattering limit setup")
    print(spectrum.summary())
    print(f"  fit bins       : {int(fit_mask.sum())} / {len(fit_mask)}")
    print(f"  source         : {source_label}")
    print(f"  model products : {args.dataset}-component raw_attenuation and spectral_reshaping"
          if not getattr(args, "arms", None) else f"  arms           : {', '.join(arms)}"
          + (" (+ sources above the fit band)" if args.above_band_sources else ""))
    print(f"  scope          : scattering applied to the {args.dataset} line-of-sight column")
    print(f"  normalization  : {'fit analytically' if args.fit_normalization else 'fixed to measured spectrum'}")
    print(f"  validity cut   : Lambda^2 >= {float(args.eft_kinematic_factor):g} max(s_max, |t|_max), plus unitarity guide")
    if sigmav_ref is not None:
        print(f"  PPPC norm=1 maps to <sigma v>={sigmav_ref:.3e} cm^3/s")
    if spectrum.tau_prefactor_K is not None:
        print(f"  tau prefactor  : K = {spectrum.tau_prefactor_K:.3e} GeV/cm^2 (bypassing ROI integration)")

    # Bin geometry of THIS dataset. f_bin sets the removal threshold
    # u_E = f/(1-f) of the attenuation arm and is a property of the binning, so
    # it is derived from the retained bins unless --f-bin overrides it.
    from core.bin_geometry import bin_geometry_summary
    args.bin_geometry = bin_geometry_summary(E)
    _bg = args.bin_geometry
    if args.f_bin is None:
        print(f"  bin geometry   : ratio {_bg['bin_ratio_median']:.6f} "
              f"({'uniform' if _bg['uniform'] else 'non-uniform'}), "
              f"f_bin = {_bg['f_bin_median']:.6f} derived, "
              f"u_E = {_bg['f_bin_median'] / (1 - _bg['f_bin_median']):.6f}")
    else:
        print(f"  bin geometry   : ratio {_bg['bin_ratio_median']:.6f}, "
              f"f_bin = {float(args.f_bin):.6f} OVERRIDE "
              f"(derived value is {_bg['f_bin_median']:.6f})")

    validity_meta = validity_masks(args, E)

    # The template w(theta) is weighted by the halo emissivity, so it must use
    # the profile's own power. Before 2026-09-15 it was fixed at rho^2 for every
    # profile.
    if args.emissivity_power is None:
        if args.dataset == "halo" and args.roi_recovery_model == "template":
            from core.roi_recovery import emissivity_power_for_profile
            args.emissivity_power = emissivity_power_for_profile(args.halo_profile)
        else:
            args.emissivity_power = 2.0
    if args.roi_recovery_model == "template":
        print(f"  ROI recovery   : template w(theta), emissivity power {args.emissivity_power:g}")

    result = None if not any(a in LEGACY_ARMS for a in arms) else scan_reshaping_chi2(
        args.m_chi_grid,
        args.lambda_grid,
        dm_type=args.dm_type,
        operator=args.operator,
        c_s=args.c_s,
        c_p=args.c_p,
        c_phi=args.c_phi,
        majorana=args.majorana,
        E_bins=E,
        phi_0=source,
        phi_data=phi_data,
        phi_err=err,
        n_theta=args.n_theta,
        apply_roi_weight=not args.no_roi_weight,
        roi_half_angle_deg=args.roi_half_angle,
        also_compute_attenuation=True,
        fit_normalization=args.fit_normalization,
        max_tau_single_scatter=args.max_tau_single_scatter,
        require_lambda_gt_mdm=args.require_lambda_gt_mdm,
        tau_prefactor_override=spectrum.tau_prefactor_K,
        kernel_nodes=args.kernel_nodes,
        roi_recovery_model=args.roi_recovery_model,
        roi_emissivity_power=args.emissivity_power,
        column_model=args.column_model,
        density_constant=getattr(args, "density_constant", "standard"),
        sigma_model=args.sigma_model,
        x_roi=args.x_roi,
        f_bin=args.f_bin,
        verbose=not args.quiet,
    )

    boundaries = {}
    model_specs = {
        "raw_attenuation": ("chi2_attenuation", "norm_attenuation"),
        "spectral_reshaping": ("chi2_reshaping", "norm_reshaping"),
    }
    # Template config for the removal-support clip below: one cfg carrying this
    # run's spectrum, operator and removal settings, with m_chi swapped per probe.
    clip_cfg = ReshapingConfig(
        m_chi=1.0, Lambda=1.0, dm_type=args.dm_type, operator=args.operator,
        c_s=args.c_s, c_p=args.c_p, c_phi=args.c_phi, majorana=args.majorana,
        E_bins=E, phi_0=source, phi_data=phi_data, phi_err=err,
        sigma_model=args.sigma_model, kernel_nodes=args.kernel_nodes,
        roi_recovery_model=args.roi_recovery_model,
        roi_emissivity_power=args.emissivity_power,
        column_model=args.column_model,
        density_constant=getattr(args, "density_constant", "standard"),
        tau_prefactor_override=spectrum.tau_prefactor_K,
        f_bin=args.f_bin, x_roi=args.x_roi,
        n_theta=args.n_theta, apply_roi_weight=not args.no_roi_weight,
        roi_half_angle_deg=args.roi_half_angle,
    )
    arm_of = {"raw_attenuation": "attenuation", "spectral_reshaping": "reshaping"}
    for model_kind, (chi_key, norm_key) in model_specs.items():
        if model_kind not in arms:
            continue
        boundary = extract_boundary_from_grid(
            args.m_chi_grid,
            args.lambda_grid,
            result[chi_key],
            args.delta_chi2,
        )
        # Clip where this arm removes nothing at all. Above the energy-migration
        # closure the removal cross section is identically zero at every Lambda,
        # so the contour the extractor draws there -- it interpolates linearly
        # across the mass cell containing the closure and overshoots it by up to
        # one cell -- is not a weak constraint but no constraint. The test is the
        # cross section itself, so it never fires on an arm that keeps angular
        # escape (the halo) or on the reshaping arm, which integrates the full
        # elastic cross section from u = 0.
        n_before = len(boundary)
        boundary, m_limit = clip_boundary_to_removal_support(
            boundary, clip_cfg, arm=arm_of[model_kind])
        if m_limit is not None:
            print(f"  removal closes : {model_kind} tau = 0 above "
                  f"m_chi = {m_limit:.2f} GeV; clipped {n_before - len(boundary)} "
                  f"of {n_before} contour points")
        boundaries[model_kind] = boundary
        save_boundary(
            boundary=boundary,
            args=args,
            model_kind=model_kind,
            source_label=source_label,
            halo=halo,
            spectrum=spectrum,
            chi2_grid=result[chi_key],
            norm_grid=result[norm_key],
            tau_grid=result["tau_grid"],
            valid_mask=validity_meta["combined_mask"],
            validity_meta=validity_meta,
        )

    if any(a in TRANSPORT_ARMS for a in arms):
        t_result, t_meta = run_transport_arms(
            args, arms, spectrum=spectrum, fit_mask=fit_mask, E=E, phi_data=phi_data,
            err=err, source=source)
        for arm in (a for a in TRANSPORT_ARMS if a in arms):
            kind = arm + ("_aboveband" if arm == "transport" and args.above_band_sources else "")
            boundary = extract_boundary_from_grid(
                args.m_chi_grid, args.lambda_grid, t_result[f"chi2_{arm}"], args.delta_chi2)
            # Same clip as the other arms: the attenuation arm removes through
            # the removal cross section, the transport arm through the full elastic one.
            n_before = len(boundary)
            boundary, m_limit = clip_boundary_to_removal_support(
                boundary, clip_cfg, arm="attenuation" if arm == "attenuation_exact" else "reshaping")
            if m_limit is not None:
                print(f"  removal closes : {kind} tau = 0 above "
                      f"m_chi = {m_limit:.2f} GeV; clipped {n_before - len(boundary)} "
                      f"of {n_before} contour points")
            boundaries[kind] = boundary
            save_boundary(
                boundary=boundary,
                args=args,
                model_kind=kind,
                source_label=source_label,
                halo=halo,
                spectrum=spectrum,
                chi2_grid=t_result[f"chi2_{arm}"],
                norm_grid=t_result[f"norm_{arm}"],
                tau_grid=t_result["tau_grid"],
                valid_mask=validity_meta["combined_mask"],
                validity_meta=validity_meta,
                extra_meta=dict(t_meta,
                    chi2_grid_float64=t_result[f"chi2_{arm}"],
                    norm_grid_float64=t_result[f"norm_{arm}"],
                    arm_definition=(
                    "attenuation averaged over the co-spatial column distribution, removal cross section, no in-scatter"
                    if arm == "attenuation_exact" else
                    "all-order energy-flux transport along the co-spatial column distribution, "
                    "full elastic cross section, ROI-weighted kernel")),
            )

    if MEAN_ARM in arms:
        m_result, m_meta = run_mean_arm(
            args, fit_mask=fit_mask, E=E, phi_data=phi_data, err=err, source=source)
        boundary = extract_boundary_from_grid(
            args.m_chi_grid, args.lambda_grid, m_result[f"chi2_{MEAN_ARM}"], args.delta_chi2)
        n_before = len(boundary)
        boundary, m_limit = clip_boundary_to_removal_support(boundary, clip_cfg, arm="attenuation")
        if m_limit is not None:
            print(f"  removal closes : {MEAN_ARM} tau = 0 above "
                  f"m_chi = {m_limit:.2f} GeV; clipped {n_before - len(boundary)} "
                  f"of {n_before} contour points")
        boundaries[MEAN_ARM] = boundary
        save_boundary(
            boundary=boundary,
            args=args,
            model_kind=MEAN_ARM,
            source_label=source_label,
            halo=halo,
            spectrum=spectrum,
            chi2_grid=m_result[f"chi2_{MEAN_ARM}"],
            norm_grid=m_result[f"norm_{MEAN_ARM}"],
            tau_grid=m_result["tau_grid"],
            valid_mask=validity_meta["combined_mask"],
            validity_meta=validity_meta,
            extra_meta=dict(m_meta,
                chi2_grid_float64=m_result[f"chi2_{MEAN_ARM}"],
                norm_grid_float64=m_result[f"norm_{MEAN_ARM}"],
                arm_definition="attenuation on the mean column, removal cross section, no in-scatter"),
        )

    if not args.no_plot and halo is not None:
        make_plot(boundaries, args, halo, source_label, validity_meta)

    return 0


def main():
    args = parse_args()
    if not args.run_all:
        return run_single(args)

    for spec in RUN_ALL_SPECS:
        sub_args = argparse.Namespace(**vars(args))
        sub_args.dm_type = spec["dm_type"]
        sub_args.operator = spec["operator"]
        sub_args.majorana = spec["majorana"]
        sub_args.c_s = None
        sub_args.c_p = None
        sub_args.c_phi = None
        print("")
        print("=" * 72)
        print(
            f"Running {sub_args.dm_type} / {sub_args.operator}"
            + (" / majorana" if sub_args.majorana else "")
        )
        print("=" * 72)
        run_single(sub_args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
