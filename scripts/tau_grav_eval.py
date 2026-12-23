"""Graviton-exchange optical depth evaluated from the cross section, for the value quoted in Appendix A of arXiv:2608.29546.

Cross section: tree-level single-graviton exchange between a photon and a heavy scalar of mass m at rest, photon energy omega << m,
helicity-conserving,
    dsigma/dOmega = G^2 m^2 cos^4(theta/2) / sin^4(theta/2),
whose small-angle limit 16 G^2 m^2 / theta^4 reproduces classical light bending (deflection 4 G m / b), as in Bjerrum-Bohr et al.,
PRL 114, 061301 (2015), arXiv:1410.7590. The angular shape (1 - cos theta)^-2 is the one of the gravitational cross section of
Acar et al. (arXiv:2509.20423). The cross section is independent of omega in this limit and grows as m^2, so tau = J sigma / m grows
as m, which is Eq. (tau_grav_scaling).

The total cross section is forward divergent, so a minimum angle is needed. With u = sin^2(theta/2) and dOmega = 4 pi du,
    sigma(theta > theta_min) = 4 pi G^2 m^2 [1/u0 - 2 ln(1/u0) - u0],   u0 = sin^2(theta_min/2).
Two minimum-angle choices are reported:
  1. the energy-loss removal of Eq. (removal_criterion), x_E = (m/omega) f/(1-f) with x = 1 - cos theta. For m above a few TeV,
     x_E > 2 at every photon energy of the band, so no scattering angle removes a photon from its bin and tau = 0;
  2. an angular removal at theta_min, scanned, with the theta_min at which tau reaches 1e-57 at m = M_Pl.
Columns: J_cosmo = 1.37e22 GeV cm^-2 (Eq. cosmo_baseline) and 2.9e22 GeV cm^-2 (the expansion-corrected column for a constant
cross section, Sec. VI). The anchor of the Fig. 1 curve (make_uv_complete_tau_vs_mchi.py, 10^-67.8 at 1e8 GeV) is compared.

    python scripts/tau_grav_eval.py [--out FILE.json]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


M_PL_GEV = 1.220890e19          # Planck mass (PDG 2024), G = 1 / M_Pl^2
GEV2_TO_CM2 = 0.3893794e-27     # (hbar c)^2 in GeV^2 cm^2 (PDG 2024)
COLUMNS = {"J_cosmo": 1.37e22, "J_cosmo_expansion_const_sigma": 2.9e22}  # GeV cm^-2
F_REMOVAL = 0.2305              # fractional energy loss of the halo grid (Eq. removal_criterion)
OMEGA_MAX_GEV = 814.0           # highest bin centre of the energy grids in the paper
ANCHOR_MCHI, ANCHOR_LOG10_TAU = 1.0e8, -67.8
TAU_TARGET = 1.0e-57


def sigma_cm2(m_gev: float, theta_min: float) -> float:
    u0 = math.sin(theta_min / 2.0) ** 2
    bracket = 1.0 / u0 - 2.0 * math.log(1.0 / u0) - u0
    return 4.0 * math.pi * (m_gev / M_PL_GEV**2) ** 2 * bracket * GEV2_TO_CM2


def tau(m_gev: float, theta_min: float, column: float) -> float:
    return column * sigma_cm2(m_gev, theta_min) / m_gev


def theta_for_tau(m_gev: float, column: float, target: float) -> float:
    lo, hi = 1e-12, math.pi * 0.999999
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if tau(m_gev, mid, column) > target:
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo * hi)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", help="also write the JSON to this file")
    args = ap.parse_args()
    x_e_min = (1.0e3 / OMEGA_MAX_GEV) * F_REMOVAL / (1.0 - F_REMOVAL)
    m_no_removal = 2.0 * OMEGA_MAX_GEV * (1.0 - F_REMOVAL) / F_REMOVAL
    out = {
        "inputs": {"M_Pl_GeV": M_PL_GEV, "GeV2_to_cm2": GEV2_TO_CM2, "columns_GeV_cm2": COLUMNS, "f": F_REMOVAL,
                   "omega_max_GeV": OMEGA_MAX_GEV, "fig1_anchor": [ANCHOR_MCHI, ANCHOR_LOG10_TAU]},
        "energy_loss_removal": {"x_E_at_1TeV_omega_max": x_e_min,
                                "m_above_which_no_angle_removes_GeV": m_no_removal,
                                "tau_at_M_Pl": 0.0},
        "angular_removal": {},
    }
    for name, col in COLUMNS.items():
        rows = {}
        for deg in (0.1, 0.5, 1.0, 5.0, 10.0, 90.0):
            th = math.radians(deg)
            rows[f"{deg}_deg"] = {"tau_M_Pl": tau(M_PL_GEV, th, col), "tau_1e19": tau(1e19, th, col),
                                  "tau_1e8": tau(1e8, th, col)}
        th_pl = theta_for_tau(M_PL_GEV, col, TAU_TARGET)
        th_anchor = theta_for_tau(ANCHOR_MCHI, col, 10.0**ANCHOR_LOG10_TAU)
        out["angular_removal"][name] = {
            "scan": rows,
            "theta_min_deg_for_tau_1e-57_at_M_Pl": math.degrees(th_pl),
            "theta_min_deg_reproducing_fig1_anchor": math.degrees(th_anchor),
            "fig1_anchor_scaled_to_M_Pl_log10": ANCHOR_LOG10_TAU + math.log10(M_PL_GEV / ANCHOR_MCHI),
        }
    text = json.dumps(out, indent=1) + "\n"
    if args.out:
        Path(args.out).write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
