"""Unit conversions shared by the density, column and figure code.

MSUN_KPC3_TO_GEV_CM3 converts a mass density in Msun kpc^-3 to GeV cm^-3. It is
computed from the three named constants below (Msun kpc^-3 to GeV cm^-3 from
CODATA/IAU constants), the same inputs as the companion halo-excess code.

MSUN_KPC3_TO_GEV_CM3_V1 = 3.817e-8 is the v1 constant for reproducing the
published grids of arXiv:2608.29546 v1 and every stored result made with it
(the v1 halo grids, the FIN stage-1 outputs, the C2, C2I, C3 and C4 references).
Code that computes a density or a column takes ``density_constant``:
"standard" (default) selects MSUN_KPC3_TO_GEV_CM3, "v1" the v1 constant.

Every halo column is linear in this constant, so a column computed with one
setting equals the other times DENSITY_CONSTANTS[a] / DENSITY_CONSTANTS[b].
"""

from __future__ import annotations

MSUN_KG = 1.98841e30        # kg; IAU 2015 nominal solar mass (GM_sun / G with CODATA 2018 G)
GEV_PER_KG = 5.60959e26     # GeV per kg; CODATA 2018 c^2 / e, six significant figures
KPC_TO_CM = 3.0857e21       # cm per kpc

# 1.98841e30 * 5.60959e26 / 3.0857e21**3 = 3.796434901e-8 GeV cm^-3 per Msun kpc^-3
MSUN_KPC3_TO_GEV_CM3 = MSUN_KG * GEV_PER_KG / KPC_TO_CM**3
# v1 constant for reproducing the published grids
MSUN_KPC3_TO_GEV_CM3_V1 = 3.817e-8

DEFAULT_DENSITY_CONSTANT = "standard"
DENSITY_CONSTANTS = {"standard": MSUN_KPC3_TO_GEV_CM3, "v1": MSUN_KPC3_TO_GEV_CM3_V1}


def msun_kpc3_to_gev_cm3(density_constant: str = DEFAULT_DENSITY_CONSTANT) -> float:
    """Msun kpc^-3 to GeV cm^-3 for the named setting ("standard" or "v1")."""
    try:
        return DENSITY_CONSTANTS[density_constant]
    except KeyError:
        raise ValueError(f"density_constant must be one of {tuple(DENSITY_CONSTANTS)}, "
                         f"got {density_constant!r}") from None


def density_constant_ratio(to: str = DEFAULT_DENSITY_CONSTANT, frm: str = "v1") -> float:
    """Factor that takes a column or density computed with ``frm`` to ``to``."""
    return msun_kpc3_to_gev_cm3(to) / msun_kpc3_to_gev_cm3(frm)
