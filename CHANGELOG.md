# Changelog

## 211226

Matches the updated manuscript of arXiv:2608.29546 (arXiv v2).

- Figures. Six paper figures. Figs. 5 and 6 are the dark-Higgs portal panel and the electroweak-doublet
  dipole panel, each as its own file. Figs. 2 to 6 draw the halo result as the range over four
  foreground models. `scripts/reproduce_production.sh` and `REPRODUCE.md` give one command per figure.
- Code. New `core/transport_cospatial.py` and `core/units.py` (co-spatial column and transport),
  `helpers/member_band.py` (range over several contours). Changes to `core/attenuation_eft.py`,
  `core/cross_sections.py`, `core/spectral_reshaping.py`, the scan driver and the four toy scripts.
  The published grids and the published toy output files are unchanged, byte for byte.
- Data. The halo boundary files of the four foreground models in `constraint_boundaries/stage2/`, from which Figs. 2 to 6 are drawn. Eight digitised or tabulated light-scalar curves in `constraints_data/light_scalar/` with
  entries in `constraints_data/PROVENANCE.tsv`.
- Environment. `requirements.txt` pins the versions used.

## Earlier releases

`arXiv_300826` (arXiv v1) and `25-09-26` (journal submission version).
