# Changelog

## 231226

Small follow-up to 211226 for the same manuscript. No figure, grid or output file changes.

- New `scripts/tau_grav_eval.py`: evaluates the graviton-exchange optical depth of Appendix A from the
  cross section, with a minimum scattering angle. It shows that the Fig. 1 graviton curve corresponds to a
  minimum angle of 0.5 degrees and gives about 2e-57 at the Planck mass on the cosmological column.
- `core/attenuation_eft.py`: docstrings state the averaged squared matrix element and the target-at-rest
  factor that the code uses. No change to any computed value.
- `make_paper_style_operator_overlays.py`: removed a rescaling of annihilation curves that applied only to
  the Majorana Rayleigh-even and Rayleigh-odd panels, which none of the six paper figures draws.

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
