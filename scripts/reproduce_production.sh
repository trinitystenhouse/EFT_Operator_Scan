#!/usr/bin/env bash
# Reproduce the figures, and optionally the production grids and toy outputs, of
#   "Photon-Dark Matter Elastic Scattering: An Effective-Operator Scan and First
#    Operator-Resolved Sensitivity Estimates from the Galactic Halo"
#
# Usage, from the root of this deposit:
#   bash scripts/reproduce_production.sh figures     # default: redraw the six paper figures
#   bash scripts/reproduce_production.sh all         # regenerate everything first
#
# Variables (all optional):
#   PYTHON       interpreter. Defaults to python3. Needs numpy, scipy,
#                matplotlib and contourpy.
#   CHAINS_ROOT  ONLY for "all". Directory containing
#                Totani_reanalysis/mcmc/fit_results/pixelwise_mcmc/. The per-bin
#                posterior chains are NOT part of this deposit: they belong to
#                the companion paper (arXiv:2607.08552) and are available with
#                that work. Exported as REPO_PATH, which
#                core/totani_data_loader.py reads.
#
# "figures" needs nothing but this deposit. "all" needs the companion's chains,
# because both the grids and the toys are built from the per-bin posteriors.
#
# Approximate wall times on one Apple silicon laptop core per job:
#   halo grid at nl = 1200            15 to 25 min each, ten grids
#   IGRB grid at nl = 1200            about 50 min each, three grids
#   toy calibration (tau caches)      70 to 80 min per profile
#   signal-hypothesis coverage        about 2 h per profile
#   expected bands                    about 10 min per profile
#   figures                           a few minutes
# Serially, "all" takes roughly 12 to 14 hours.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
MODE="${1:-figures}"
cd "${ROOT}"

GEN=constraint_generation/make_data_driven_scattering_limits.py
TOYS=constraint_boundaries/toys
PROFILES=(pixelwise_global_rho2 pixelwise_global_rho2.5)

HALO_OPS=(
    "fermionic dipole_magnetic"
    "scalar scalar_rayleigh"
    "fermionic rayleigh_even --majorana"
    "fermionic rayleigh_odd --majorana"
    "fermionic rayleigh_full --majorana"
)
IGRB_OPS=(
    "fermionic dipole_magnetic"
    "fermionic rayleigh_full --majorana"
    "scalar scalar_rayleigh"
)
HALO_COMMON=(
    --dataset halo --source measured
    --sigma-model closed_form --kernel-nodes exact_u --roi-recovery-model template
    --fit-normalization --drop-lowest-bins 2 --e-max-fit 200 --delta-chi2 4.61
    --nm 100 --nl 1200 --out-suffix _profnorm_removalfix --no-plot
)
# The IGRB uses unity ROI recovery, not template: for an isotropic source against
# a uniform cosmological scatterer, out-scattering is compensated by in-scattering,
# so angular escape removes nothing and energy migration is the only channel.
# f_bin is NOT passed: it is derived from each dataset's own bin edges
# (core/bin_geometry.py), which is 0.2305 for the halo grid and 0.1591 for the
# IGRB's.
IGRB_COMMON=(
    --dataset igrb --source measured
    --sigma-model closed_form --kernel-nodes exact_u --roi-recovery-model unity
    --fit-normalization --e-max-fit 200 --delta-chi2 4.61
    --nm 100 --nl 1200 --out-suffix _profnorm_removalfix_igrbfix2 --no-plot
)

if [ "${MODE}" = "all" ]
then
    if [ -n "${CHAINS_ROOT:-}" ]; then export REPO_PATH="${CHAINS_ROOT}"; fi
    if [ -z "${REPO_PATH:-}" ]
    then
        echo "ERROR: regenerating grids and toys needs the companion paper's per-bin" >&2
        echo "posterior chains, which are not in this deposit. Set CHAINS_ROOT." >&2
        exit 2
    fi

    echo "[1/4] halo grids, ten runs"
    for profile in "${PROFILES[@]}"; do
        for spec in "${HALO_OPS[@]}"; do
            read -r -a parts <<< "${spec}"; extra=("${parts[@]:2}")
            echo "  halo ${profile} ${parts[1]} ${extra[*]:-}"
            "${PYTHON}" "${GEN}" "${HALO_COMMON[@]}" --halo-profile "${profile}" \
                --dm-type "${parts[0]}" --operator "${parts[1]}" ${extra[@]+"${extra[@]}"}
        done
    done

    echo "[2/4] IGRB grids, three runs"
    for spec in "${IGRB_OPS[@]}"; do
        read -r -a parts <<< "${spec}"; extra=("${parts[@]:2}")
        echo "  igrb ${parts[1]} ${extra[*]:-}"
        "${PYTHON}" "${GEN}" "${IGRB_COMMON[@]}" \
            --dm-type "${parts[0]}" --operator "${parts[1]}" ${extra[@]+"${extra[@]}"}
    done

    echo "[3/4] toy calibration and tau caches (seed 20260807), then coverage"
    "${PYTHON}" "${TOYS}/run_calibration.py" 20000 --nl 1200
    "${PYTHON}" "${TOYS}/run_calibration.py" 20000 --nl 1200 --profile pixelwise_global_rho2.5
    # run_expected.py for rho^2 reads coverage.npz, so coverage runs first.
    "${PYTHON}" "${TOYS}/run_coverage.py" 20000                                    # seed 20260808
    "${PYTHON}" "${TOYS}/run_coverage.py" 20000 --profile pixelwise_global_rho2.5
    "${PYTHON}" "${TOYS}/run_expected.py" 10000                                    # seed 20260809
    "${PYTHON}" "${TOYS}/run_expected.py" 10000 --profile pixelwise_global_rho2.5
    # Fig. 5 (left): the parity-even fermionic Rayleigh band, rho^2. Its tau
    # cache reproduces the production chi2 grid to 4.8e-4, hence the 1e-3
    # start-up tolerance (the default is 1e-4).
    "${PYTHON}" "${TOYS}/run_expected.py" 10000 --ops rayleigh_even --chi2-check-tol 1e-3
fi

echo "[figures] the six paper figures"
# The figure numbers follow the manuscript. Output file names:
#   Fig. 1 f1_uv_complete_tau_vs_mchi.pdf    Fig. 4 f4_multi_dataset_overlay.pdf
#   Fig. 2 f2_sensitivity_map.pdf            Fig. 5 f5_dark_higgs_portal.pdf
#   Fig. 3 f3_halo_constraints.pdf           Fig. 6 f6_ew_doublet_dipole.pdf
#
# No environment variable is needed. The IGRB grid tag defaults to
# _profnorm_removalfix_igrbfix2 inside make_paper_results_figures.py, and each
# curve is checked against the f_bin recorded in its grid, so a grid with
# inconsistent binning aborts the build instead of being plotted.
OUT="${OUT_DIR:-paper_plots}"

# Fig. 1 needs only the code.
"${PYTHON}" make_paper_results_figures.py --only 1 --out-dir "${OUT}"

# Figs. 2 to 6 draw the halo result as the range over four foreground models.
# The four folders of boundary files are read from MEMBERS_DIR
# (default constraint_boundaries/stage2).
MEMBERS_DIR="${MEMBERS_DIR:-constraint_boundaries/stage2}"
if [ ! -d "${MEMBERS_DIR}/baseline__ours" ]
then
    echo "Figs. 2 to 6 need the four foreground-model boundary folders in ${MEMBERS_DIR}." >&2
    echo "Fig. 1 was built. See REPRODUCE.md." >&2
    exit 3
fi
BAND_ARGS=(
    --headline-kind transport_aboveband
    --headline-dir "${MEMBERS_DIR}/baseline__ours" --headline-suffix _stage2_baseline__ours
    --band-label "range over four foreground models"
    --band-suffix
    "${MEMBERS_DIR}/baseline__ours::_stage2_baseline__ours"
    "${MEMBERS_DIR}/baseline__cholis_44c35636::_stage2_baseline__cholis_44c35636"
    "${MEMBERS_DIR}/so_z6__ours::_stage2_so_z6__ours"
    "${MEMBERS_DIR}/so_z6__cholis_44c35636::_stage2_so_z6__cholis_44c35636"
)
"${PYTHON}" make_paper_results_figures.py --only 2 3 4 --out-dir "${OUT}" "${BAND_ARGS[@]}"
"${PYTHON}" make_paper_results_figures.py --only --fig5-split --out-dir "${OUT}" "${BAND_ARGS[@]}"

echo "done. Figures are in ${OUT}"
