#!/usr/bin/env bash
# Reproduce the numbers and figures of "Partial-transpose moments as spin-chirality correlators" from this repository.
#
# Usage (from the repository root, in the environment of environment.yml):
#   bash reproduce.sh                 quick path (theory checks, certificate verification, Monte Carlo tables,
#                                     hardware analysis, all figures; about 15 min on 24 cores)
#   bash reproduce.sh STEP [STEP...]  only the named steps (see the list printed by `bash reproduce.sh list`)
#   bash reproduce.sh heavy_<name>    one of the optional long computations (listed at the end of this file)
#
# Environment variables:
#   PY            Python interpreter (default: python)
#   REPRO_OUTPUT  directory for all outputs (default: ./reproduce_output); the archived files in data/ and figures/
#                 are never overwritten. Logs: $REPRO_OUTPUT/logs/<step>.log.
#   FORCE=1       re-run steps that already finished (default: a finished step is skipped, so an interrupted run
#                 resumes where it stopped; long steps also resume from their own checkpoints).
#   WORKERS       number of worker processes for the parallel steps (default: number of cores, at most 24).
# At the end, code/compare_with_archive.py compares every re-run output with the archived file
# ($REPRO_OUTPUT/logs/compare_with_archive.log).
set -uo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"; cd "$ROOT"
PY="${PY:-python}"
export REPRO_OUTPUT="$(mkdir -p "${REPRO_OUTPUT:-$ROOT/reproduce_output}" && cd "${REPRO_OUTPUT:-$ROOT/reproduce_output}" && pwd)"
export MPLBACKEND=Agg
NPROC=$(nproc 2>/dev/null || echo 4); WORKERS="${WORKERS:-$(( NPROC < 24 ? NPROC : 24 ))}"
LOG="$REPRO_OUTPUT/logs"; mkdir -p "$LOG"
FAILED=()

run() {  # run NAME command...   (skips NAME if already done; records time and exit status)
  local name=$1; shift
  if [ -z "${FORCE:-}" ] && [ -f "$LOG/$name.done" ]; then echo "== $name: done earlier, skipped"; return 0; fi
  echo "== $name: $*"
  local t0=$(date +%s)
  if "$@" > "$LOG/$name.log" 2>&1; then
    echo "   ok ($(( $(date +%s) - t0 )) s)"; touch "$LOG/$name.done"
  else
    echo "   FAILED ($(( $(date +%s) - t0 )) s), see $LOG/$name.log"; tail -5 "$LOG/$name.log" | sed 's/^/   | /'
    FAILED+=("$name")
  fi
}

# ----------------------------------------------------------------------------------------------- quick path
theory() {
  run cert_C3_2x3      "$PY" code/theory/certificates/verify_certificate_C3_2x3.py
  run cert_C4_2x3      "$PY" code/theory/certificates/verify_certificate_C4_2x3.py
  run cert_C3_3x3      "$PY" code/theory/certificates/verify_certificate_C3_3x3_sym.py
  run cert_negative    "$PY" code/theory/certificates/negative_controls.py
  # Rounding the stored SDP solution again (no MOSEK) and verifying the new certificate exactly. The rounded integer
  # factors depend on the floating-point library (eigendecompositions), so the file is bit-identical to the archived
  # certificate only on the same CPU/BLAS; the verification must PASS in any case.
  run cert_rounding    bash -c "\"$PY\" code/theory/certificates/round_certificate.py data/certificate_C3_2x3/sdp_solution_degree5.pkl \"$REPRO_OUTPUT/cert_g5_rounded.npz\" 56 && \"$PY\" code/theory/certificates/verify_certificate_C3_2x3.py \"$REPRO_OUTPUT/cert_g5_rounded.npz\" && (cmp -s \"$REPRO_OUTPUT/cert_g5_rounded.npz\" data/certificate_C3_2x3/cert_g5.npz && echo 'rounded certificate is bit-identical to the archived one' || echo 'rounded certificate differs from the archived file (different floating-point library) and passes the verification')"
  run sdp_gamma        "$PY" code/theory/certificates/print_sdp_gamma.py
  run two_qubit_bounds "$PY" code/theory/checks/two_qubit_bounds.py
  run identities       "$PY" code/theory/checks/identities_C3_C4.py
  run identities_2xN   "$PY" code/theory/checks/identities_2x3_2xN.py
  run proof_steps_2x3  "$PY" code/theory/checks/proof_steps_2x3.py
  run ppt_states       "$PY" code/theory/checks/ppt_states_ck.py
  run detT_sign        "$PY" code/theory/checks/detT_sign_hilbert_schmidt.py
  run reduction_3x3    "$PY" code/theory/reduction_3x3/check_reduction.py
  run pseudo_pure_grid "$PY" code/theory/pseudo_pure_bound/pseudo_pure_bound.py grid
  run pseudo_pure_adv  "$PY" code/theory/pseudo_pure_bound/adversarial_table.py
  run tables_2xN       "$PY" code/theory/numerics_2xN/make_tables.py
  run structured_2xN   "$PY" code/theory/numerics_2xN/structured_candidates.py
  run max_c_sep_2x3    "$PY" code/theory/max_c_sep_2x3/find_max_c_sep_2x3.py --trials 20 --chunk 5 --workers "$WORKERS"
}
criteria() {
  run criteria_tests   "$PY" code/criteria_comparison/tests.py
  run mc_2x2           "$PY" code/criteria_comparison/mc_2x2.py
  run tables_2x2       "$PY" code/criteria_comparison/tables_2x2.py
  run tables_2x3       "$PY" code/criteria_comparison/tables_2x3.py
  run joint_summary    "$PY" code/criteria_comparison/joint_summary.py
  run family_thresh    "$PY" code/criteria_comparison/family_thresholds.py
  run chiral_tests     "$PY" code/localizing_matrices/chiral_advantage/tests.py
  run scala_sarbicki   "$PY" code/localizing_matrices/observable_ablation/comparison_scala_sarbicki.py
  run perm_words       "$PY" code/localizing_matrices/observable_2x3/permutation_words.py
  run ceiling_summary  "$PY" code/localizing_matrices/observable_2x3/ceiling_summary.py
  run witness3         "$PY" code/localizing_matrices/observable_2x3/witness3.py
  run tests_invariants "$PY" code/localizing_matrices/observable_2x3/tests_invariants.py
}
hardware() {
  run dd_plan_rebuild  "$PY" code/hardware/build_plan_DD.py --dry-run --offline
  run circuit_features "$PY" code/hardware/control_circuit_features.py
  mkdir -p "$REPRO_OUTPUT/B20"
  run noDD_loo_B20     "$PY" code/hardware/moments_estimators.py --plan data/hardware/davcatil7guc73celmfg/plan_ibm_kingston.json --results data/hardware/davcatil7guc73celmfg --calibration loo_family -B 20 --out "$REPRO_OUTPUT/B20/noDD_loo_B20.json"
  run werner_sign      "$PY" code/hardware/werner_false_alarm_sign.py
  run dd_ab_analysis   "$PY" code/hardware/analyse_dd_ab_test.py -B 1000
  run dd_ab_null       "$PY" code/hardware/analyse_dd_ab_test.py --synthetic null
  run dd_ab_effect     "$PY" code/hardware/analyse_dd_ab_test.py --synthetic effect
  run dd_ab_plan       "$PY" code/hardware/dd_ab_test.py --dry-run --offline
  run hw_numbers       "$PY" code/hardware/hardware_figure_numbers.py
  run three_copy       "$PY" code/three_copy_demo/three_copy_analysis.py
  run three_copy_tab   "$PY" code/three_copy_demo/three_copy_tables.py
  run paper_numbers    "$PY" code/hardware/paper_numbers_hardware.py --check
}
figures() {
  run figure_data      bash -c "for s in fig1_landscape fig3_chirality_bounds fig4_three_copy_advantage fig5_hardware; do \"$PY\" figures/\${s}_data.py --recompute || exit 1; done; \"$PY\" figures/fig1_panel_b_data.py || exit 1; if \"$PY\" -c \"import shapely\" 2>/dev/null; then \"$PY\" figures/fig1_panel_a_data.py || exit 1; else echo \"shapely missing: figures/data/fig1_panel_a.json not recomputed\"; fi; \"$PY\" figures/docs/docs_tables_data.py --recompute && \"$PY\" figures/docs/newton_girard_instability_data.py --recompute"
  run figures          env PY="$PY" bash figures/make_figures.sh
}
compare() {
  "$PY" code/compare_with_archive.py "$REPRO_OUTPUT" > "$LOG/compare_with_archive.log" 2>&1
  [ -d "$REPRO_OUTPUT/B20" ] && "$PY" code/compare_with_archive.py "$REPRO_OUTPUT/B20" > "$LOG/compare_with_archive_B20.log" 2>&1
  echo "== comparison with the archived files: $(tail -1 "$LOG/compare_with_archive.log")  (details: $LOG/compare_with_archive.log)"
}

# ----------------------------------------------------------------------------------------------- optional heavy paths
heavy() {
  case $1 in
    heavy_compare_B1000)     # B = 1000 from the stored bootstrap replicas (copied into REPRO_OUTPUT first): reproduces the archive exactly
                             for k in K0 K1; do mkdir -p "$REPRO_OUTPUT/processed/comparison_noDD_DD/$k"; for c in data/processed/comparison_noDD_DD/$k/*ckpt*; do cp -rn "$c" "$REPRO_OUTPUT/processed/comparison_noDD_DD/$k/"; done; done
                             run $1 "$PY" code/hardware/compare_noDD_DD.py -B 1000 ;;                            # ~15-25 min
    heavy_compare_B20)       run $1 env REPRO_OUTPUT="$REPRO_OUTPUT/B20" "$PY" code/hardware/compare_noDD_DD.py -B 20 ;;  # 10-45 min; point estimates depend slightly on B
    heavy_compare_synthetic) run $1 "$PY" code/hardware/compare_noDD_DD.py --synthetic -B 100 ;;              # ~30-50 min
    heavy_ng23_dd)           mkdir -p "$REPRO_OUTPUT/processed/ng23_dd"; cp -rn data/processed/ng23_dd/*ckpt* "$REPRO_OUTPUT/processed/ng23_dd/"
                             run $1 "$PY" code/hardware/ng23_dd_part.py ;;                                       # ~11 min
    heavy_noDD_estimators)   run $1 bash -c "for c in products loo_family pseudo_pure ng_variants; do \"$PY\" code/hardware/moments_estimators.py --plan data/hardware/davcatil7guc73celmfg/plan_ibm_kingston.json --results data/hardware/davcatil7guc73celmfg --calibration \$c -B 1000 --out \"$REPRO_OUTPUT/processed/noDD_estimators/results_kingston_\$c.json\" || exit 1; done" ;;  # ~1 h
    heavy_dd_ab_simulation)  run $1 "$PY" code/hardware/dd_ab_test.py --simulate -R 32 ;;                       # ~20-45 min, qiskit-aer
    heavy_three_copy_boot)   run $1 "$PY" code/three_copy_demo/three_copy_analysis.py --recompute-bootstrap ;;  # ~20 min
    heavy_cert_C3_2x3_sdp)   run $1 "$PY" code/theory/certificates/solve_sdp_C3_2x3.py 5 log 1e-11 ;;          # MOSEK, ~7 min, ~20 GB RAM
    heavy_cert_C4_2x3_sdp)   run $1 "$PY" code/theory/certificates/solve_sdp_C4_2x3.py 5 log 1e-11 8 ;;        # MOSEK, ~13 min
    heavy_cert_C3_3x3_sdp)   run $1 "$PY" code/theory/certificates/solve_sdp_C3_3x3_sym.py 5 3 log 5 ;;        # MOSEK, ~3.6 h
    heavy_D_form)            run $1 "$PY" code/theory/checks/D_form_and_pseudo_pure.py ;;                      # ~25 min
    heavy_proof_from_scratch) run $1 "$PY" code/theory/checks/proof_steps_2x3.py --from-scratch ;;             # > 50 min
    heavy_max_c_sep_2x3)     run $1 "$PY" code/theory/max_c_sep_2x3/find_max_c_sep_2x3.py --workers "$WORKERS" ;;  # ~2 h on 24 cores, resumable
    heavy_sweep_2xN)         run $1 bash -c "\"$PY\" code/theory/numerics_2xN/sweep_separable.py $WORKERS 300 && \"$PY\" code/theory/numerics_2xN/sweep_ppt.py $WORKERS 40" ;;  # hours, resumable
    heavy_pseudo_pure_adv)   run $1 bash code/theory/pseudo_pure_bound/run_adversary.sh ;;                     # ~1 h, resumable
    heavy_chirality_cloud)   run $1 "$PY" code/theory/chirality_landscape/compute_chirality_cache.py ;;        # ~1 h, resumable (figure 2 cloud)
    heavy_mc_2x3)            run $1 "$PY" code/criteria_comparison/mc_2x3.py ;;                                # ~11 min, resumable
    heavy_family_2x2)        run $1 "$PY" code/criteria_comparison/family_2x2.py --force ;;                    # ~5 min
    heavy_joint)             run $1 bash -c "\"$PY\" code/criteria_comparison/run_joint.py && \"$PY\" code/criteria_comparison/joint_summary.py" ;;  # ~1 h, resumable
    heavy_fig1_render)       run $1 bash figures/fig1_landscape_build.sh --render ;;                          # Blender 4.5 (optional)
    *) echo "unknown heavy step $1"; exit 2 ;;
  esac
}

if [ $# -eq 0 ]; then set -- theory criteria hardware figures; fi
for s in "$@"; do
  case $s in
    list) grep -oE '^ *(run|heavy_[a-z0-9_]+\)) +[a-z0-9_]+' "$0" | sed 's/run//; s/)//' | tr -s ' '; exit 0 ;;
    theory|criteria|hardware|figures) $s ;;
    heavy_*) heavy "$s" ;;
    *) echo "unknown step $s (use: theory criteria hardware figures heavy_<name> list)"; exit 2 ;;
  esac
done
compare
if [ ${#FAILED[@]} -gt 0 ]; then echo "FAILED steps: ${FAILED[*]}"; exit 1; fi
echo "ALL REQUESTED STEPS OK (outputs in $REPRO_OUTPUT)"
