#!/bin/bash
# Reruns with the quasi-static field (LSC_QS = 1). About 80 minutes on the A5000.
# Ordered by importance: stopping after step 3 already gives everything the
# rebuttal needs; steps 4-6 update tables 2 and 4 and the end-plane study.
#
#   1  bench_qs0  static solve (as submitted), exit energy spread vs ASTRA
#   2  bench_qs1  quasi-static, transverse agreement + exit energy spread vs ASTRA
#   3  prod_qs1   production case, weight 1e4, fixed seed: all section 4.5 numbers
#   4  end planes Neumann exit / entrance / both, quasi-static, same seed
#   5  weights    1e6, 1e5, 1e3, quasi-static, same seed (table 4)
#   6  bench_dx05 quasi-static benchmark at 0.5 mm (table 2, second column; ~35 min)
#
# Results go to results_v2/qs/. Files at the top level that these runs overwrite
# are backed up first and restored at the end, so the old outputs stay where they
# were; the new production outputs are kept in results_v2/qs/ for the figures.
#
#   bash scripts/run_qs.sh 2>&1 | tee qs_run.log
set -e
cd "$(dirname "$0")/.."
grep -q "define LSC_QS" src/constants.h || { echo "run patch_qs.py first"; exit 1; }

OUT=results_v2/qs
mkdir -p "$OUT"
SEED=20261103
ASTRA_Z=astra/bench.Zemit.001
KEEP="cuda.Xemit.001 cuda.Yemit.001 prod.Xemit.001 prod.Yemit.001 bunch_snapshot.csv
      particles_t9999_test2.csv exit_analysis.png benchmark_astra.png benchmark_comparison.csv"

for f in $KEEP; do
  if [ -f "$f" ] && [ ! -f "$OUT/orig_$f" ]; then cp -p "$f" "$OUT/orig_$f"; fi
done
[ -f "$ASTRA_Z" ] && cp -p "$ASTRA_Z" "$OUT/astra_bench.Zemit.001"

restore() {
  sed -i "s/#define Z_NEUMANN .*/#define Z_NEUMANN 0/"   src/constants.h
  sed -i "s/#define FIXED_SEED .*/#define FIXED_SEED 0/" src/constants.h
  sed -i "s/#define LSC_QS .*/#define LSC_QS 1/"         src/constants.h
  ./configure.sh bench > /dev/null
  for f in $KEEP; do
    if [ -f "$OUT/orig_$f" ]; then cp -p "$OUT/orig_$f" "$f"; fi
  done
}
trap restore EXIT

set_flags() {   # $1 LSC_QS, $2 Z_NEUMANN, $3 FIXED_SEED
  sed -i "s/#define LSC_QS .*/#define LSC_QS $1/"         src/constants.h
  sed -i "s/#define Z_NEUMANN .*/#define Z_NEUMANN $2/"   src/constants.h
  sed -i "s/#define FIXED_SEED .*/#define FIXED_SEED $3/" src/constants.h
}
build()  { make clean > /dev/null 2>&1; make > "$OUT/build_$1.log" 2>&1; }
record() { grep -nE "define (LSC_QS|Z_NEUMANN|FIXED_SEED|BENCHMARK_MODE|SPACE_CHARGE)|macro_fac *=|double NI *=|int N_x =|int N_z =" src/constants.h > "$OUT/$1.settings" || true; }

run_bench() {   # $1 config arg (bench | grid 0.5), $2 LSC_QS, $3 tag
  echo "=== $3 ===  $(date +%T)"
  ./configure.sh $1 > /dev/null; set_flags "$2" 0 0; record "$3"; build "$3"
  ./track > "$OUT/$3.log" 2>&1
  cp cuda.Xemit.001 "$OUT/$3.Xemit.001"
  python3 analysis/compare_astra.py "$OUT/$3.Xemit.001" astra.Xemit.001 > "$OUT/$3_vs_astra.txt"
  python3 analysis/analyze_exit.py particles_t9999_test2.csv > "$OUT/$3_exit.txt"
  grep -E "difference" "$OUT/$3_vs_astra.txt" || true
  grep -E "mean kinetic energy" "$OUT/$3_exit.txt" || true
}

run_prod() {    # $1 weight, $2 Z_NEUMANN, $3 tag, $4 keep full outputs (1/0)
  echo "=== $3 ===  $(date +%T)"
  ./configure.sh prod "$1" > /dev/null; set_flags 1 "$2" "$SEED"; record "$3"; build "$3"
  ./track > "$OUT/$3.log" 2>&1
  python3 analysis/analyze_exit.py particles_t9999_test2.csv > "$OUT/$3_exit.txt"
  cp prod.Xemit.001 "$OUT/$3.Xemit.001"; cp prod.Yemit.001 "$OUT/$3.Yemit.001"
  if [ "$4" = "1" ]; then
    mv particles_t9999_test2.csv "$OUT/$3_exit.csv"
    [ -f bunch_snapshot.csv ] && cp bunch_snapshot.csv "$OUT/$3_bunch_snapshot.csv"
    [ -f exit_analysis.png ] && cp exit_analysis.png "$OUT/$3_exit_analysis.png"
  fi
  grep -E "sigma_x |eps_n,x|rms spread|alpha_x|correlation" "$OUT/$3_exit.txt" | head -6 || true
  grep -E "Poisson solver|TOTAL" "$OUT/$3.log" || true
}

run_bench bench 0 bench_qs0
run_bench bench 1 bench_qs1
run_prod 1.0e4 0 prod_qs1 1
run_prod 1.0e4 2 prod_qs1_neumann_exit 0
run_prod 1.0e4 3 prod_qs1_neumann_entrance 0
run_prod 1.0e4 1 prod_qs1_neumann_both 0
run_prod 1.0e6 0 prod_qs1_w1e6 0
run_prod 1.0e5 0 prod_qs1_w1e5 0
run_prod 1.0e3 0 prod_qs1_w1e3 0
run_bench "grid 0.5" 1 bench_qs1_dx05

restore
trap - EXIT
build restore
echo "=== done $(date +%T) ==="
tar czf qs_results.tar.gz --exclude='*.csv' --exclude='orig_*' --exclude='*.png' "$OUT"
ls -la qs_results.tar.gz
