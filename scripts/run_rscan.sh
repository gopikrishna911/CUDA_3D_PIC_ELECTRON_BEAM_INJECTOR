#!/bin/bash
# Benchmark bunch in wider pipes, quasi-static field: does the energy spread rise
# as the wall moves away, as the exact solution predicts (+3.4 % at R = 45 mm,
# +4.7 % at R = 60 mm, relative to R = 30 mm)? About 30 minutes.
#
#   bash scripts/run_rscan.sh 2>&1 | tee rscan_run.log
set -e
cd "$(dirname "$0")/.."
grep -q "Zemit" src/main.cu || { echo "run patch_zemit.py first"; exit 1; }
OUT=results_v2/qs
KEEP="cuda.Xemit.001 cuda.Yemit.001 cuda.Zemit.001 particles_t9999_test2.csv"
for f in $KEEP; do [ -f "$f" ] && cp -p "$f" "$OUT/rorig_$f"; done
restore() {
  ./configure.sh bench > /dev/null
  for f in $KEEP; do [ -f "$OUT/rorig_$f" ] && cp -p "$OUT/rorig_$f" "$f"; done
}
trap restore EXIT

for R in 45 60; do
  echo "=== R = $R mm  $(date +%T)"
  ./configure.sh pipe $R > /dev/null
  sed -i "s/#define LSC_QS .*/#define LSC_QS 1/" src/constants.h
  sed -i "s/#define Z_NEUMANN .*/#define Z_NEUMANN 0/" src/constants.h
  grep -nE "double R =|int N_x =|LSC_QS" src/constants.h > "$OUT/bench_qs1_R$R.settings"
  make clean > /dev/null 2>&1; make > "$OUT/build_qs1_R$R.log" 2>&1
  ./track > "$OUT/bench_qs1_R$R.log" 2>&1
  cp cuda.Zemit.001 "$OUT/bench_qs1_R$R.Zemit.001"
  cp cuda.Xemit.001 "$OUT/bench_qs1_R$R.Xemit.001"
  grep -E "Exit screen|TOTAL" "$OUT/bench_qs1_R$R.log" || true
done

python3 analysis/compare_energy.py astra/bench.Zemit.001 "$OUT/bench_qs1.Zemit.001" \
    "$OUT/bench_qs1_R45.Zemit.001" "$OUT/bench_qs1_R60.Zemit.001" | tee "$OUT/energy_rscan.txt"

restore; trap - EXIT
make clean > /dev/null 2>&1; make > "$OUT/build_rscan_restore.log" 2>&1
tar czf rscan_results.tar.gz "$OUT"/bench_qs1_R*.Zemit.001 "$OUT"/bench_qs1_R*.Xemit.001 \
    "$OUT"/bench_qs1_R*.log "$OUT"/bench_qs1_R*.settings "$OUT"/energy_rscan.txt
ls -la rscan_results.tar.gz
