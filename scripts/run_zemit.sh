#!/bin/bash
# Energy spread along the transit, static and quasi-static, against ASTRA.
# Two benchmark runs, about 6 minutes.
#
#   bash scripts/run_zemit.sh 2>&1 | tee zemit_run.log
set -e
cd "$(dirname "$0")/.."
grep -q "Zemit" src/main.cu || { echo "run patch_zemit.py first"; exit 1; }
OUT=results_v2/qs
mkdir -p "$OUT"
KEEP="cuda.Xemit.001 cuda.Yemit.001 particles_t9999_test2.csv"
for f in $KEEP; do [ -f "$f" ] && cp -p "$f" "$OUT/zorig_$f"; done
restore() {
  sed -i "s/#define LSC_QS .*/#define LSC_QS 1/" src/constants.h
  for f in $KEEP; do [ -f "$OUT/zorig_$f" ] && cp -p "$OUT/zorig_$f" "$f"; done
}
trap restore EXIT

for q in 0 1; do
  echo "=== bench LSC_QS=$q  $(date +%T)"
  ./configure.sh bench > /dev/null
  sed -i "s/#define LSC_QS .*/#define LSC_QS $q/" src/constants.h
  make clean > /dev/null 2>&1; make > "$OUT/build_zemit_qs$q.log" 2>&1
  ./track > "$OUT/bench_zemit_qs$q.log" 2>&1
  cp cuda.Zemit.001 "$OUT/bench_qs$q.Zemit.001"
done

python3 analysis/compare_energy.py astra/bench.Zemit.001 \
    "$OUT/bench_qs0.Zemit.001" "$OUT/bench_qs1.Zemit.001" | tee "$OUT/energy_vs_astra.txt"

restore; trap - EXIT
make clean > /dev/null 2>&1; make > "$OUT/build_zemit_restore.log" 2>&1
tar czf zemit_results.tar.gz "$OUT"/bench_qs?.Zemit.001 "$OUT"/energy_vs_astra.txt "$OUT"/bench_zemit_qs?.log
ls -la zemit_results.tar.gz
