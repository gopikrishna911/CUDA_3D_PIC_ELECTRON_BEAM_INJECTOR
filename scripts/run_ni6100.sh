#!/bin/bash
# Production case at NI = 6100 A with the quasi-static field and the same seed,
# for the waist interpolation of section 4.5. About 4 minutes. Then packs this
# result with the files needed for figures 11 and 12 and the Zemit comparison.
#
#   bash scripts/run_ni6100.sh 2>&1 | tee ni6100_run.log
set -e
cd "$(dirname "$0")/.."
OUT=results_v2/qs
KEEP="prod.Xemit.001 prod.Yemit.001 bunch_snapshot.csv particles_t9999_test2.csv exit_analysis.png"
for f in $KEEP; do [ -f "$f" ] && cp -p "$f" "$OUT/norig_$f"; done
restore() {
  sed -i "s/#define FIXED_SEED .*/#define FIXED_SEED 0/" src/constants.h
  ./configure.sh bench > /dev/null
  for f in $KEEP; do [ -f "$OUT/norig_$f" ] && cp -p "$OUT/norig_$f" "$f"; done
}
trap restore EXIT

./configure.sh prod 1.0e4 > /dev/null
sed -i "s/constexpr double NI = [0-9.]*;/constexpr double NI = 6100;/" src/constants.h
sed -i "s/#define LSC_QS .*/#define LSC_QS 1/" src/constants.h
sed -i "s/#define Z_NEUMANN .*/#define Z_NEUMANN 0/" src/constants.h
sed -i "s/#define FIXED_SEED .*/#define FIXED_SEED 20261103/" src/constants.h
grep -nE "double NI =|LSC_QS|FIXED_SEED|macro_fac =" src/constants.h > "$OUT/prod_qs1_NI6100.settings"
make clean > /dev/null 2>&1; make > "$OUT/build_prod_qs1_NI6100.log" 2>&1
./track > "$OUT/prod_qs1_NI6100.log" 2>&1
python3 analysis/analyze_exit.py particles_t9999_test2.csv > "$OUT/prod_qs1_NI6100_exit.txt"
grep -E "sigma_x |alpha_x" "$OUT/prod_qs1_NI6100_exit.txt"

restore; trap - EXIT
make clean > /dev/null 2>&1; make > "$OUT/build_ni6100_restore.log" 2>&1

# everything still needed for the manuscript, in one archive
tar czf final_inputs.tar.gz \
    "$OUT"/prod_qs1_NI6100* \
    "$OUT"/prod_qs1_bunch_snapshot.csv "$OUT"/prod_qs1_exit_analysis.png \
    $( [ -f zemit_results.tar.gz ] && echo zemit_results.tar.gz )
ls -la final_inputs.tar.gz
