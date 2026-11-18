#!/bin/bash
# Wall test for the displaced beam inside one code: each offset rerun with space
# charge on in a 60 mm pipe, everything else unchanged. The 30 mm runs and the
# space-charge-off runs (which never see the wall) already exist in
# results_v2/close. About 70 minutes (four runs of ~17 min).
#
#   bash scripts/run_offset_wide.sh 2>&1 | tee offset_wide_run.log
set -e
cd "$(dirname "$0")/.."
OUT=results_v2/close
KEEP="cuda.Xemit.001 cuda.Yemit.001 cuda.Zemit.001 particles_t9999_test2.csv"
for f in $KEEP; do [ -f "$f" ] && cp -p "$f" "$OUT/worig_$f"; done
restore() {
  ./configure.sh bench > /dev/null
  sed -i "s/#define LSC_QS .*/#define LSC_QS 1/" src/constants.h
  sed -i "s/#define Z_NEUMANN .*/#define Z_NEUMANN 0/" src/constants.h
  for f in $KEEP; do [ -f "$OUT/worig_$f" ] && cp -p "$OUT/worig_$f" "$f"; done
}
trap restore EXIT

for D in 4 8 12 16; do
  ./configure.sh offset "$D" on > /dev/null
  sed -i "s/constexpr double R = [0-9.]*;/constexpr double R = 0.060;/" src/constants.h
  sed -i "s/constexpr int N_x = [0-9]*;/constexpr int N_x = 121;/" src/constants.h
  sed -i "s/constexpr int N_y = [0-9]*;/constexpr int N_y = 121;/" src/constants.h
  sed -i "s/#define LSC_QS .*/#define LSC_QS 1/" src/constants.h
  sed -i "s/#define Z_NEUMANN .*/#define Z_NEUMANN 0/" src/constants.h
  T=offset_qs1_R60_d${D}_on
  grep -nE "double R =|int N_x =|LSC_QS|SPACE_CHARGE|BENCH_FILE" src/constants.h > "$OUT/$T.settings"
  make clean > /dev/null 2>&1; make > "$OUT/build_$T.log" 2>&1
  echo "=== $T  start $(date +%T)"
  ./track > "$OUT/$T.log" 2>&1
  cp cuda.Xemit.001 "$OUT/$T.Xemit.001"; cp cuda.Yemit.001 "$OUT/$T.Yemit.001"
  grep -E "Exit screen|TOTAL" "$OUT/$T.log" | tail -2 || true
done

restore; trap - EXIT
make clean > /dev/null 2>&1; make > "$OUT/build_wide_restore.log" 2>&1
tar czf offset_wide_results.tar.gz "$OUT"/offset_qs1_R60_*
ls -la offset_wide_results.tar.gz
