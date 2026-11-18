#!/bin/bash
# Closes the remaining gaps, all with the quasi-static field (LSC_QS 1):
#   1. pipe scan extended: R = 16, 20, 24 (aperture scan redone) and R = 90 (saturation)
#   2. offset study redone: every bench_d*.ini, space charge on and off
# Packs the results plus the ASTRA offset outputs into close_results.tar.gz.
# About 70-90 minutes, most of it the R = 90 run.
#
#   bash scripts/run_close.sh 2>&1 | tee close_run.log
set -e
cd "$(dirname "$0")/.."
grep -q "Zemit" src/main.cu || { echo "run patch_zemit.py first"; exit 1; }
grep -q "define LSC_QS" src/constants.h || { echo "run patch_qs.py first"; exit 1; }
OUT=results_v2/close
mkdir -p "$OUT"
KEEP="cuda.Xemit.001 cuda.Yemit.001 cuda.Zemit.001 particles_t9999_test2.csv"
for f in $KEEP; do [ -f "$f" ] && cp -p "$f" "$OUT/corig_$f"; done
restore() {
  ./configure.sh bench > /dev/null
  sed -i "s/#define LSC_QS .*/#define LSC_QS 1/" src/constants.h
  sed -i "s/#define Z_NEUMANN .*/#define Z_NEUMANN 0/" src/constants.h
  for f in $KEEP; do [ -f "$OUT/corig_$f" ] && cp -p "$OUT/corig_$f" "$f"; done
}
trap restore EXIT

run() {   # $1 = tag; src/constants.h already configured
  sed -i "s/#define LSC_QS .*/#define LSC_QS 1/" src/constants.h
  sed -i "s/#define Z_NEUMANN .*/#define Z_NEUMANN 0/" src/constants.h
  grep -nE "double R =|int N_x =|LSC_QS|SPACE_CHARGE|BENCH_FILE" src/constants.h > "$OUT/$1.settings"
  make clean > /dev/null 2>&1; make > "$OUT/build_$1.log" 2>&1
  echo "=== $1  start $(date +%T)"
  ./track > "$OUT/$1.log" 2>&1
  cp cuda.Xemit.001 "$OUT/$1.Xemit.001"
  cp cuda.Zemit.001 "$OUT/$1.Zemit.001"
  [ -f cuda.Yemit.001 ] && cp cuda.Yemit.001 "$OUT/$1.Yemit.001"
  grep -E "Exit screen|transmi|TOTAL" "$OUT/$1.log" | tail -3 || true
}

# ---- 1. pipe scan, narrow pipes first (fast), R = 90 last (slow)
for R in 16 20 24 90; do
  ./configure.sh pipe $R > /dev/null
  run "pipe_qs1_R$R"
done

# ---- 2. offset study, paired space charge on / off
for ini in bench_d*.ini; do
  D=${ini#bench_d}; D=${D%.ini}
  for SC in on off; do
    ./configure.sh offset "$D" "$SC" > /dev/null
    run "offset_qs1_d${D}_$SC"
  done
done

# ---- ASTRA offset outputs, for the paired control (text files, small)
find astra -maxdepth 3 -type f > "$OUT/astra_listing.txt"
find astra -maxdepth 3 -type f \( -name "*Xemit*" -o -name "*.in" \) \
     -size -5M > "$OUT/astra_files.txt"
tar czf "$OUT/astra_offset_files.tar.gz" -T "$OUT/astra_files.txt" 2>/dev/null || true

restore; trap - EXIT
make clean > /dev/null 2>&1; make > "$OUT/build_close_restore.log" 2>&1
tar czf close_results.tar.gz "$OUT"/pipe_qs1_* "$OUT"/offset_qs1_* \
    "$OUT"/astra_listing.txt "$OUT"/astra_files.txt "$OUT"/astra_offset_files.tar.gz
ls -la close_results.tar.gz
