#!/bin/bash
# Off-axis study: for each transverse offset, run with space charge ON and OFF.
# The difference isolates the conducting-wall image force; the external solenoid
# field, including its off-axis nonlinearity, cancels exactly within each pair.
set -e
OFFSETS="4 6 8 10 12"   # 16 mm excluded: 0.8% differential particle loss
OUT=offset_scan
mkdir -p $OUT
for d in $OFFSETS; do
  if [ ! -f bench_d${d}.ini ]; then
    echo "ERROR: bench_d${d}.ini missing. Generate with:"
    echo "  python3 make_astra_dist.py 200000 $d"; exit 1
  fi
done
for d in $OFFSETS; do
  for sc in on off; do
    echo "=== d = ${d} mm, space charge ${sc} ==="
    ./configure.sh offset $d $sc > $OUT/cfg_d${d}_${sc}.log 2>&1
    make clean > /dev/null && make > $OUT/build_d${d}_${sc}.log 2>&1
    ./track > $OUT/run_d${d}_${sc}.log 2>&1 || true
    cp cuda.Xemit.001 $OUT/cuda_d${d}_${sc}.Xemit
    cp cuda.Yemit.001 $OUT/cuda_d${d}_${sc}.Yemit
    T=$(grep -o "([0-9.]*% transmission)" $OUT/run_d${d}_${sc}.log | tr -d '()' || echo "?")
    echo "    transmission $T"
  done
done
echo
echo "done. Analyse with:  python3 analysis/analyze_offset.py"
echo "constants.h is left at d=16 / SC off -- restore with ./configure.sh bench"
