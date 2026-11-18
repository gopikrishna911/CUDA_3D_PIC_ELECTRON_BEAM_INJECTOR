#!/bin/bash
# Boundary-effect scan: run the shared benchmark bunch through progressively
# smaller beam pipes, holding dx = dy = 1 mm and the solenoid field fixed.
#
# ASTRA has no conducting boundary, so its result is independent of R -- one
# ASTRA run (astra.Xemit.001) serves as the free-space reference for every
# point. The growing difference as R shrinks is the image-charge contribution.
#
#   ./scan_pipe.sh
#
# Produces scan/cuda_R<NN>.Xemit and scan/scan_R<NN>.log for each radius.

set -e
RADII="30 24 20 16 13 11"
OUT=scan
mkdir -p $OUT

if [ ! -f bench.ini ]; then
    echo "ERROR: bench.ini not found. Generate it first:"
    echo "  python3 make_astra_dist.py 200000"
    exit 1
fi
if [ ! -f astra.Xemit.001 ]; then
    echo "WARNING: astra.Xemit.001 not found -- the free-space reference."
    echo "         Copy it from the ASTRA directory before analysing."
fi

echo "pipe-radius scan: R = $RADII mm"
echo "beam is unchanged at every point; only the aperture varies"
echo

for R in $RADII; do
    echo "=============================================================="
    echo " R = $R mm   (grid $((2*R+1)) x $((2*R+1)) x 403)"
    echo "=============================================================="
    ./configure.sh pipe $R > $OUT/config_R${R}.log 2>&1
    make clean > /dev/null && make > $OUT/build_R${R}.log 2>&1 || {
        echo "  BUILD FAILED - see $OUT/build_R${R}.log"; continue; }

    /usr/bin/time -f "wall %e s" ./track > $OUT/scan_R${R}.log 2>&1 || true
    cp cuda.Xemit.001 $OUT/cuda_R${R}.Xemit
    cp cuda.Yemit.001 $OUT/cuda_R${R}.Yemit

    TRANS=$(grep -o "([0-9.]*% transmission)" $OUT/scan_R${R}.log | tr -d '()' || echo "n/a")
    SWEEP=$(grep -m1 "Timestep 500" $OUT/scan_R${R}.log | grep -o "[0-9]* sweeps" || echo "n/a")
    TIME=$(grep "Total time" $OUT/scan_R${R}.log | grep -o "[0-9.]*" | head -1 || echo "n/a")
    echo "  transmission $TRANS | $SWEEP | ${TIME} s"
    echo
done

echo "=============================================================="
echo "scan complete. Results in $OUT/"
echo
printf "%6s %10s %14s %10s\n" "R(mm)" "grid" "transmission" "time(s)"
for R in $RADII; do
    T=$(grep -o "([0-9.]*% transmission)" $OUT/scan_R${R}.log | tr -d '()%' | awk '{print $1}' || echo "-")
    S=$(grep "Total time" $OUT/scan_R${R}.log | grep -o "[0-9.]*" | head -1 || echo "-")
    printf "%6s %10s %13s%% %10s\n" "$R" "$((2*R+1))^2x403" "$T" "$S"
done

echo
echo "next:  python3 analysis/analyze_scan.py"
echo
echo "NOTE: src/constants.h is left at R = 11 mm. Restore the production geometry"
echo "      with  ./configure.sh pipe 30  before any other run."
