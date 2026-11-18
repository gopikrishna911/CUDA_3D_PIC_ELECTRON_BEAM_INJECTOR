#!/bin/bash
# ASTRA paired offset runs (space charge on / off) for every bench_d*.ini, each
# with its own input file so every run keeps its own Xemit output.
# The space-charge-off runs take seconds; the on runs a few minutes each.
#
#   bash scripts/run_astra_offset.sh 2>&1 | tee astra_offset_run.log
set -e
cd "$(dirname "$0")/../astra"
[ -f bench_offset_study.in ] || { echo "bench_offset_study.in not found"; exit 1; }
mkdir -p offset_v2
for ini in bench_d*.ini; do
  D=${ini#bench_d}; D=${D%.ini}
  for SC in on off; do
    IN=astra_d${D}_${SC}.in
    sed -e "s/Distribution *= *'[^']*'/Distribution = '$ini'/" bench_offset_study.in > "$IN"
    [ "$SC" = off ] && sed -i 's/^\( *LSPCH *= *\)T/\1F/' "$IN"
    grep -nE "Distribution|LSPCH" "$IN" | head -3
    echo "=== d = $D mm, space charge $SC  $(date +%T)"
    ./Astra "$IN" > "offset_v2/astra_d${D}_${SC}.log" 2>&1
    cp "astra_d${D}_${SC}.Xemit.001" offset_v2/
  done
done
tar czf astra_offset_v2.tar.gz offset_v2
ls -la astra_offset_v2.tar.gz
