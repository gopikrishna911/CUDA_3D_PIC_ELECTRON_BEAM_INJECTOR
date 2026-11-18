#!/bin/bash
# Second end-plane pass: separate the two planes. Two production runs with the
# same seed as run_zbc.sh, so they compare directly with prod_dirichlet and
# prod_neumann already in results_v2/zbc_check. About 8 minutes.
#
#   prod_neumann_exit      Z_NEUMANN = 2: Neumann at the exit only, entrance Dirichlet
#   prod_neumann_entrance  Z_NEUMANN = 3: Neumann at the entrance only, exit Dirichlet
#
# Needs patch_zbc.py and patch_zbc2.py applied.
# Existing result files that these runs overwrite are copied to
# results_v2/zbc_check/orig_* first and put back at the end.
#
#   bash scripts/run_zbc2.sh
set -e
cd "$(dirname "$0")/.."
grep -q "NEU_IN" src/constants.h || { echo "run patch_zbc.py and patch_zbc2.py first"; exit 1; }

OUT=results_v2/zbc_check
mkdir -p "$OUT"
SEED=20261103
KEEP="cuda.Xemit.001 cuda.Yemit.001 prod.Xemit.001 prod.Yemit.001 bunch_snapshot.csv
      particles_t9999_test2.csv exit_analysis.png benchmark_astra.png benchmark_comparison.csv"

for f in $KEEP; do
  if [ -f "$f" ] && [ ! -f "$OUT/orig_$f" ]; then cp -p "$f" "$OUT/orig_$f"; fi
done

# put defaults and the original files back however the script ends,
# including a failed build part-way through
restore() {
  sed -i "s/#define Z_NEUMANN .*/#define Z_NEUMANN 0/"   src/constants.h
  sed -i "s/#define FIXED_SEED .*/#define FIXED_SEED 0/" src/constants.h
  ./configure.sh bench > /dev/null
  for f in $KEEP; do
    if [ -f "$OUT/orig_$f" ]; then cp -p "$OUT/orig_$f" "$f"; fi
  done
}
trap restore EXIT

setz()    { sed -i "s/#define Z_NEUMANN .*/#define Z_NEUMANN $1/"   src/constants.h; }
setseed() { sed -i "s/#define FIXED_SEED .*/#define FIXED_SEED $1/" src/constants.h; }
build()   { make clean > /dev/null 2>&1; make > "$OUT/build_$1.log" 2>&1; }
record()  { grep -nE "define (Z_NEUMANN|FIXED_SEED|BENCHMARK_MODE|SPACE_CHARGE)|macro_fac *=|double NI *=|int N_z =" src/constants.h > "$OUT/$1.settings" || true; }

run_bench() {   # $1 = Z_NEUMANN value, $2 = tag
  echo "=== $2 ===  $(date +%T)"
  ./configure.sh bench > /dev/null; setz "$1"; setseed 0; record "$2"; build "$2"
  ./track > "$OUT/$2.log" 2>&1
  cp cuda.Xemit.001 "$OUT/$2.Xemit.001"
  python3 analysis/compare_astra.py "$OUT/$2.Xemit.001" astra.Xemit.001 > "$OUT/$2_vs_astra.txt"
  grep -E "difference" "$OUT/$2_vs_astra.txt" || true
}

run_prod() {    # $1 = Z_NEUMANN value, $2 = tag
  echo "=== $2 ===  $(date +%T)"
  ./configure.sh prod 1.0e4 > /dev/null; setz "$1"; setseed "$SEED"; record "$2"; build "$2"
  ./track > "$OUT/$2.log" 2>&1
  python3 analysis/analyze_exit.py particles_t9999_test2.csv > "$OUT/$2_exit.txt"
  mv particles_t9999_test2.csv "$OUT/$2_exit.csv"
  cp prod.Xemit.001 "$OUT/$2.Xemit.001"
  grep -E "sigma_x |eps_n,x|energy|alpha_x|correlation|transmission" "$OUT/$2_exit.txt" "$OUT/$2.log" | head -8
}

run_prod  2 prod_neumann_exit
run_prod  3 prod_neumann_entrance

restore
trap - EXIT
build restore
echo "=== done $(date +%T) ==="
tar czf zbc_results2.tar.gz --exclude='*.csv' --exclude='orig_*' "$OUT"/prod_neumann_e* "$OUT"/build_prod_neumann_e*
ls -la zbc_results2.tar.gz
