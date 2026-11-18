#!/bin/bash
# Set the complete run configuration in src/constants.h.
#
# Every mode writes EVERY parameter it could depend on, so switching between
# modes cannot leave a stale setting behind. An earlier version only wrote the
# parameters each mode "owned", which let an offset run's SPACE_CHARGE=0 and
# BENCH_FILE survive into a subsequent benchmark run.
#
#   ./configure.sh prod  [weight]          production, slice-by-slice injection
#   ./configure.sh bench                   on-axis ASTRA benchmark (bench.ini)
#   ./configure.sh pipe  <R_mm>            boundary scan, benchmark bunch
#   ./configure.sh offset <d_mm> <on|off>  off-axis study, paired SC on/off
#   ./configure.sh grid  <dx_mm>           cell size for the resolution study
#   ./configure.sh show                    print current settings
set -e

NI_VALUE=6000                     # NI in A, peak on-axis 29.17 mT
                                  # PIC-optimised: waist at the exit (alpha_x ~ 0)
BENCH_MACRO_FAC=1.513441e4        # 2.4248 fC per macroparticle in bench.ini

set_grid() {   # $1 = pipe radius mm, $2 = cell size mm
    local NXY NZ
    NXY=$(python3 -c "print(int(round(2*$1/$2))+1)")
    NZ=$(python3 -c "print(int(round(402.0/$2))+1)")
    sed -i "s/constexpr double R = [0-9.]*;/constexpr double R = 0.0$1;/" src/constants.h
    sed -i "s/constexpr int N_x = [0-9]*;/constexpr int N_x = ${NXY};/"   src/constants.h
    sed -i "s/constexpr int N_y = [0-9]*;/constexpr int N_y = ${NXY};/"   src/constants.h
    sed -i "s/constexpr int N_z = [0-9]*;/constexpr int N_z = ${NZ};/"    src/constants.h
}

set_common() { # $1 BENCHMARK_MODE, $2 SPACE_CHARGE, $3 macro_fac, $4 bench file
    sed -i "s/#define BENCHMARK_MODE .*/#define BENCHMARK_MODE $1/"              src/constants.h
    sed -i "s/#define SPACE_CHARGE .*/#define SPACE_CHARGE $2/"                  src/constants.h
    sed -i "s/constexpr double macro_fac = .*/constexpr double macro_fac = $3;/" src/constants.h
    sed -i "s|#define BENCH_FILE .*|#define BENCH_FILE  \"$4\"|"                 src/constants.h
    sed -i "s/constexpr double NI = [0-9.]*;/constexpr double NI = ${NI_VALUE};/" src/constants.h
}

show() {
    echo "--- src/constants.h ---"
    grep -nE "define BENCHMARK_MODE|define SPACE_CHARGE|BENCH_FILE|macro_fac *=|double NI *=|double R =|int N_x =|int N_z =|USE_SOR|USE_FIELD_TABLE|BEAM_SELF_B|beam_emit *=" src/constants.h
    echo "-------------------"
}

case "$1" in
  show) show ;;

  prod)
    W="${2:-1.0e3}"
    set_grid 30 1
    set_common 0 1 "$W" "bench.ini"
    echo "configured: PRODUCTION, weight ${W}, NI = ${NI_VALUE}, R = 30 mm, dx = 1 mm"
    show ;;

  bench)
    set_grid 30 1
    set_common 1 1 "${BENCH_MACRO_FAC}" "bench.ini"
    echo "configured: ASTRA BENCHMARK, bench.ini, space charge ON, R = 30 mm, dx = 1 mm"
    [ -f bench.ini ] || echo "WARNING: bench.ini not found in $(pwd)"
    show ;;

  pipe)
    RMM="${2:-30}"
    set_grid "$RMM" 1
    set_common 1 1 "${BENCH_MACRO_FAC}" "bench.ini"
    echo "configured: PIPE SCAN, R = ${RMM} mm, dx = 1 mm, space charge ON"
    show ;;

  offset)
    D="${2:-8}"; SC="${3:-on}"
    [ "$SC" = "on" ] && SCV=1 || SCV=0
    set_grid 30 1
    set_common 1 "$SCV" "${BENCH_MACRO_FAC}" "bench_d${D}.ini"
    echo "configured: OFFSET STUDY, d = ${D} mm, space charge ${SC}, R = 30 mm"
    [ -f "bench_d${D}.ini" ] || echo "WARNING: bench_d${D}.ini not found"
    show ;;

  grid)
    DX="${2:-1}"
    set_grid 30 "$DX"
    set_common 1 1 "${BENCH_MACRO_FAC}" "bench.ini"
    echo "configured: RESOLUTION STUDY, dx = ${DX} mm, R = 30 mm, benchmark bunch"
    show ;;

  *)
    echo "usage: $0 {prod [weight] | bench | pipe <R_mm> | offset <d_mm> <on|off> | grid <dx_mm> | show}"
    exit 1 ;;
esac

echo
echo "now run:  make clean && make"
