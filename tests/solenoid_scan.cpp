// Solenoid tuning via the rms envelope equation.
//   sigma'' + k_s^2 sigma - K/(4 sigma) - eps^2/sigma^3 = 0
//   k_s = Bz(z) / (2 B_rho),   K = 2I/(I_A beta^3 gamma^3)
//
// Bz(z) on axis is computed with the same Gauss-Legendre quadrature used by the
// CUDA kernel (host port of fBs), then scaled by the f_in/f_out shielding fit.
// Because mag_factor is linear in NI, the profile shape is computed once and
// rescaled for each trial NI.
//
//   g++ -O2 -std=c++17 solenoid_scan.cpp -o solenoid_scan && ./solenoid_scan

#include <cstdio>
#include <cmath>
#include <vector>
#include "solenoid_table.h"

// 1 = use the tabulated COMSOL map (matches USE_FIELD_TABLE in constants.h)
// 0 = use the Biot-Savart quadrature + f_in/f_out fit
#define SCAN_USE_TABLE 1

constexpr double PI     = 3.14159265358979;
constexpr double MU_0   = 4 * PI * 1e-7;
constexpr double vel_c  = 299792458.0;
constexpr double m_e    = 9.109383714e-31;
constexpr double e_chg  = 1.60217663e-19;

constexpr double H      = 0.402;      // domain length (m)
constexpr double R_pipe = 0.03;       // beam pipe radius (m)
constexpr double L      = 0.25;       // solenoid length (m)
constexpr double a_sol  = 0.032;
constexpr double b_sol  = 0.0368;

constexpr double rest_mE    = 510.99895e3;
constexpr double T0         = 50.0e3;
constexpr double rel_gamma0 = (T0 + rest_mE) / rest_mE;

constexpr double R0_beam  = 4.0e-3;
constexpr double beam_emit = 30.0e-6;        // normalized rms emittance, m-rad (30 mm-mrad)
constexpr double I_peak   = 1.0;             // A

// Shielding fit, manuscript Table 1. Must match fit_* in constants.h.
constexpr double f_a0 = 0.500501, f_b0 = 0.004670;
constexpr double f_a1 = -3.066358e-02, f_a2 = 8.985148e-04,
                 f_a3 = -7.527939e-06, f_a4 = 1.857738e-08;

static double f_in(double z_mm)  { return f_a0 * (1.0 + cosh(f_b0 * z_mm)); }
static double f_out(double z_mm) {
    double az = fabs(z_mm), z2 = z_mm * z_mm;
    return 1.0 + f_a1 * az + f_a2 * z2 + f_a3 * az * z2 + f_a4 * z2 * z2;
}

// ---- host port of the axial integrand fBs (mag_factor factored out) ----
static double fBs_shape(double x, double y, double s, double phi) {
    if (x == 0 && y == 0) {
        x = y = 1e-12;
        if (s == 0) s = 1e-12;
        if (s == L) s = L - 1e-12;
    }
    double C   = x * cos(phi) + y * sin(phi);
    double B   = x * x + y * y - C * C;
    double B_l = B + (s - L) * (s - L);
    double B_r = B + s * s;

    double sb_l = sqrt((b_sol - C) * (b_sol - C) + B_l);
    double sa_l = sqrt((a_sol - C) * (a_sol - C) + B_l);
    double sb_r = sqrt((b_sol - C) * (b_sol - C) + B_r);
    double sa_r = sqrt((a_sol - C) * (a_sol - C) + B_r);

    double I_l = (L - s) * log((b_sol - C + sb_l) / (a_sol - C + sa_l))
        + 0.5 * C * log(((sb_l - (L - s)) * (sa_l + (L - s))) / ((sb_l + (L - s)) * (sa_l - (L - s))))
        + sqrt(B) * (atan(((L - s) * (a_sol - C)) / (sqrt(B) * sa_l))
                   - atan(((L - s) * (b_sol - C)) / (sqrt(B) * sb_l)));

    double I_r = s * log((b_sol - C + sb_r) / (a_sol - C + sa_r))
        + 0.5 * C * log(((sb_r - s) * (sa_r + s)) / ((sb_r + s) * (sa_r - s)))
        + sqrt(B) * (atan((s * (a_sol - C)) / (sqrt(B) * sa_r))
                   - atan((s * (b_sol - C)) / (sqrt(B) * sb_r)));

    return I_l + I_r;
}

static const double gl_nodes[64] = {
 -0.0243502926634244, 0.0243502926634244, -0.0729931217877990, 0.0729931217877990,
 -0.1214628192961206, 0.1214628192961206, -0.1696444204239928, 0.1696444204239928,
 -0.2174236437400071, 0.2174236437400071, -0.2646871622087674, 0.2646871622087674,
 -0.3113228719902110, 0.3113228719902110, -0.3572201583376681, 0.3572201583376681,
 -0.4022701579639916, 0.4022701579639916, -0.4463660172534641, 0.4463660172534641,
 -0.4894031457070530, 0.4894031457070530, -0.5312794640198946, 0.5312794640198946,
 -0.5718956462026340, 0.5718956462026340, -0.6111553551723933, 0.6111553551723933,
 -0.6489654712546573, 0.6489654712546573, -0.6852363130542333, 0.6852363130542333,
 -0.7198818501716109, 0.7198818501716109, -0.7528199072605319, 0.7528199072605319,
 -0.7839723589433414, 0.7839723589433414, -0.8132653151227975, 0.8132653151227975,
 -0.8406292962525803, 0.8406292962525803, -0.8659993981540928, 0.8659993981540928,
 -0.8893154459951141, 0.8893154459951141, -0.9105221370785028, 0.9105221370785028,
 -0.9295691721319396, 0.9295691721319396, -0.9464113748584028, 0.9464113748584028,
 -0.9610087996520538, 0.9610087996520538, -0.9733268277899110, 0.9733268277899110,
 -0.9833362538846260, 0.9833362538846260, -0.9910133714767443, 0.9910133714767443,
 -0.9963401167719553, 0.9963401167719553, -0.9993050417357722, 0.9993050417357722 };

static const double gl_w[64] = {
 0.0486909570091397,0.0486909570091397,0.0485754674415034,0.0485754674415034,
 0.0483447622348030,0.0483447622348030,0.0479993885964583,0.0479993885964583,
 0.0475401657148303,0.0475401657148303,0.0469681828162100,0.0469681828162100,
 0.0462847965813144,0.0462847965813144,0.0454916279274181,0.0454916279274181,
 0.0445905581637566,0.0445905581637566,0.0435837245293235,0.0435837245293235,
 0.0424735151236536,0.0424735151236536,0.0412625632426235,0.0412625632426235,
 0.0399537411327203,0.0399537411327203,0.0385501531786156,0.0385501531786156,
 0.0370551285402400,0.0370551285402400,0.0354722132568824,0.0354722132568824,
 0.0338051618371416,0.0338051618371416,0.0320579283548516,0.0320579283548516,
 0.0302346570724025,0.0302346570724025,0.0283396726142595,0.0283396726142595,
 0.0263774697150547,0.0263774697150547,0.0243527025687109,0.0243527025687109,
 0.0222701738083833,0.0222701738083833,0.0201348231535302,0.0201348231535302,
 0.0179517157756973,0.0179517157756973,0.0157260304760247,0.0157260304760247,
 0.0134630478967186,0.0134630478967186,0.0111681394601311,0.0111681394601311,
 0.0088467598263639,0.0088467598263639,0.0065044579689784,0.0065044579689784,
 0.0041470332605625,0.0041470332605625,0.0017832807216964,0.0017832807216964 };

// On-axis Bz per unit NI (Tesla per Ampere-turn).
static double Bz_shape(double z) {
#if SCAN_USE_TABLE
    double zi = (z - TBL_Z0) / TBL_DZ;
    int i = (int)floor(zi);
    if (i < 0)         { i = 0;         zi = 0.0; }
    if (i > TBL_N - 2) { i = TBL_N - 2; zi = (double)(TBL_N - 1); }
    double w = zi - (double)i;
    return tbl_B0[i] * (1.0 - w) + tbl_B0[i + 1] * w;
#else
    double s = z + 0.5 * L;         // solenoid spans s in [0, L], i.e. z in [-L/2, L/2]
    double acc = 0.0;
    for (int n = 0; n < 64; ++n) {
        double theta = PI * (1.0 + gl_nodes[n]);
        acc += PI * gl_w[n] * fBs_shape(0.0, 0.0, s, theta);
    }
    double mag_per_NI = 1e-7 / (L * (b_sol - a_sol));
    double Bz = mag_per_NI * acc;
    double zmm = z * 1e3;
    Bz *= (fabs(z) <= 0.5 * L) ? f_in(zmm) : f_out(zmm);
    return Bz;
#endif
}

int main() {
    const double beta0 = sqrt(rel_gamma0 * rel_gamma0 - 1.0) / rel_gamma0;
    const double Brho  = rel_gamma0 * beta0 * m_e * vel_c / e_chg;
    const double I_A   = 4.0 * PI * 8.85418782e-12 * m_e * vel_c * vel_c * vel_c / e_chg;
    const double K     = 2.0 * I_peak / (I_A * pow(beta0, 3) * pow(rel_gamma0, 3));
    const double eps   = beam_emit / (beta0 * rel_gamma0);   // geometric rms emittance
    const double sig0  = R0_beam / 2.0;                      // rms size of a uniform disc
    const double sigp0 = 0.0;                                // waist at injection

    printf("gamma = %.6f  beta = %.6f  Brho = %.6e T.m\n", rel_gamma0, beta0, Brho);
    printf("Alfven current I_A = %.1f A,  perveance K = %.4e\n", I_A, K);
    printf("geometric rms emittance = %.4e m-rad,  sigma0 = %.3f mm, sigma0' = %.1f mrad\n",
           eps, sig0 * 1e3, sigp0 * 1e3);
    printf("initial divergence if drifting free: eps/sigma0 = %.1f mrad\n\n",
           1e3 * eps / sig0);

    // ---- tabulate the field shape once ----
    const int NZ = 4020;                      // 0.1 mm resolution
    const double dz = H / NZ;
    std::vector<double> shape(NZ + 1);
    double peak = 0.0;
    for (int i = 0; i <= NZ; ++i) {
        double z = -0.5 * H + i * dz;
        shape[i] = Bz_shape(z);
        if (fabs(shape[i]) > fabs(peak)) peak = shape[i];
    }
    printf("field check: peak Bz = %.6e T per A-turn\n", peak);
    printf("  ideal infinite solenoid mu0*NI/L = %.6e T per A-turn (ratio %.4f)\n",
           MU_0 / L, peak / (MU_0 / L));
    printf("  => at NI = 5000: peak = %.1f G   (COMSOL data: 243.1 G)\n\n",
           peak * 5000 * 1e4);

    // ---- envelope integration for a given NI ----
    auto run = [&](double NI, double* sig_exit, double* sigp_exit, double* sig_max) {
        double s = sig0, sp = sigp0;
        *sig_max = s;
        auto acc = [&](double sv, int i) {
            double ks = NI * shape[i] / (2.0 * Brho);
            return -ks * ks * sv + K / (4.0 * sv) + eps * eps / (sv * sv * sv);
        };
        for (int i = 0; i < NZ; ++i) {
            // RK4 on (sigma, sigma'); field index interpolated at the midpoint
            double k1s = sp,                    k1p = acc(s, i);
            double k2s = sp + 0.5 * dz * k1p,   k2p = acc(s + 0.5 * dz * k1s, i);
            double k3s = sp + 0.5 * dz * k2p,   k3p = acc(s + 0.5 * dz * k2s, i);
            double k4s = sp + dz * k3p,         k4p = acc(s + dz * k3s, i + 1);
            s  += dz / 6.0 * (k1s + 2 * k2s + 2 * k3s + k4s);
            sp += dz / 6.0 * (k1p + 2 * k2p + 2 * k3p + k4p);
            if (!(s > 0) || !std::isfinite(s)) { s = 1e-9; }
            if (s > *sig_max) *sig_max = s;
        }
        *sig_exit = s; *sigp_exit = sp;
    };

    printf("  NI [A-t]   peak Bz [G]   sigma_exit [mm]   sigma'_exit [mrad]   max 2sigma [mm]\n");
    printf("  ---------------------------------------------------------------------------\n");
    double prev_sp = 0, prev_NI = 0;
    std::vector<std::pair<double,double>> brackets;
    for (double NI = 500; NI <= 14000; NI += 500) {
        double se, spe, smax;
        run(NI, &se, &spe, &smax);
        printf("  %8.0f   %9.1f   %13.3f   %16.2f   %13.2f%s\n",
               NI, peak * NI * 1e4, se * 1e3, spe * 1e3, 2 * smax * 1e3,
               (2 * smax > R_pipe) ? "   <-- hits pipe" : "");
        if (prev_NI > 0 && prev_sp * spe < 0) brackets.push_back({prev_NI, NI});
        prev_sp = spe; prev_NI = NI;
    }

    printf("\n  parallel-beam solutions (sigma'_exit = 0):\n");
    for (auto& br : brackets) {
        double lo = br.first, hi = br.second;
        for (int it = 0; it < 60; ++it) {
            double mid = 0.5 * (lo + hi);
            double se, spe, smax; run(mid, &se, &spe, &smax);
            double selo, splo, smaxlo; run(lo, &selo, &splo, &smaxlo);
            if (splo * spe <= 0) hi = mid; else lo = mid;
        }
        double NI = 0.5 * (lo + hi), se, spe, smax;
        run(NI, &se, &spe, &smax);
        printf("    NI = %8.1f A-turns  ->  peak Bz = %6.1f G, sigma_exit = %.3f mm, "
               "max 2sigma = %.2f mm%s\n",
               NI, peak * NI * 1e4, se * 1e3, 2 * smax * 1e3,
               (2 * smax > R_pipe) ? "  (BEAM SCRAPES PIPE)" : "");
    }
    return 0;
}
