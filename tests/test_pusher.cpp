// Standalone validation of the Boris pusher (host-side, no CUDA).
// Reproduces the kernel arithmetic exactly so the fix can be checked without a GPU.
//   g++ -O2 -std=c++17 test_pusher.cpp -o test_pusher && ./test_pusher

#include <cstdio>
#include <cmath>

constexpr double vel_c     = 299792458.0;
constexpr double e_over_m  = 1.7588200084e11;
constexpr double rest_mE   = 510.99895e3;
constexpr double T0        = 50.0e3;
constexpr double rel_gamma0 = (T0 + rest_mE) / rest_mE;
constexpr double PI        = 3.14159265358979;

struct V3 { double x, y, z; };

// ---------------- original (non-relativistic) push ----------------
static void push_nonrel(V3 &v, V3 &r, V3 E, V3 B, double dt)
{
    const double qom = -e_over_m;
    double vxm = v.x + qom * E.x * dt * 0.5;
    double vym = v.y + qom * E.y * dt * 0.5;
    double vzm = v.z + qom * E.z * dt * 0.5;

    double tx = qom * B.x * dt * 0.5;
    double ty = qom * B.y * dt * 0.5;
    double tz = qom * B.z * dt * 0.5;
    double t2 = tx * tx + ty * ty + tz * tz;
    double sx = 2.0 * tx / (1.0 + t2);
    double sy = 2.0 * ty / (1.0 + t2);
    double sz = 2.0 * tz / (1.0 + t2);

    double vpx = vxm + (vym * tz - vzm * ty);
    double vpy = vym + (vzm * tx - vxm * tz);
    double vpz = vzm + (vxm * ty - vym * tx);

    v.x = vxm + (vpy * sz - vpz * sy) + qom * E.x * dt * 0.5;
    v.y = vym + (vpz * sx - vpx * sz) + qom * E.y * dt * 0.5;
    v.z = vzm + (vpx * sy - vpy * sx) + qom * E.z * dt * 0.5;

    r.x += v.x * dt;  r.y += v.y * dt;  r.z += v.z * dt;
}

// ---------------- corrected (relativistic) push ----------------
static void push_rel(V3 &v, V3 &r, V3 E, V3 B, double dt)
{
    const double qom = -e_over_m;
    const double c2_inv = 1.0 / (vel_c * vel_c);

    double v2  = v.x * v.x + v.y * v.y + v.z * v.z;
    double gam = 1.0 / sqrt(1.0 - v2 * c2_inv);
    double ux = v.x * gam, uy = v.y * gam, uz = v.z * gam;

    double uxm = ux + qom * E.x * dt * 0.5;
    double uym = uy + qom * E.y * dt * 0.5;
    double uzm = uz + qom * E.z * dt * 0.5;

    double gam_m = sqrt(1.0 + (uxm * uxm + uym * uym + uzm * uzm) * c2_inv);
    double h = dt * 0.5 / gam_m;

    double tx = qom * B.x * h, ty = qom * B.y * h, tz = qom * B.z * h;
    double t2 = tx * tx + ty * ty + tz * tz;
    double sx = 2.0 * tx / (1.0 + t2);
    double sy = 2.0 * ty / (1.0 + t2);
    double sz = 2.0 * tz / (1.0 + t2);

    double upx = uxm + (uym * tz - uzm * ty);
    double upy = uym + (uzm * tx - uxm * tz);
    double upz = uzm + (uxm * ty - uym * tx);

    ux = uxm + (upy * sz - upz * sy) + qom * E.x * dt * 0.5;
    uy = uym + (upz * sx - upx * sz) + qom * E.y * dt * 0.5;
    uz = uzm + (upx * sy - upy * sx) + qom * E.z * dt * 0.5;

    double gn = sqrt(1.0 + (ux * ux + uy * uy + uz * uz) * c2_inv);
    v.x = ux / gn;  v.y = uy / gn;  v.z = uz / gn;
    r.x += v.x * dt;  r.y += v.y * dt;  r.z += v.z * dt;
}

int main()
{
    const double beta0 = sqrt(rel_gamma0 * rel_gamma0 - 1.0) / rel_gamma0;
    const double v0    = beta0 * vel_c;
    printf("50 keV electron:  gamma = %.6f   beta = %.8f   v = %.6e m/s\n\n",
           rel_gamma0, beta0, v0);

    // ---- Test 1: uniform Bz, gyration ----
    // Analytic: omega_c = |q|B/(gamma m), r_L = gamma m v_perp/(|q|B) = v_perp/omega_c
    {
        const double B0 = 0.05;                              // Tesla
        const double wc = e_over_m * B0 / rel_gamma0;        // rad/s
        const double rL = v0 / wc;
        const double Tc = 2.0 * PI / wc;
        const double dt = Tc / 2000.0;
        const int    nsteps = 2000;                          // exactly one period

        printf("Test 1: uniform Bz = %.3f T, v_perp = v0\n", B0);
        printf("  analytic  omega_c = %.6e rad/s   r_L = %.6e m   T_c = %.6e s\n", wc, rL, Tc);

        for (int rel = 0; rel < 2; ++rel) {
            V3 v{v0, 0, 0}, r{0, 0, 0};
            V3 E{0, 0, 0}, B{0, 0, B0};
            double gmax = 0, gmin = 1e30, rmax = 0;
            for (int n = 0; n < nsteps; ++n) {
                rel ? push_rel(v, r, E, B, dt) : push_nonrel(v, r, E, B, dt);
                double v2 = v.x * v.x + v.y * v.y + v.z * v.z;
                double g  = 1.0 / sqrt(1.0 - v2 / (vel_c * vel_c));
                gmax = fmax(gmax, g); gmin = fmin(gmin, g);
                rmax = fmax(rmax, sqrt(r.x * r.x + r.y * r.y));
            }
            // after one full period the particle should return to the origin
            double closure = sqrt(r.x * r.x + r.y * r.y) / rL;
            printf("  %-14s  r_L(meas) = %.6e  err = %+7.3f%%   gamma drift = %.2e   closure = %.2e\n",
                   rel ? "relativistic" : "non-rel.",
                   rmax / 2.0, 100.0 * (rmax / 2.0 - rL) / rL, gmax - gmin, closure);
        }
    }

    // ---- Test 2: uniform Ez, linear acceleration ----
    // Analytic: u_z(t) = u_z(0) + (q/m) E_z t   (exact for the relativistic eqn)
    {
        const double E0 = 1.0e6;      // V/m
        const double dt = 1.0e-12;
        const int nsteps = 1000;      // 1 ns
        const double t_end = nsteps * dt;

        V3 E{0, 0, -E0}, B{0, 0, 0};  // -Ez accelerates an electron in +z
        printf("\nTest 2: uniform Ez = %.1e V/m for %.1f ps\n", -E0, t_end * 1e12);

        double u0 = rel_gamma0 * v0;
        double u_exact = u0 + (-e_over_m) * (-E0) * t_end;
        double g_exact = sqrt(1.0 + (u_exact * u_exact) / (vel_c * vel_c));
        printf("  analytic    u_z = %.8e   gamma = %.8f   KE = %.4f keV\n",
               u_exact, g_exact, (g_exact - 1.0) * rest_mE * 1e-3);

        for (int rel = 0; rel < 2; ++rel) {
            V3 v{0, 0, v0}, r{0, 0, 0};
            for (int n = 0; n < nsteps; ++n)
                rel ? push_rel(v, r, E, B, dt) : push_nonrel(v, r, E, B, dt);
            double g = 1.0 / sqrt(1.0 - (v.z * v.z) / (vel_c * vel_c));
            double u = g * v.z;
            printf("  %-14s  u_z = %.8e   gamma = %.8f   KE = %.4f keV   err = %+7.3f%%\n",
                   rel ? "relativistic" : "non-rel.", u, g,
                   (g - 1.0) * rest_mE * 1e-3, 100.0 * (u - u_exact) / u_exact);
        }
    }

    // ---- Test 3: size of the self-magnetic-field correction ----
    {
        printf("\nTest 3: beam self-field correction at beta = %.6f\n", beta0);
        printf("  net radial force factor (1 - beta^2) = 1/gamma^2 = %.6f\n",
               1.0 - beta0 * beta0);
        printf("  electrostatic-only overestimates space-charge defocusing by %.2f%%\n",
               100.0 * (1.0 / (1.0 - beta0 * beta0) - 1.0));
    }
    return 0;
}
