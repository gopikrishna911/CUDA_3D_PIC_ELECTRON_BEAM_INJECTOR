#include <algorithm>
// =====================================================================
//  test_image.cpp -- validation of the curved conducting boundary
//
//  A line charge lambda at radius d inside a grounded cylinder of radius R
//  has an image line charge -lambda at R^2/d. The field it produces at the
//  position of the real charge is
//
//      E_image = lambda * d / (2 pi eps0 (R^2 - d^2))
//
//  directed outward. This is the one quantity that is produced entirely by
//  the conducting wall: for a centred beam it vanishes, and a free-space
//  solver gives zero at any offset.
//
//  The test places a narrow, uniformly charged beam of radius a << R at an
//  offset d, spanning the full length of a long pipe so that the problem is
//  effectively two-dimensional, and evaluates E_x at the beam centroid. A
//  symmetric beam produces no field at its own centre, so whatever is
//  measured there is the image field.
//
//  Running it at three mesh spacings also gives the convergence order of the
//  boundary-adapted stencil.
//
//  build:  g++ -O3 -std=c++17 -fopenmp test_image.cpp -o test_image
//  run:    ./test_image
// =====================================================================

#include <cstdio>
#include <cmath>
#include <vector>
#include <string>
#include <omp.h>

static const double PI    = 3.14159265358979323846;
static const double EPS0  = 8.85418782e-12;

// ---- problem definition -------------------------------------------------
static const double R_PIPE = 0.020;      // pipe radius, m
static const double L_PIPE = 0.120;      // pipe length, m  (L/R = 6, so the
                                         //   grounded end planes are far
                                         //   enough away to be irrelevant at
                                         //   the mid-plane)
static const double A_BEAM = 0.002;      // beam radius, m
static const double LAMBDA = 8.083e-9;   // line charge density, C/m
                                         //   (the injector value, so the
                                         //    numbers are on a familiar scale)
static const double TOL    = 1e-10;      // residual reduction

struct Geom {
    int N, Nz;
    double h;
    std::vector<double> alx, bex, aly, bey, gam;
    std::vector<char>   in, xp, xm, yp, ym;
};

static Geom build_geom(double h)
{
    Geom g;
    g.h  = h;
    g.N  = (int)llround(2.0 * R_PIPE / h) + 1;
    g.Nz = (int)llround(L_PIPE / h) + 1;
    const int N = g.N;
    const double R = R_PIPE;

    auto pos    = [&](int i) { return -R + i * h; };
    auto inside = [&](double x, double y) { return std::sqrt(x*x + y*y) < R; };
    auto af = [&](double x, double y) {
        if ((x + h) * (x + h) + y * y > R * R) {
            double d = std::sqrt(R * R - y * y) - x; return d > 0 ? d / h : 1e-12; }
        return 1.0; };
    auto ab = [&](double x, double y) {
        if ((x - h) * (x - h) + y * y > R * R) {
            double d = x + std::sqrt(R * R - y * y); return d > 0 ? d / h : 1e-12; }
        return 1.0; };
    auto bf = [&](double x, double y) {
        if (x * x + (y + h) * (y + h) > R * R) {
            double d = std::sqrt(R * R - x * x) - y; return d > 0 ? d / h : 1e-12; }
        return 1.0; };
    auto bb = [&](double x, double y) {
        if (x * x + (y - h) * (y - h) > R * R) {
            double d = y + std::sqrt(R * R - x * x); return d > 0 ? d / h : 1e-12; }
        return 1.0; };

    size_t n2 = (size_t)N * N;
    g.alx.assign(n2, 0); g.bex.assign(n2, 0); g.aly.assign(n2, 0);
    g.bey.assign(n2, 0); g.gam.assign(n2, -1);
    g.in.assign(n2, 0); g.xp.assign(n2, 0); g.xm.assign(n2, 0);
    g.yp.assign(n2, 0); g.ym.assign(n2, 0);

    for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j) {
        size_t ij = (size_t)i * N + j;
        double x = pos(i), y = pos(j);
        g.in[ij] = inside(x, y);
        g.xp[ij] = (i + 1 < N) && inside(pos(i + 1), y);
        g.xm[ij] = (i - 1 >= 0) && inside(pos(i - 1), y);
        g.yp[ij] = (j + 1 < N) && inside(x, pos(j + 1));
        g.ym[ij] = (j - 1 >= 0) && inside(x, pos(j - 1));
        if (!g.in[ij]) continue;
        double ax = af(x, y), px = ab(x, y), by = bf(x, y), qy = bb(x, y);
        g.alx[ij] = 2.0 / (ax * (ax + px));
        g.bex[ij] = 2.0 / (px * (px + ax));
        g.aly[ij] = 2.0 / (by * (by + qy));
        g.bey[ij] = 2.0 / (qy * (qy + by));
        g.gam[ij] = -(g.alx[ij] + g.bex[ij] + g.aly[ij] + g.bey[ij] + 2.0);
    }
    return g;
}

static double omega_opt(const Geom& g)
{
    double rj = (2.0 * std::cos(PI / (g.N - 1)) + std::cos(PI / (g.Nz - 1))) / 3.0;
    return 2.0 / (1.0 + std::sqrt(1.0 - rj * rj));
}

// Uniform beam of radius A_BEAM centred at (d,0), spanning the full length.
// rho is stored already divided by eps0.
static void fill_rho(std::vector<double>& rho, const Geom& g, double d)
{
    const int N = g.N, Nz = g.Nz;
    std::fill(rho.begin(), rho.end(), 0.0);

    // Count the nodes the discrete beam actually occupies and normalise to
    // them, rather than to the continuum area pi a^2. A hard indicator lands
    // a different number of nodes inside the circle depending on where its
    // centre sits relative to the grid, so normalising to the continuum area
    // would make the delivered line charge -- and hence the image field --
    // depend spuriously on the offset.
    long n_in = 0;
    for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j) {
        double x = -R_PIPE + i * g.h - d, y = -R_PIPE + j * g.h;
        if (x * x + y * y <= A_BEAM * A_BEAM) ++n_in;
    }
    const double val = (LAMBDA / (n_in * g.h * g.h)) / EPS0;

    for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j) {
        double x = -R_PIPE + i * g.h - d, y = -R_PIPE + j * g.h;
        if (x * x + y * y > A_BEAM * A_BEAM) continue;
        for (int k = 0; k < Nz; ++k) rho[((size_t)i * N + j) * Nz + k] = val;
    }
}

static void sweep(std::vector<double>& phi, const std::vector<double>& rho,
                  const Geom& g, double w, int colour)
{
    const int N = g.N, Nz = g.Nz;
    const double h2 = g.h * g.h;
#pragma omp parallel for collapse(2) schedule(static)
    for (int i = 1; i < N - 1; ++i)
    for (int j = 1; j < N - 1; ++j) {
        size_t ij = (size_t)i * N + j;
        if (!g.in[ij]) continue;
        size_t base = ij * Nz;
        for (int k = 1; k < Nz - 1; ++k) {
            if (((i + j + k) & 1) != colour) continue;
            double uA = g.xp[ij] ? phi[base + (size_t)N * Nz + k] : 0.0;
            double uP = g.xm[ij] ? phi[base - (size_t)N * Nz + k] : 0.0;
            double uB = g.yp[ij] ? phi[base + Nz + k] : 0.0;
            double uQ = g.ym[ij] ? phi[base - Nz + k] : 0.0;
            double gs = -(g.alx[ij]*uA + g.bex[ij]*uP + g.aly[ij]*uB + g.bey[ij]*uQ
                          + phi[base + k + 1] + phi[base + k - 1]
                          + h2 * rho[base + k]) / g.gam[ij];
            phi[base + k] += w * (gs - phi[base + k]);
        }
    }
}

static double residual(const std::vector<double>& phi,
                       const std::vector<double>& rho, const Geom& g)
{
    const int N = g.N, Nz = g.Nz;
    const double h2 = g.h * g.h;
    double m = 0.0;
#pragma omp parallel for collapse(2) schedule(static) reduction(max:m)
    for (int i = 1; i < N - 1; ++i)
    for (int j = 1; j < N - 1; ++j) {
        size_t ij = (size_t)i * N + j;
        if (!g.in[ij]) continue;
        size_t base = ij * Nz;
        for (int k = 1; k < Nz - 1; ++k) {
            double uA = g.xp[ij] ? phi[base + (size_t)N * Nz + k] : 0.0;
            double uP = g.xm[ij] ? phi[base - (size_t)N * Nz + k] : 0.0;
            double uB = g.yp[ij] ? phi[base + Nz + k] : 0.0;
            double uQ = g.ym[ij] ? phi[base - Nz + k] : 0.0;
            double r = std::fabs(g.alx[ij]*uA + g.bex[ij]*uP + g.aly[ij]*uB
                                 + g.bey[ij]*uQ + phi[base + k + 1]
                                 + phi[base + k - 1] + g.gam[ij]*phi[base + k]
                                 + h2 * rho[base + k]);
            if (r > m) m = r;
        }
    }
    return m;
}

// E_x at the beam centroid, by central difference
static double Ex_at(const std::vector<double>& phi, const Geom& g, double d)
{
    int ic = (int)llround((d + R_PIPE) / g.h);
    int jc = (g.N - 1) / 2, kc = (g.Nz - 1) / 2;
    size_t s = (size_t)g.N * g.Nz;
    size_t c = ((size_t)ic * g.N + jc) * g.Nz + kc;
    return -(phi[c + s] - phi[c - s]) / (2.0 * g.h);
}

int main()
{
    const double offsets[] = {0.000, 0.002, 0.004, 0.006, 0.008, 0.010, 0.012};
    const double meshes[]  = {0.001, 0.0005, 0.00025};
    const int    nd = sizeof(offsets) / sizeof(offsets[0]);

    printf("Conducting-boundary validation against the analytic image charge\n");
    printf("pipe R = %.0f mm, length %.0f mm, beam radius %.0f mm, "
           "lambda = %.3f nC/m\n\n",
           R_PIPE*1e3, L_PIPE*1e3, A_BEAM*1e3, LAMBDA*1e9);

    FILE* fp = fopen("image_validation.csv", "w");
    fprintf(fp, "h_mm,d_mm,d_over_R,Ex_num,Ex_ana,rel_err_pct\n");

    for (double h : meshes) {
        Geom g = build_geom(h);
        double w = omega_opt(g);
        size_t tot = (size_t)g.N * g.N * g.Nz;
        printf("mesh h = %.2f mm  (%d x %d x %d = %.2e nodes, omega = %.5f)\n",
               h*1e3, g.N, g.N, g.Nz, (double)tot, w);
        printf("   %8s %9s %14s %14s %11s\n",
               "d (mm)", "d/R", "E_x numeric", "E_x analytic", "difference");

        std::vector<double> rho(tot), phi(tot);
        for (int q = 0; q < nd; ++q) {
            double d = offsets[q];
            fill_rho(rho, g, d);
            std::fill(phi.begin(), phi.end(), 0.0);

            double r0 = residual(phi, rho, g), r = r0;
            for (int it = 0; it < 200000 && r > TOL * r0; ++it) {
                sweep(phi, rho, g, w, 0);
                sweep(phi, rho, g, w, 1);
                if (it % 20 == 19) r = residual(phi, rho, g);
            }

            double num = Ex_at(phi, g, d);
            double ana = LAMBDA * d /
                         (2.0 * PI * EPS0 * (R_PIPE*R_PIPE - d*d));
            if (d == 0.0) {
                printf("   %8.1f %9.3f %14.4e %14.4e %10s\n",
                       d*1e3, 0.0, num, 0.0, "(null test)");
            } else {
                printf("   %8.1f %9.3f %14.4e %14.4e %10.2f%%\n",
                       d*1e3, d/R_PIPE, num, ana, 100.0*(num/ana - 1.0));
            }
            fprintf(fp, "%.5f,%.3f,%.4f,%.6e,%.6e,%.4f\n",
                    h*1e3, d*1e3, d/R_PIPE, num, ana,
                    d == 0.0 ? 0.0 : 100.0*(num/ana - 1.0));
        }
        printf("\n");
    }
    fclose(fp);
    printf("wrote image_validation.csv\n\n");
    printf("The d = 0 row is a null test: a centred beam has no image field,\n");
    printf("so E_x there measures the residual asymmetry of the discretisation.\n");
    return 0;
}
