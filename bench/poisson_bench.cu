// =====================================================================
//  poisson_bench.cu -- CPU vs GPU scaling study of the field solver
//
//  Both paths run the SAME algorithm: red-black successive over-relaxation
//  with the Shortley-Weller boundary-adapted stencil, the same precomputed
//  transverse geometry, the same optimal relaxation factor derived from the
//  mesh, and the same true-residual stopping criterion. The comparison
//  therefore measures the gain from parallelisation for a fixed method, not
//  the difference between a fast method and a slow one.
//
//  The CPU path is OpenMP-parallel, so the GPU can be compared against a
//  single core and against the full socket.
//
//  build:
//     nvcc -O3 -arch=sm_86 -std=c++17 -Xcompiler -fopenmp \
//          poisson_bench.cu -o poisson_bench
//  run:
//     ./poisson_bench                 # default sizes
//     ./poisson_bench 32 64 96 128    # explicit sizes
// =====================================================================

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <chrono>
#include <string>
#include <omp.h>
#include <cuda_runtime.h>

static const double PI    = 3.14159265358979;
static const double DX    = 1.0e-3;      // 1 mm cells, as in the production mesh
static const double TOL_R = 1.0e-6;      // residual reduction, relative to the
                                         // initial residual r0 = h^2*max|rho|.
                                         // Using TOL_R as an ABSOLUTE tolerance
                                         // is wrong here: with rho ~ 1 and
                                         // h^2 = 1e-6 the residual starts at
                                         // ~1e-6, so the test passes at once.
static const int    MAXIT = 200000;
static const double MIN_T = 0.5;         // repeat short cases until this much
                                         // wall time has accumulated, so the
                                         // small meshes are not dominated by
                                         // timer resolution

// ---------------------------------------------------------------------
//  Geometry: Shortley-Weller coefficients and in-domain masks depend only
//  on the transverse indices, so there are N*N of them, not N*N*Nz.
// ---------------------------------------------------------------------
struct Geom {
    int N;
    double R;
    std::vector<double> alx, bex, aly, bey, gam;
    std::vector<char>   in, xp, xm, yp, ym;
};

static Geom build_geom(int N)
{
    Geom g;
    g.N = N;
    g.R = 0.5 * (N - 1) * DX;
    const double R = g.R;
    auto pos    = [&](int i) { return -R + i * DX; };
    auto inside = [&](double x, double y) { return sqrt(x * x + y * y) < R; };
    auto af = [&](double x, double y) {
        if ((x + DX) * (x + DX) + y * y > R * R) {
            double d = sqrt(R * R - y * y) - x; return d > 0 ? d / DX : 0.0; }
        return 1.0; };
    auto ab = [&](double x, double y) {
        if ((x - DX) * (x - DX) + y * y > R * R) {
            double d = x + sqrt(R * R - y * y); return d > 0 ? d / DX : 0.0; }
        return 1.0; };
    auto bf = [&](double x, double y) {
        if (x * x + (y + DX) * (y + DX) > R * R) {
            double d = sqrt(R * R - x * x) - y; return d > 0 ? d / DX : 0.0; }
        return 1.0; };
    auto bb = [&](double x, double y) {
        if (x * x + (y - DX) * (y - DX) > R * R) {
            double d = y + sqrt(R * R - x * x); return d > 0 ? d / DX : 0.0; }
        return 1.0; };

    size_t n2 = (size_t)N * N;
    g.alx.resize(n2); g.bex.resize(n2); g.aly.resize(n2);
    g.bey.resize(n2); g.gam.resize(n2);
    g.in.resize(n2); g.xp.resize(n2); g.xm.resize(n2);
    g.yp.resize(n2); g.ym.resize(n2);

    for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j) {
        size_t ij = (size_t)i * N + j;
        double x = pos(i), y = pos(j);
        g.in[ij] = inside(x, y);
        g.xp[ij] = (i + 1 < N) && inside(pos(i + 1), y);
        g.xm[ij] = (i - 1 >= 0) && inside(pos(i - 1), y);
        g.yp[ij] = (j + 1 < N) && inside(x, pos(j + 1));
        g.ym[ij] = (j - 1 >= 0) && inside(x, pos(j - 1));
        if (!g.in[ij]) { g.gam[ij] = -1.0; continue; }
        double ax = af(x, y), px = ab(x, y), by = bf(x, y), qy = bb(x, y);
        g.alx[ij] = 2.0 / (ax * (ax + px));
        g.bex[ij] = 2.0 / (px * (px + ax));
        g.aly[ij] = 2.0 / (by * (by + qy));
        g.bey[ij] = 2.0 / (qy * (qy + by));
        g.gam[ij] = -2.0 * (ax * px * by * qy + ax * px + by * qy)
                    / (ax * by * px * qy);
    }
    return g;
}

static double omega_opt(int N, int Nz)
{
    double rj = (cos(PI / (N - 1)) + cos(PI / (N - 1)) + cos(PI / (Nz - 1))) / 3.0;
    return 2.0 / (1.0 + sqrt(1.0 - rj * rj));
}

// uniform cylindrical beam of radius R/4 filling the central half of the domain
static void fill_rho(std::vector<double>& rho, const Geom& g, int Nz)
{
    const int N = g.N;
    const double a = 0.25 * g.R;
    for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j) {
        double x = -g.R + i * DX, y = -g.R + j * DX;
        bool inb = (x * x + y * y) <= a * a;
        for (int k = 0; k < Nz; ++k)
            rho[((size_t)i * N + j) * Nz + k] =
                (inb && k > Nz / 4 && k < 3 * Nz / 4) ? 1.0 : 0.0;
    }
}

// ---------------------------------------------------------------------
//  CPU path
// ---------------------------------------------------------------------
static void cpu_sweep(std::vector<double>& phi, const std::vector<double>& rho,
                      const Geom& g, int Nz, double w, int color)
{
    const int N = g.N;
    const double h2 = DX * DX;
#pragma omp parallel for collapse(2) schedule(static)
    for (int i = 1; i < N - 1; ++i)
    for (int j = 1; j < N - 1; ++j) {
        size_t ij = (size_t)i * N + j;
        if (!g.in[ij]) continue;
        size_t base = ij * Nz;
        for (int k = 1; k < Nz - 1; ++k) {
            if (((i + j + k) & 1) != color) continue;
            double uA = g.xp[ij] ? phi[base + (size_t)N * Nz + k] : 0.0;
            double uP = g.xm[ij] ? phi[base - (size_t)N * Nz + k] : 0.0;
            double uB = g.yp[ij] ? phi[base + Nz + k] : 0.0;
            double uQ = g.ym[ij] ? phi[base - Nz + k] : 0.0;
            double uC = phi[base + k + 1];
            double uR = phi[base + k - 1];
            double gs = -(g.alx[ij] * uA + g.bex[ij] * uP + g.aly[ij] * uB
                          + g.bey[ij] * uQ + uC + uR - h2 * rho[base + k])
                        / g.gam[ij];
            phi[base + k] += w * (gs - phi[base + k]);
        }
    }
}

static double cpu_residual(const std::vector<double>& phi,
                           const std::vector<double>& rho,
                           const Geom& g, int Nz)
{
    const int N = g.N;
    const double h2 = DX * DX;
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
            double r = fabs(g.alx[ij] * uA + g.bex[ij] * uP + g.aly[ij] * uB
                            + g.bey[ij] * uQ + phi[base + k + 1] + phi[base + k - 1]
                            + g.gam[ij] * phi[base + k] - h2 * rho[base + k]);
            if (r > m) m = r;
        }
    }
    return m;
}

static double cpu_solve(const Geom& g, int Nz, const std::vector<double>& rho,
                        double w, double tol, int nthreads, int* sweeps)
{
    omp_set_num_threads(nthreads);
    double total = 0.0;
    int reps = 0, it = 0;
    while (total < MIN_T && reps < 200) {
        std::vector<double> phi((size_t)g.N * g.N * Nz, 0.0);
        auto t0 = std::chrono::steady_clock::now();
        for (it = 0; it < MAXIT; ++it) {
            cpu_sweep(phi, rho, g, Nz, w, 0);
            cpu_sweep(phi, rho, g, Nz, w, 1);
            if ((it % 10) == 9 && cpu_residual(phi, rho, g, Nz) < tol) { it++; break; }
        }
        auto t1 = std::chrono::steady_clock::now();
        total += std::chrono::duration<double>(t1 - t0).count();
        reps++;
    }
    *sweeps = it;
    return total / reps;
}

// ---------------------------------------------------------------------
//  GPU path -- same stencil, same colouring, same stopping test
// ---------------------------------------------------------------------
__global__ void sor_k(double* phi, const double* rho, const double* alx,
                      const double* bex, const double* aly, const double* bey,
                      const double* gam, const char* in, const char* xp,
                      const char* xm, const char* yp, const char* ym,
                      int N, int Nz, double h2, double w, int color)
{
    // thread x runs over k, the contiguous index, so a warp accesses
    // consecutive addresses (see the note in poisson.cu)
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int i = blockIdx.z * blockDim.z + threadIdx.z;
    if (i < 1 || i >= N - 1 || j < 1 || j >= N - 1 || k < 1 || k >= Nz - 1) return;
    if (((i + j + k) & 1) != color) return;
    size_t ij = (size_t)i * N + j, base = ij * Nz;
    if (!in[ij]) return;
    double uA = xp[ij] ? phi[base + (size_t)N * Nz + k] : 0.0;
    double uP = xm[ij] ? phi[base - (size_t)N * Nz + k] : 0.0;
    double uB = yp[ij] ? phi[base + Nz + k] : 0.0;
    double uQ = ym[ij] ? phi[base - Nz + k] : 0.0;
    double gs = -(alx[ij] * uA + bex[ij] * uP + aly[ij] * uB + bey[ij] * uQ
                  + phi[base + k + 1] + phi[base + k - 1] - h2 * rho[base + k])
                / gam[ij];
    phi[base + k] += w * (gs - phi[base + k]);
}

__global__ void res_k(const double* phi, const double* rho, const double* alx,
                      const double* bex, const double* aly, const double* bey,
                      const double* gam, const char* in, const char* xp,
                      const char* xm, const char* yp, const char* ym,
                      int N, int Nz, double h2, double* out)
{
    __shared__ double sd[256];
    int t = threadIdx.x;
    size_t gid = (size_t)blockIdx.x * blockDim.x + t;
    size_t tot = (size_t)N * N * Nz;
    double loc = 0.0;
    if (gid < tot) {
        int k = gid % Nz, j = (gid / Nz) % N, i = gid / ((size_t)N * Nz);
        size_t ij = (size_t)i * N + j, base = ij * Nz;
        if (i >= 1 && i < N - 1 && j >= 1 && j < N - 1 && k >= 1 && k < Nz - 1 && in[ij]) {
            double uA = xp[ij] ? phi[base + (size_t)N * Nz + k] : 0.0;
            double uP = xm[ij] ? phi[base - (size_t)N * Nz + k] : 0.0;
            double uB = yp[ij] ? phi[base + Nz + k] : 0.0;
            double uQ = ym[ij] ? phi[base - Nz + k] : 0.0;
            loc = fabs(alx[ij] * uA + bex[ij] * uP + aly[ij] * uB + bey[ij] * uQ
                       + phi[base + k + 1] + phi[base + k - 1]
                       + gam[ij] * phi[base + k] - h2 * rho[base + k]);
        }
    }
    sd[t] = loc; __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (t < s) sd[t] = fmax(sd[t], sd[t + s]);
        __syncthreads();
    }
    if (t == 0) {
        unsigned long long* p = (unsigned long long*)out;
        unsigned long long old = *p, ass;
        do { ass = old;
             old = atomicCAS(p, ass, __double_as_longlong(
                     fmax(sd[0], __longlong_as_double(ass))));
        } while (ass != old);
    }
}

template <class T> static T* dev(const std::vector<T>& v) {
    T* p; cudaMalloc(&p, v.size() * sizeof(T));
    cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}

static double gpu_solve(const Geom& g, int Nz, const std::vector<double>& rho,
                        double w, double tol, int* sweeps)
{
    const int N = g.N;
    size_t tot = (size_t)N * N * Nz;
    double *d_phi, *d_rho = dev(rho), *d_res;
    cudaMalloc(&d_phi, tot * sizeof(double)); cudaMemset(d_phi, 0, tot * sizeof(double));
    cudaMalloc(&d_res, sizeof(double));
    double *a1 = dev(g.alx), *a2 = dev(g.bex), *a3 = dev(g.aly),
           *a4 = dev(g.bey), *a5 = dev(g.gam);
    char *m1 = dev(g.in), *m2 = dev(g.xp), *m3 = dev(g.xm),
         *m4 = dev(g.yp), *m5 = dev(g.ym);

    dim3 tpb(32, 4, 2), nb((Nz + 31) / 32, (N + 3) / 4, (N + 1) / 2);
    int ft = 256, fb = (int)((tot + ft - 1) / ft);
    const double h2 = DX * DX;

    double total = 0.0;
    int reps = 0, it = 0;
  while (total < MIN_T && reps < 200) {
    cudaMemset(d_phi, 0, tot * sizeof(double));
    cudaDeviceSynchronize();
    auto t0 = std::chrono::steady_clock::now();
    for (it = 0; it < MAXIT; ++it) {
        sor_k<<<nb, tpb>>>(d_phi, d_rho, a1,a2,a3,a4,a5, m1,m2,m3,m4,m5, N, Nz, h2, w, 0);
        sor_k<<<nb, tpb>>>(d_phi, d_rho, a1,a2,a3,a4,a5, m1,m2,m3,m4,m5, N, Nz, h2, w, 1);
        if ((it % 10) == 9) {
            cudaMemset(d_res, 0, sizeof(double));
            res_k<<<fb, ft>>>(d_phi, d_rho, a1,a2,a3,a4,a5, m1,m2,m3,m4,m5, N, Nz, h2, d_res);
            double h = 0.0;
            cudaMemcpy(&h, d_res, sizeof(double), cudaMemcpyDeviceToHost);
            if (h < tol) { it++; break; }
        }
    }
    cudaDeviceSynchronize();
    auto t1 = std::chrono::steady_clock::now();
    total += std::chrono::duration<double>(t1 - t0).count();
    reps++;
  }
    *sweeps = it;

    cudaFree(d_phi); cudaFree(d_rho); cudaFree(d_res);
    cudaFree(a1); cudaFree(a2); cudaFree(a3); cudaFree(a4); cudaFree(a5);
    cudaFree(m1); cudaFree(m2); cudaFree(m3); cudaFree(m4); cudaFree(m5);
    return total / reps;
}


// ---------------------------------------------------------------------
//  Residual history: Jacobi against SOR on the same problem, so the
//  advantage of the optimal relaxation factor can be shown rather than
//  asserted. Jacobi needs a second buffer; SOR updates in place.
// ---------------------------------------------------------------------
static void cpu_jacobi_sweep(std::vector<double>& dst, const std::vector<double>& src,
                             const std::vector<double>& rho, const Geom& g, int Nz)
{
    const int N = g.N;
    const double h2 = DX * DX;
#pragma omp parallel for collapse(2) schedule(static)
    for (int i = 1; i < N - 1; ++i)
    for (int j = 1; j < N - 1; ++j) {
        size_t ij = (size_t)i * N + j;
        if (!g.in[ij]) continue;
        size_t base = ij * Nz;
        for (int k = 1; k < Nz - 1; ++k) {
            double uA = g.xp[ij] ? src[base + (size_t)N * Nz + k] : 0.0;
            double uP = g.xm[ij] ? src[base - (size_t)N * Nz + k] : 0.0;
            double uB = g.yp[ij] ? src[base + Nz + k] : 0.0;
            double uQ = g.ym[ij] ? src[base - Nz + k] : 0.0;
            dst[base + k] = -(g.alx[ij] * uA + g.bex[ij] * uP + g.aly[ij] * uB
                              + g.bey[ij] * uQ + src[base + k + 1] + src[base + k - 1]
                              - h2 * rho[base + k]) / g.gam[ij];
        }
    }
}

static void residual_history(int N, int Nz)
{
    Geom g = build_geom(N);
    std::vector<double> rho((size_t)N * N * Nz);
    fill_rho(rho, g, Nz);
    double rmax = 0.0;
    for (double v : rho) rmax = fmax(rmax, fabs(v));
    const double r0 = DX * DX * rmax;
    const double w = omega_opt(N, Nz);
    const int NSW = 4000;

    FILE* fp = fopen("residual_history.csv", "w");
    fprintf(fp, "sweep,jacobi,sor\n");

    std::vector<double> pj((size_t)N * N * Nz, 0.0), pj2 = pj, ps = pj;
    printf("residual history at %dx%dx%d, omega = %.5f, r0 = %.3e\n",
           N, N, Nz, w, r0);
    for (int s = 1; s <= NSW; ++s) {
        cpu_jacobi_sweep(pj2, pj, rho, g, Nz);
        pj.swap(pj2);
        cpu_sweep(ps, rho, g, Nz, w, 0);
        cpu_sweep(ps, rho, g, Nz, w, 1);
        if (s % 5 == 0 || s < 20) {
            double rj = cpu_residual(pj, rho, g, Nz) / r0;
            double rs = cpu_residual(ps, rho, g, Nz) / r0;
            fprintf(fp, "%d,%.6e,%.6e\n", s, rj, rs);
            if (rj < 1e-8 && rs < 1e-8) break;
        }
    }
    fclose(fp);
    printf("wrote residual_history.csv\n");
}

int main(int argc, char** argv)
{
    if (argc > 1 && std::string(argv[1]) == "history") {
        residual_history(argc > 2 ? atoi(argv[2]) : 61,
                         argc > 3 ? atoi(argv[3]) : 403);
        return 0;
    }
    std::vector<int> sizes;
    for (int i = 1; i < argc; ++i) sizes.push_back(atoi(argv[i]));
    if (sizes.empty()) sizes = {32, 64, 96, 128, 160, 192, 224, 256};

    int maxthreads = omp_get_max_threads();
    printf("CPU/GPU scaling study of the field solver\n");
    printf("identical algorithm on both: red-black SOR, Shortley-Weller stencil,\n");
    printf("precomputed transverse geometry, true-residual stopping test\n");
    printf("cell size %.1f mm, relative tolerance %.0e, OpenMP threads available: %d\n\n",
           DX * 1e3, TOL_R, maxthreads);

    printf("%6s %12s %8s %10s %12s %12s %10s %10s %10s\n",
           "N", "points", "omega", "sweeps", "CPU 1thr[s]",
           "CPU max[s]", "GPU[s]", "vs 1thr", "vs max");
    // one untimed warm-up so the first row is not penalised by GPU clock ramp
    { Geom w0 = build_geom(64); std::vector<double> r0((size_t)64*64*64);
      fill_rho(r0, w0, 64); int s0;
      gpu_solve(w0, 64, r0, omega_opt(64,64), 1e-6*DX*DX, &s0); }
    for (int N : sizes) {
        int Nz = N;
        Geom g = build_geom(N);
        std::vector<double> rho((size_t)N * N * Nz);
        fill_rho(rho, g, Nz);
        double w = omega_opt(N, Nz);
        // residual of the zero initial guess, which sets the scale
        double rmax = 0.0;
        for (double v : rho) rmax = fmax(rmax, fabs(v));
        double r0 = DX * DX * rmax;
        double tol = TOL_R * r0;

        int s1 = 0, sM = 0, sg = 0;
        double t1 = cpu_solve(g, Nz, rho, w, tol, 1, &s1);
        double tM = (maxthreads > 1) ? cpu_solve(g, Nz, rho, w, tol, maxthreads, &sM)
                                     : t1;
        double tg = gpu_solve(g, Nz, rho, w, tol, &sg);

        printf("%6d %12zu %8.5f %10d %12.4f %12.4f %10.4f %10.1f %10.1f\n",
               N, (size_t)N * N * Nz, w, sg, t1, tM, tg, t1 / tg, tM / tg);
        if (sg >= MAXIT)
            printf("       WARNING: hit MAXIT without converging\n");
        fflush(stdout);
        if (s1 != sg)
            printf("       note: CPU took %d sweeps, GPU %d -- expected to match\n", s1, sg);
    }
    printf("\nCPU sweeps and GPU sweeps should agree exactly: the two paths run\n");
    printf("the same iteration, so any difference indicates an implementation bug.\n");
    return 0;
}
