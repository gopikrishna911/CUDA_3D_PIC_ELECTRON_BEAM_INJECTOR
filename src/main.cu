#include "simulation.cuh"
#include <random>
#include <vector>
#include <chrono>
#include <cstring>
#include "solenoid_table.h"

// ---- per-stage wall-clock accounting for the runtime breakdown (Table 3) ----
static double t_inject = 0, t_deposit = 0, t_poisson = 0, t_efield = 0,
              t_push = 0, t_compact = 0, t_diag = 0;
static inline double now_s() {
    cudaDeviceSynchronize();
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
#define STAGE(acc, ...) do { double _t0 = now_s(); __VA_ARGS__; acc += now_s() - _t0; } while (0)

// Host-side seed generator
std::random_device rd;
std::mt19937_64 rng(FIXED_SEED ? (unsigned long long)FIXED_SEED : rd()); // host-side seed generation
unsigned long long generate_seed(int step) {
    return rng() + step;
}

// Device pointers
Particle* d_particles;
Particle* h_particles = nullptr;
Particle* d_exit_screen;
Particle* h_exit_screen = nullptr;
int* d_n_exit;
double *d_rho, *d_phi, *d_phi_half;
double *d_Ex, *d_Ey, *d_Ez;
double *d_Bx, *d_By, *d_Bz;
int* d_num_particles;
static int MAX_PARTICLES = 0;
// curandState* d_rng_states;

static void fetch_field_table_to_host();   // defined below, used by init_cuda

// Allocate flattened 3D array on GPU
static double* gpu_alloc_3d() {
    double* arr;
    cudaMalloc(&arr, N_x * N_y * N_z * sizeof(double));
    cudaMemset(arr, 0, N_x * N_y * N_z * sizeof(double));
    return arr;
}

// Initialize CUDA
static void init_cuda() {
    // The bunch is only injected for inject_steps, so the number of particles
    // simultaneously in the domain never exceeds N * inject_steps.
#if BENCHMARK_MODE
    MAX_PARTICLES = 300000;          // enough for the benchmark distribution
#else
    MAX_PARTICLES = N * inject_steps + N;
#endif
    init_stencil_geometry();
    fetch_field_table_to_host();

    // Allocate grid arrays
    d_rho = gpu_alloc_3d();
    d_phi = gpu_alloc_3d();
    d_phi_half = gpu_alloc_3d();
    d_Ex = gpu_alloc_3d();
    d_Ey = gpu_alloc_3d();
    d_Ez = gpu_alloc_3d();
    d_Bx = gpu_alloc_3d();
    d_By = gpu_alloc_3d();
    d_Bz = gpu_alloc_3d();

    printf("Bunch: %d macroparticles/slice x %d slices = %d total (weight %.0e e-/macro)\n",
           N, inject_steps, N * inject_steps, macro_fac);
    printf("Run length: %u steps (%.3f ns).  Buffer: %d particles, %.2f GB device.\n",
           timesteps, timesteps * dt * 1e9, MAX_PARTICLES,
           2.0 * MAX_PARTICLES * sizeof(Particle) / 1.073741824e9);

    // Allocate particles
    cudaMalloc(&d_particles, MAX_PARTICLES * sizeof(Particle));
    h_particles = (Particle*)malloc(MAX_PARTICLES * sizeof(Particle));

    // Exit screen at z = +H/2
    cudaMalloc(&d_exit_screen, MAX_PARTICLES * sizeof(Particle));
    h_exit_screen = (Particle*)malloc(MAX_PARTICLES * sizeof(Particle));
    cudaMalloc(&d_n_exit, sizeof(int));
    cudaMemset(d_n_exit, 0, sizeof(int));

    // Particle counter
    cudaMalloc(&d_num_particles, sizeof(int));
    cudaMemset(d_num_particles, 0, sizeof(int));

    // RNG states
    // cudaMalloc(&d_rng_states, N * sizeof(curandState));
    // setup_rng_kernel<<<(N+255)/256, 256>>>(d_rng_states, time(NULL));
}

// Cleanup CUDA
static void cleanup_cuda() {
    cudaFree(d_particles);
    cudaFree(d_exit_screen);
    cudaFree(d_n_exit);
    free(h_particles);
    free(h_exit_screen);
    cudaFree(d_rho); cudaFree(d_phi); cudaFree(d_phi_half);
    cudaFree(d_Ex); cudaFree(d_Ey); cudaFree(d_Ez);
    cudaFree(d_Bx); cudaFree(d_By); cudaFree(d_Bz);
    cudaFree(d_num_particles);
    // cudaFree(d_rng_states);
}

// Print E_r along +x at (y=0, mid-z). For a long uniform beam of radius a
// carrying current I at velocity beta*c, E_r(a) = I/(2 pi eps0 a beta c).
// At I = 1 A, a = 4 mm, beta = 0.413 this is ~36 kV/m -- use it to confirm the
// charge deposition is seeing every particle.
static void print_field_diagnostic(unsigned int t) {
    static std::vector<double> hEx, hRho;
    size_t ng = (size_t)N_x * N_y * N_z;
    hEx.resize(ng); hRho.resize(ng);
    cudaMemcpy(hEx.data(),  d_Ex,  ng * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(hRho.data(), d_rho, ng * sizeof(double), cudaMemcpyDeviceToHost);

    // Sample where the charge actually is. A fixed plane at z=0 reads almost
    // nothing until the bunch arrives: a grounded pipe screens the field as
    // exp(-2.405*dz/R), i.e. ~1e-5 over 139 mm.
    int j = (N_y - 1) / 2, k = (N_z - 1) / 2;
    double best = -1.0;
    for (int kk = 0; kk < N_z; ++kk) {
        double s = 0.0;
        for (int ii = 0; ii < N_x; ++ii) s += fabs(hRho[IDX(ii, j, kk)]);
        if (s > best) { best = s; k = kk; }
    }
    // Charge audit: sum(rho)*eps0*dV must equal the charge actually in the domain.
    // A mismatch means the grid was not cleared or deposition is dropping charge.
    double q_grid = 0.0;
    for (size_t n = 0; n < ng; ++n) q_grid += hRho[n];
    q_grid *= permt * dx * dy * dz;
    int n_dom = 0;
    cudaMemcpy(&n_dom, d_num_particles, sizeof(int), cudaMemcpyDeviceToHost);
    double q_part = (double)n_dom * macro_chg;
    printf("  [t=%u] charge on grid = %.4e C, in particles = %.4e C, ratio = %.4f\n",
           t, q_grid, q_part, (q_part > 0.0) ? q_grid / q_part : 0.0);
    printf("  [t=%u] peak-charge plane at z = %+.1f mm; E_x along +x at y=0:\n",
           t, (-0.5 * H + k * dz) * 1e3);
    for (double r_mm = 1.0; r_mm <= 12.0; r_mm += 1.0) {
        int i = (int)lround((r_mm * 1e-3 + R) / dx);
        if (i < 0 || i >= N_x) continue;
        printf("      r = %5.1f mm   E_x = %12.4e V/m\n", r_mm, hEx[IDX(i, j, k)]);
    }
    double lambda = I_peak / (rel_beta0 * vel_c);
    printf("      analytic E_r at r=4mm for a filled pipe: %.4e V/m\n",
           lambda / (2.0 * PI * permt * 4.0e-3));
}


// ---------------------------------------------------------------------------
// ASTRA particle-file I/O for the benchmark.
// Format (Astra manual Table 1), 10 columns:
//   x[m] y[m] z[m] px[eV/c] py[eV/c] pz[eV/c] clock[ns] q[nC] index status
// Line 1 is the reference particle in absolute coordinates; for every other
// line z, pz and clock are relative to it.
// ---------------------------------------------------------------------------
static double g_bench_qmacro = 0.0;   // C per macroparticle, taken from the file

// tbl_B0 lives in __device__ memory, so host code cannot read it directly.
// Pull a copy across once at start-up for use in the host-side diagnostics.
static std::vector<double> h_tbl_B0;
static void fetch_field_table_to_host()
{
    h_tbl_B0.resize(TBL_N);
    cudaMemcpyFromSymbol(h_tbl_B0.data(), tbl_B0, TBL_N * sizeof(double));
}

static int read_astra_distribution(const char* path, Particle* host, int max_n)
{
    FILE* fp = fopen(path, "r");
    if (!fp) { printf("ERROR: cannot open %s\n", path); return -1; }

    const double eVc_to_SI = e_chg / vel_c;
    char line[512];
    double xr, yr, zr, pxr, pyr, pzr, tr, qr;
    int idx, st, n = 0;
    double z_ref = 0.0, pz_ref = 0.0;
    bool first = true;

    while (fgets(line, sizeof(line), fp)) {
        if (sscanf(line, "%lf %lf %lf %lf %lf %lf %lf %lf %d %d",
                   &xr, &yr, &zr, &pxr, &pyr, &pzr, &tr, &qr, &idx, &st) != 10)
            continue;
        if (first) { z_ref = zr; pz_ref = pzr; g_bench_qmacro = fabs(qr) * 1e-9;
                     first = false; continue; }
        if (n >= max_n) break;

        double z  = z_ref  + zr;
        double px = pxr * eVc_to_SI;
        double py = pyr * eVc_to_SI;
        double pz = (pz_ref + pzr) * eVc_to_SI;

        double p2  = px * px + py * py + pz * pz;
        double mc  = m_e * vel_c;
        double gam = sqrt(1.0 + p2 / (mc * mc));

        host[n].x = xr;  host[n].y = yr;  host[n].z = z;
        host[n].vx = px / (gam * m_e);
        host[n].vy = py / (gam * m_e);
        host[n].vz = pz / (gam * m_e);
        host[n].alive = 1;
        host[n].slice_index = n;
        n++;
    }
    fclose(fp);
    printf("read %d particles from %s (macro charge %.4e C, total %.4f nC)\n",
           n, path, g_bench_qmacro, n * g_bench_qmacro * 1e9);
    double rel = fabs(g_bench_qmacro - macro_chg) / g_bench_qmacro;
    if (rel > 1e-3) {
        printf("WARNING: macro_chg in constants.h is %.4e C but the file says %.4e C\n",
               macro_chg, g_bench_qmacro);
        printf("         set  macro_fac = %.6e  and rebuild, or the deposited\n",
               g_bench_qmacro / e_chg);
        printf("         charge (and hence the space-charge field) will be wrong.\n");
    }
    return n;
}

// Statistics in ASTRA's Xemit/Yemit column order:
//   z[m]  t[ns]  x_avg[mm]  x_rms[mm]  xp_rms[mrad]  eps_n[mm.mrad]  <x*xp>[mrad]
// eps_n uses CANONICAL momenta (Astra's default): px~ = px + e*Bz*y/2, which
// removes the angular-momentum term the solenoid would otherwise add.
static void write_emit_record(FILE* fx, FILE* fy, unsigned int t, int n)
{
    if (n < 10) return;
    static std::vector<Particle> hall;
    hall.resize(n);
    cudaMemcpy(hall.data(), d_particles, (size_t)n * sizeof(Particle),
               cudaMemcpyDeviceToHost);

#if BENCHMARK_MODE
    std::vector<Particle>& h = hall;
#else
    // In production the bunch is 192 mm long, so statistics over all particles
    // give the PROJECTED emittance, which folds in the head-tail energy chirp
    // and the spread of envelope phase along the bunch. For an envelope we
    // follow the central tenth of the bunch, whose z extent is ~19 mm and whose
    // statistics are directly comparable with the exit-screen values.
    static std::vector<Particle> h;
    h.clear();
    const int s_mid = inject_steps / 2, s_win = inject_steps / 20;
    for (int i = 0; i < n; ++i)
        if (abs(hall[i].slice_index - s_mid) <= s_win) h.push_back(hall[i]);
    if (h.size() < 50) return;
    n = (int)h.size();
#endif

    double zsum = 0.0;
    for (int i = 0; i < n; ++i) zsum += h[i].z;
    double zavg = zsum / n;

    // on-axis Bz at the bunch centre, from the same table the kernel uses
    double zi = (zavg - TBL_Z0) / TBL_DZ;
    int    ib = (int)floor(zi);
    if (ib < 0) ib = 0;
    if (ib > TBL_N - 2) ib = TBL_N - 2;
    double wb = zi - (double)ib;
    double Bz = NI * (h_tbl_B0[ib] * (1.0 - wb) + h_tbl_B0[ib + 1] * wb);
    double kcan = e_chg * Bz / (2.0 * m_e * vel_c);   // 1/m

    double sx = 0, sxx = 0, su = 0, suu = 0, sxu = 0, sxp = 0, sxxp = 0, spp = 0;
    double sy = 0, syy = 0, sv = 0, svv = 0, syv = 0, syp = 0, syyp = 0, sqq = 0;
    for (int i = 0; i < n; ++i) {
        double v2 = h[i].vx * h[i].vx + h[i].vy * h[i].vy + h[i].vz * h[i].vz;
        double g  = 1.0 / sqrt(1.0 - v2 / (vel_c * vel_c));
        double ux = g * h[i].vx / vel_c + kcan * h[i].y;   // canonical, /mc
        double uy = g * h[i].vy / vel_c - kcan * h[i].x;
        // x' from CANONICAL momenta, as Astra does, so column 5 and column 7
        // use the same convention as the emittance in column 6.
        double uz = g * h[i].vz / vel_c;
        double xp = ux / uz, yp = uy / uz;
        sx += h[i].x; sxx += h[i].x * h[i].x; su += ux; suu += ux * ux;
        sxu += h[i].x * ux; sxp += xp; sxxp += h[i].x * xp; spp += xp * xp;
        sy += h[i].y; syy += h[i].y * h[i].y; sv += uy; svv += uy * uy;
        syv += h[i].y * uy; syp += yp; syyp += h[i].y * yp; sqq += yp * yp;
    }
    double N = n;
    auto emit = [&](double s1, double s11, double su_, double suu_, double s1u) {
        double m1 = s1 / N, mu = su_ / N;
        double c11 = s11 / N - m1 * m1, cuu = suu_ / N - mu * mu;
        double c1u = s1u / N - m1 * mu;
        return sqrt(fmax(c11 * cuu - c1u * c1u, 0.0));
    };
    double ex = emit(sx, sxx, su, suu, sxu);
    double ey = emit(sy, syy, sv, svv, syv);
    double xrms = sqrt(fmax(sxx / N - (sx / N) * (sx / N), 0.0));
    double yrms = sqrt(fmax(syy / N - (sy / N) * (sy / N), 0.0));
    double xprms = sqrt(fmax(spp / N - (sxp / N) * (sxp / N), 0.0));
    double yprms = sqrt(fmax(sqq / N - (syp / N) * (syp / N), 0.0));
    double tns = t * dt * 1e9;

    fprintf(fx, "%13.5E%13.5E%13.5E%13.5E%13.5E%13.5E%13.5E\n", zavg, tns,
            sx / N * 1e3, xrms * 1e3, xprms * 1e3, ex * 1e6,
            (sxxp / N - (sx / N) * (sxp / N)) * 1e3);
    fprintf(fy, "%13.5E%13.5E%13.5E%13.5E%13.5E%13.5E%13.5E\n", zavg, tns,
            sy / N * 1e3, yrms * 1e3, yprms * 1e3, ey * 1e6,
            (syyp / N - (sy / N) * (syp / N)) * 1e3);
    fflush(fx); fflush(fy);

    // ---- longitudinal record, ASTRA Zemit column order:
    //   z[m] t[ns] E_kin[MeV] z_rms[mm] dE_rms[keV] eps_z[keV.mm] <dz dE>/z_rms[keV]
    static FILE* fzm = fopen(BENCHMARK_MODE ? "cuda.Zemit.001" : "prod.Zemit.001", "w");
    if (fzm) {
        double se = 0, see = 0, szz = 0, sze = 0;
        for (int i = 0; i < n; ++i) {
            double v2 = h[i].vx * h[i].vx + h[i].vy * h[i].vy + h[i].vz * h[i].vz;
            double g  = 1.0 / sqrt(1.0 - v2 / (vel_c * vel_c));
            double ek = (g - 1.0) * rest_mE;          // eV
            double dz = h[i].z - zavg;
            se += ek; see += ek * ek; szz += dz * dz; sze += dz * ek;
        }
        double me = se / N, ve = fmax(see / N - me * me, 0.0);
        double vz = szz / N, cze = sze / N;           // <dz> = 0 by construction
        double zr = sqrt(vz), er = sqrt(ve);
        double ezl = sqrt(fmax(vz * ve - cze * cze, 0.0));
        fprintf(fzm, "%13.5E%13.5E%13.5E%13.5E%13.5E%13.5E%13.5E\n", zavg, tns,
                me * 1e-6, zr * 1e3, er * 1e-3, ezl * 1e3 * 1e-3,
                zr > 0.0 ? cze / zr * 1e-3 : 0.0);
        fflush(fzm);
    }
}

// Main simulation loop (GPU version)
static void run_simulation() {
    // Envelope diagnostic in both modes. In production the bunch is injected
    // slice by slice, so before t = inject_steps the statistics are taken over
    // an incomplete bunch; the analysis discards that part.
#if BENCHMARK_MODE
    FILE* f_xe = fopen("cuda.Xemit.001", "w");
    FILE* f_ye = fopen("cuda.Yemit.001", "w");
#else
    FILE* f_xe = fopen("prod.Xemit.001", "w");
    FILE* f_ye = fopen("prod.Yemit.001", "w");
#endif
#if BENCHMARK_MODE
    long n0 = read_astra_distribution(BENCH_FILE, h_particles, MAX_PARTICLES);
    if (n0 <= 0) { printf("benchmark: no particles, aborting\n"); return; }
    int n0_i = (int)n0;
    cudaMemcpy(d_particles, h_particles, (size_t)n0 * sizeof(Particle),
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_num_particles, &n0_i, sizeof(int), cudaMemcpyHostToDevice);
    printf("benchmark mode: injection disabled, tracking %ld particles from file\n", n0);
#if SPACE_CHARGE
    printf("space charge: ON\n");
#else
    printf("space charge: OFF -- external solenoid field only\n");
#endif
#endif

    for (unsigned int t = 0; t <= timesteps; t++) {
#if !BENCHMARK_MODE
        // 1. Inject particles on GPU -- only while the bunch is being emitted
        if (t < (unsigned int)inject_steps) {
            STAGE(t_inject,
                inject_particles_kernel<<<(N+255)/256, 256>>>(d_particles, d_num_particles, N, (int)t,
                    (unsigned long long)(1234ULL + 10000 * (FIXED_SEED ? 1ULL : (unsigned long long)time(NULL)) * generate_seed((int)t))));
        }
#endif

        int num_particles;
        cudaMemcpy(&num_particles, d_num_particles, sizeof(int), cudaMemcpyDeviceToHost);
        if (num_particles <= 0) {
            printf("[Timestep %u] no particles left in domain, stopping.\n", t);
            break;
        }
        int pblocks = (num_particles + 255) / 256;

        // 2. Reset charge density
#if SPACE_CHARGE
        STAGE(t_deposit, {
            reset_rho_kernel<<<(N_x*N_y*N_z+255)/256, 256>>>(d_rho);
            distribute_charge_kernel<<<pblocks, 256>>>(d_particles, num_particles, d_rho);
        });

        // 4. Field solve (JACOBI)
        STAGE(t_poisson, cuda_poisson_solver(d_rho, d_phi, num_particles));

#if SOR_SCAN
        if (t == SOR_SCAN_STEP) sor_omega_scan(d_rho, d_phi, num_particles);
#endif

        // 5. Electric field calculation
        STAGE(t_efield,
            electric_field_kernel<<<(N_x*N_y*N_z+255)/256, 256>>>(d_phi, d_Ex, d_Ey, d_Ez));
#endif   // SPACE_CHARGE -- with it off, d_Ex/y/z stay zero from allocation

        // 6. Particle push (Boris)
        STAGE(t_push,
            boris_push_kernel<<<pblocks, 256>>>(d_particles, num_particles, d_Ex, d_Ey, d_Ez, dt));

        // 7. Record particles crossing the exit plane, mark the rest
        STAGE(t_compact, {
            remove_escaped_particles_kernel<<<pblocks, 256>>>(d_particles, d_num_particles,
                                                              d_exit_screen, d_n_exit, MAX_PARTICLES);
            num_particles = compact_particles(d_particles, num_particles);
            cudaMemcpy(d_num_particles, &num_particles, sizeof(int), cudaMemcpyHostToDevice);
        });

#if BENCHMARK_MODE
        if (t % BENCH_EMIT_EVERY == 0) write_emit_record(f_xe, f_ye, t, num_particles);
        if (t % 500 == 0)
            printf("[Timestep %u] in domain = %d, solver %d sweeps\n",
                   t, num_particles, g_last_iters);
#else
        if (t % BENCH_EMIT_EVERY == 0) write_emit_record(f_xe, f_ye, t, num_particles);

        // One real-space snapshot of the whole bunch, taken when its head first
        // reaches the exit plane. At that instant the bunch occupies the
        // downstream half of the domain and every slice is visible at once,
        // which is what the single-slice envelope diagnostic cannot show.
        {
            static bool dumped = false;
            int ne = 0;
            cudaMemcpy(&ne, d_n_exit, sizeof(int), cudaMemcpyDeviceToHost);
            if (!dumped && ne > 0 && num_particles > 1000) {
                dumped = true;
                std::vector<Particle> hs(num_particles);
                cudaMemcpy(hs.data(), d_particles,
                           (size_t)num_particles * sizeof(Particle),
                           cudaMemcpyDeviceToHost);
                FILE* fs = fopen("bunch_snapshot.csv", "w");
                fprintf(fs, "x_mm,y_mm,z_mm,KE_keV,slice\n");
                for (int i = 0; i < num_particles; ++i) {
                    const Particle& p = hs[i];
                    double u2 = p.vx*p.vx + p.vy*p.vy + p.vz*p.vz;
                    double g  = 1.0 / sqrt(1.0 - u2 / (vel_c*vel_c));
                    fprintf(fs, "%.4f,%.4f,%.4f,%.5f,%d\n",
                            p.x*1e3, p.y*1e3, p.z*1e3,
                            (g - 1.0) * rest_mE * 1e-3, p.slice_index);
                }
                fclose(fs);
                printf("wrote bunch_snapshot.csv at timestep %u (%d particles)\n",
                       t, num_particles);
            }
        }

        if (t % 100 == 0 || t == timesteps) {
            int n_exit = 0;
            cudaMemcpy(&n_exit, d_n_exit, sizeof(int), cudaMemcpyDeviceToHost);
            printf("[Timestep %u] in domain = %d, exited = %d, solver %d sweeps (res %.3e)\n",
                   t, num_particles, n_exit, g_last_iters, g_last_residual);
            STAGE(t_diag, print_field_diagnostic(t));
        }
#endif
    }

    if (f_xe) fclose(f_xe);
    if (f_ye) fclose(f_ye);
#if BENCHMARK_MODE
    printf("wrote cuda.Xemit.001 and cuda.Yemit.001\n");
#else
    printf("wrote prod.Xemit.001 and prod.Yemit.001\n");
#endif

    // Dump the exit screen
    int n_exit = 0;
    cudaMemcpy(&n_exit, d_n_exit, sizeof(int), cudaMemcpyDeviceToHost);
    if (n_exit > MAX_PARTICLES) {
        printf("WARNING: exit screen overflowed (%d > %d), truncating.\n", n_exit, MAX_PARTICLES);
        n_exit = MAX_PARTICLES;
    }
    cudaMemcpy(h_exit_screen, d_exit_screen, (size_t)n_exit * sizeof(Particle),
               cudaMemcpyDeviceToHost);
    long n_launched = (long)N * (long)inject_steps;
#if BENCHMARK_MODE
    n_launched = n0;
#endif
    if (n_launched > 0)
        printf("Exit screen: %d of %ld macroparticles reached z = +H/2 (%.2f%% transmission)\n",
               n_exit, n_launched, 100.0 * n_exit / (double)n_launched);
    else
        printf("Exit screen: %d macroparticles reached z = +H/2\n", n_exit);
    save_particle_snapshot(h_exit_screen, n_exit, 9999);

    double tot = t_inject + t_deposit + t_poisson + t_efield + t_push + t_compact + t_diag;
    printf("\n--- runtime breakdown (macroparticle weight %.0e) ---\n", macro_fac);
    printf("  %-22s %10.2f s  %6.2f%%\n", "Poisson solver",   t_poisson, 100*t_poisson/tot);
    printf("  %-22s %10.2f s  %6.2f%%\n", "Lorentz solver",   t_push,    100*t_push/tot);
    printf("  %-22s %10.2f s  %6.2f%%\n", "Charge deposition",t_deposit, 100*t_deposit/tot);
    printf("  %-22s %10.2f s  %6.2f%%\n", "Electric field",   t_efield,  100*t_efield/tot);
    printf("  %-22s %10.2f s  %6.2f%%\n", "Injection",        t_inject,  100*t_inject/tot);
    printf("  %-22s %10.2f s  %6.2f%%\n", "Sort / compaction",t_compact, 100*t_compact/tot);
    printf("  %-22s %10.2f s  %6.2f%%\n", "Diagnostics",      t_diag,    100*t_diag/tot);
    printf("  %-22s %10.2f s\n", "TOTAL (stages)", tot);
    printf("  note: diagnostics are instrumentation only, exclude from the paper table\n");
}

int main() {
    clock_t start = 0.0, end = 0.0;
    start = clock();
    init_cuda();

    printf("Hey, it's the beginning: %d\n", timesteps);

    run_simulation();
    cleanup_cuda();
    end = clock();
    printf("Total time = %f seconds\n", (double)(end - start) / CLOCKS_PER_SEC);
    return 0;
}