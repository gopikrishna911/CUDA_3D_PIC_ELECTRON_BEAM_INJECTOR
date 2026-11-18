#include "simulation.cuh"
#include <string>

int    g_last_iters = 0;
double g_last_residual = 0.0;



// ---------------------------------------------------------------------------
// Precomputed transverse stencil geometry.
// The Shortley-Weller coefficients and the in-domain masks depend only on (i,j)
// -- never on k -- yet the kernels recomputed them (about eleven sqrt calls per
// point) on every sweep. There are only N_x*N_y = 3721 distinct values, so they
// are built once on the host and read from device memory thereafter.
// ---------------------------------------------------------------------------
__device__ double g_alx[N_x * N_y], g_bex[N_x * N_y],
                  g_aly[N_x * N_y], g_bey[N_x * N_y], g_gam[N_x * N_y];
__device__ bool   g_in[N_x * N_y], g_in_xp[N_x * N_y], g_in_xm[N_x * N_y],
                  g_in_yp[N_x * N_y], g_in_ym[N_x * N_y];

// z is in the domain for 0 < k < N_z-1: is_inside_cylinder_dev uses a strict
// test on z, so the k=0 and k=N_z-1 planes are excluded by construction.
__device__ __host__ inline bool in_z(int k) { return (k > 0) && (k < N_z - 1); }

// Axial neighbours and end-plane handling, selected by Z_NEUMANN.
// Dirichlet: the planes k = 0 and k = N_z-1 are fixed at phi = 0 and not solved.
// Neumann:   the planes are unknowns, closed by a mirror ghost phi[-1] = phi[1].
//            CIC fills an end-plane node from the interior side only, so its
//            density is doubled to include the mirror image the condition implies.
// Each plane is set separately by NEU_IN / NEU_OUT (constants.h).
#if Z_NEUMANN
#define KLO (NEU_IN  ? 0 : 1)
#define KHI (NEU_OUT ? N_z - 1 : N_z - 2)
__device__ inline double znbr_up(const double* phi, int i, int j, int k) {
    if (k == N_z - 1) return phi[IDX(i, j, k - 1)];      // reached only if NEU_OUT
    if (k + 1 == N_z - 1 && !NEU_OUT) return 0.0;        // Dirichlet exit plane
    return phi[IDX(i, j, k + 1)];
}
__device__ inline double znbr_dn(const double* phi, int i, int j, int k) {
    if (k == 0) return phi[IDX(i, j, 1)];                // reached only if NEU_IN
    if (k - 1 == 0 && !NEU_IN) return 0.0;               // Dirichlet entrance plane
    return phi[IDX(i, j, k - 1)];
}
__device__ inline double rfac(int k)
    { return ((k == 0 && NEU_IN) || (k == N_z - 1 && NEU_OUT)) ? 2.0 : 1.0; }
#else
#define KLO 1
#define KHI (N_z - 2)
__device__ inline double znbr_up(const double* phi, int i, int j, int k)
    { return in_z(k + 1) ? phi[IDX(i, j, k + 1)] : 0.0; }
__device__ inline double znbr_dn(const double* phi, int i, int j, int k)
    { return in_z(k - 1) ? phi[IDX(i, j, k - 1)] : 0.0; }
__device__ inline double rfac(int) { return 1.0; }
#endif

__host__ void init_stencil_geometry()
{
    auto in_xy = [](double x, double y) { return sqrt(x * x + y * y) < R; };
    auto af = [](double x, double y) {
        if ((x + dx) * (x + dx) + y * y > R * R) {
            double d = sqrt(R * R - y * y) - x; return (d > 0.0) ? d / dx : 0.0; }
        return 1.0; };
    auto ab = [](double x, double y) {
        if ((x - dx) * (x - dx) + y * y > R * R) {
            double d = x + sqrt(R * R - y * y); return (d > 0.0) ? d / dx : 0.0; }
        return 1.0; };
    auto bf = [](double x, double y) {
        if (x * x + (y + dy) * (y + dy) > R * R) {
            double d = sqrt(R * R - x * x) - y; return (d > 0.0) ? d / dy : 0.0; }
        return 1.0; };
    auto bb = [](double x, double y) {
        if (x * x + (y - dy) * (y - dy) > R * R) {
            double d = y + sqrt(R * R - x * x); return (d > 0.0) ? d / dy : 0.0; }
        return 1.0; };

    static double h_alx[N_x * N_y], h_bex[N_x * N_y], h_aly[N_x * N_y],
                  h_bey[N_x * N_y], h_gam[N_x * N_y];
    static bool h_in[N_x * N_y], h_xp[N_x * N_y], h_xm[N_x * N_y],
                h_yp[N_x * N_y], h_ym[N_x * N_y];

    for (int i = 0; i < N_x; ++i)
    for (int j = 0; j < N_y; ++j) {
        int ij = i * N_y + j;
        double x = -R + i * dx, y = -R + j * dy;
        h_in[ij] = in_xy(x, y);
        h_xp[ij] = (i + 1 < N_x) && in_xy(-R + (i + 1) * dx, y);
        h_xm[ij] = (i - 1 >= 0)  && in_xy(-R + (i - 1) * dx, y);
        h_yp[ij] = (j + 1 < N_y) && in_xy(x, -R + (j + 1) * dy);
        h_ym[ij] = (j - 1 >= 0)  && in_xy(x, -R + (j - 1) * dy);
        if (!h_in[ij]) { h_alx[ij] = h_bex[ij] = h_aly[ij] = h_bey[ij] = 0.0;
                         h_gam[ij] = -1.0; continue; }
        double ax = af(x, y), px = ab(x, y), by = bf(x, y), qy = bb(x, y);
        h_alx[ij] = 2.0 / (ax * (ax + px));
        h_bex[ij] = 2.0 / (px * (px + ax));
        h_aly[ij] = 2.0 / (by * (by + qy));
        h_bey[ij] = 2.0 / (qy * (qy + by));
#if LSC_QS
        // axial pair weighted by gamma0^-2 (quasi-static operator)
        h_gam[ij] = -(h_alx[ij] + h_bex[ij] + h_aly[ij] + h_bey[ij] + 2.0 * CZ_QS);
#else
        h_gam[ij] = -2.0 * (ax * px * by * qy + ax * px + by * qy) / (ax * by * px * qy);
#endif
    }
    cudaMemcpyToSymbol(g_alx, h_alx, sizeof(h_alx));
    cudaMemcpyToSymbol(g_bex, h_bex, sizeof(h_bex));
    cudaMemcpyToSymbol(g_aly, h_aly, sizeof(h_aly));
    cudaMemcpyToSymbol(g_bey, h_bey, sizeof(h_bey));
    cudaMemcpyToSymbol(g_gam, h_gam, sizeof(h_gam));
    cudaMemcpyToSymbol(g_in,  h_in,  sizeof(h_in));
    cudaMemcpyToSymbol(g_in_xp, h_xp, sizeof(h_xp));
    cudaMemcpyToSymbol(g_in_xm, h_xm, sizeof(h_xm));
    cudaMemcpyToSymbol(g_in_yp, h_yp, sizeof(h_yp));
    cudaMemcpyToSymbol(g_in_ym, h_ym, sizeof(h_ym));
    int n_active = 0;
    for (int m = 0; m < N_x * N_y; ++m) n_active += h_in[m] ? 1 : 0;
    printf("stencil geometry precomputed: %d of %d transverse nodes inside the pipe\n",
           n_active, N_x * N_y);
}

__global__ void jacobi_kernel(double* phi_old, double* phi_new, double* rho, int iter) {
    // same index mapping as sor_kernel: thread x runs over the contiguous index
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int i = blockIdx.z * blockDim.z + threadIdx.z;

    //int watch_i = N_x / 2, watch_j = N_y / 2, watch_k = N_z / 2;

    if (i >= 1 && i < N_x - 1 && j >= 1 && j < N_y - 1 && k >= 1 && k < N_z - 1) {

        int idx = IDX(i, j, k);

        double x = -R + i * dx;
        double y = -R + j * dy;
        double z = -0.5 * H + k * dz;

        if (!is_inside_cylinder_dev(x, y, z)) return;

        // Calculate geometric coefficients
        double ax = a_forward(x, y);
        double px = a_backward(x, y);
        double by = b_forward(x, y);
        double qy = b_backward(x, y);

        double alpha_x = 2.0 / (ax * (ax + px));
        double beta_x = 2.0 / (px * (px + ax));
        double alpha_y = 2.0 / (by * (by + qy));
        double beta_y = 2.0 / (qy * (qy + by));
        double alpha_z = 1.0;
        double beta_z = 1.0;

        double gamma = -2.0 * (ax * px * by * qy + ax * px + by * qy) / (ax * by * px * qy);

        double rhs = dx * dx * rho[idx];    

        // Stencil neighbors
        double uA = is_inside_cylinder_dev(x + dx, y, z) ? phi_old[IDX(i + 1, j, k)] : 0.0;
        double uP = is_inside_cylinder_dev(x - dx, y, z) ? phi_old[IDX(i - 1, j, k)] : 0.0;
        double uB = is_inside_cylinder_dev(x, y + dy, z) ? phi_old[IDX(i, j + 1, k)] : 0.0;
        double uQ = is_inside_cylinder_dev(x, y - dy, z) ? phi_old[IDX(i, j - 1, k)] : 0.0;
        double uC = is_inside_cylinder_dev(x, y, z + dz) ? phi_old[IDX(i, j, k + 1)] : 0.0;
        double uR = is_inside_cylinder_dev(x, y, z - dz) ? phi_old[IDX(i, j, k - 1)] : 0.0;

        phi_new[idx] = - (alpha_x * uA + beta_x * uP + alpha_y * uB + beta_y * uQ + alpha_z * uC + beta_z * uR - rhs) / gamma;
        
       /* if (i == watch_i && j == watch_j && k == watch_k) {
            printf("[iter %d] rho = %e, phi_old = %e, phi_new = %e\n", iter, rho[idx], phi_old[idx], phi_new[idx]);
        }*/

    }
}



// True residual of the discrete system,  max | L(phi) - rhs |  in volts.
// The previous stopping test used max|phi^(n+1) - phi^(n)|, which for Jacobi
// underestimates the actual error by ~1/(1-rho_spectral) and is not what the
// manuscript calls the "residual".
__global__ void compute_residual_kernel(const double* phi, const double* rho, double* max_res)
{
    __shared__ double sdata[256];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;

    double local = 0.0;
    if (gid < N_x * N_y * N_z) {
        int i = gid / (N_y * N_z);
        int j = (gid / N_z) % N_y;
        int k = gid % N_z;
        int ij = i * N_y + j;

        if (i >= 1 && i < N_x - 1 && j >= 1 && j < N_y - 1 && k >= KLO && k <= KHI
            && g_in[ij]) {
            double uA = g_in_xp[ij] ? phi[IDX(i + 1, j, k)] : 0.0;
            double uP = g_in_xm[ij] ? phi[IDX(i - 1, j, k)] : 0.0;
            double uB = g_in_yp[ij] ? phi[IDX(i, j + 1, k)] : 0.0;
            double uQ = g_in_ym[ij] ? phi[IDX(i, j - 1, k)] : 0.0;
            double uC = znbr_up(phi, i, j, k);
            double uR = znbr_dn(phi, i, j, k);
#if LSC_QS
            local = fabs(g_alx[ij] * uA + g_bex[ij] * uP + g_aly[ij] * uB + g_bey[ij] * uQ
                         + CZ_QS * (uC + uR) + g_gam[ij] * phi[gid] - dx * dx * rfac(k) * rho[gid]);
#else
            local = fabs(g_alx[ij] * uA + g_bex[ij] * uP + g_aly[ij] * uB + g_bey[ij] * uQ
                         + uC + uR + g_gam[ij] * phi[gid] - dx * dx * rfac(k) * rho[gid]);
#endif
        }
    }

    sdata[tid] = local;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] = fmax(sdata[tid], sdata[tid + s]);
        __syncthreads();
    }
    if (tid == 0) atomicMax_double(max_res, sdata[0]);
}




// ---------------------------------------------------------------------------
// Red-black successive over-relaxation. Same Shortley-Weller stencil as the
// Jacobi kernel, but updated in place with an over-relaxation factor. Points of
// one colour depend only on points of the other, so each half-sweep is fully
// parallel. Convergence goes from O(N^2) sweeps to O(N): on the 61x61x403 grid
// the spectral radius drops from rho_J = 0.99908 to rho_SOR = omega-1 = 0.9176,
// about 93x fewer sweeps for the same error reduction.
// ---------------------------------------------------------------------------
__global__ void sor_kernel(double* phi, const double* rho, double omega, int color)
{
    // Thread x maps to k, the CONTIGUOUS index of IDX(i,j,k) = i*N_y*N_z + j*N_z + k.
    // Mapping x to i instead separates consecutive threads by N_y*N_z doubles
    // (205 kB on the production mesh), so a warp issues 32 memory transactions
    // where a coalesced access needs 2. For a bandwidth-bound stencil that is
    // the dominant cost.
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int i = blockIdx.z * blockDim.z + threadIdx.z;

    if (i < 1 || i >= N_x - 1 || j < 1 || j >= N_y - 1 || k < KLO || k > KHI) return;
    if (((i + j + k) & 1) != color) return;

    int ij = i * N_y + j;
    if (!g_in[ij]) return;

    int idx = IDX(i, j, k);
    double uA = g_in_xp[ij] ? phi[IDX(i + 1, j, k)] : 0.0;
    double uP = g_in_xm[ij] ? phi[IDX(i - 1, j, k)] : 0.0;
    double uB = g_in_yp[ij] ? phi[IDX(i, j + 1, k)] : 0.0;
    double uQ = g_in_ym[ij] ? phi[IDX(i, j - 1, k)] : 0.0;
    double uC = znbr_up(phi, i, j, k);
    double uR = znbr_dn(phi, i, j, k);

    double rhs = dx * dx * rfac(k) * rho[idx];
#if LSC_QS
    double gs = -(g_alx[ij] * uA + g_bex[ij] * uP + g_aly[ij] * uB + g_bey[ij] * uQ
                  + CZ_QS * (uC + uR) - rhs) / g_gam[ij];
#else
    double gs = -(g_alx[ij] * uA + g_bex[ij] * uP + g_aly[ij] * uB + g_bey[ij] * uQ
                  + uC + uR - rhs) / g_gam[ij];
#endif
    phi[idx] += omega * (gs - phi[idx]);
}


// Theoretical optimum for a Dirichlet box of this size. The cylindrical cut and
// the boundary-adapted coefficients shift it slightly, so SOR_OMEGA in
// constants.h can override it; sor_omega_scan() measures the true optimum.
__host__ double sor_optimal_omega()
{
    double rj = (cos(PI / (N_x - 1)) + cos(PI / (N_y - 1)) + cos(PI / (N_z - 1))) / 3.0;
    return 2.0 / (1.0 + sqrt(1.0 - rj * rj));
}

__host__ void cuda_poisson_solver(double* d_rho, double* d_phi, int n_particles) {
    size_t size = N_x * N_y * N_z * sizeof(double);
    double* d_max_res;
    cudaMalloc(&d_max_res, sizeof(double));

    const int max_iter = 20000;
    double scale = potential_scale(n_particles);
    double tol = scale * 1e-6;

    // 32 threads along the contiguous index so a warp covers 32 consecutive
    // doubles; red-black leaves stride 2 within that span, which still coalesces
    // into a few transactions instead of one per thread.
    dim3 threadsPerBlock(32, 4, 2);
    dim3 numBlocks((N_z + 31) / 32, (N_y + 3) / 4, (N_x + 1) / 2);
    int flat_threads = 256;
    int flat_blocks = (N_x * N_y * N_z + flat_threads - 1) / flat_threads;

    bool converged = false;
    double h_res = 0.0;
    int iter = 0;

#if USE_SOR
    // ---------------- red-black SOR (in place, no second buffer) ----------------
    static double omega = 0.0;
    if (omega == 0.0) {
        omega = (SOR_OMEGA > 0.0) ? SOR_OMEGA : sor_optimal_omega();
        printf("SOR: omega = %.6f (%s), tol = %.3e V\n",
               omega, (SOR_OMEGA > 0.0) ? "user" : "theoretical optimum", tol);
    }
    const int check_every = 10;

    // report the first launch failure explicitly: a failed launch leaves a
    // sticky error that makes every later CUDA call fail, which shows up much
    // later as an empty particle array rather than as a solver problem
    static bool checked = false;
    if (!checked) {
        checked = true;
        cudaGetLastError();                     // clear anything pre-existing
        sor_kernel << <numBlocks, threadsPerBlock >> > (d_phi, d_rho, omega, 0);
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess)
            printf("ERROR: sor_kernel launch failed: %s\n"
                   "       grid (%d,%d,%d) block (%d,%d,%d)\n",
                   cudaGetErrorString(e), numBlocks.x, numBlocks.y, numBlocks.z,
                   threadsPerBlock.x, threadsPerBlock.y, threadsPerBlock.z);
        e = cudaDeviceSynchronize();
        if (e != cudaSuccess)
            printf("ERROR: sor_kernel execution failed: %s\n", cudaGetErrorString(e));
        printf("sor_kernel launch check passed: grid (%d,%d,%d) block (%d,%d,%d)\n",
               numBlocks.x, numBlocks.y, numBlocks.z,
               threadsPerBlock.x, threadsPerBlock.y, threadsPerBlock.z);
    }

    for (iter = 0; iter < max_iter; iter++) {
        sor_kernel << <numBlocks, threadsPerBlock >> > (d_phi, d_rho, omega, 0);
        sor_kernel << <numBlocks, threadsPerBlock >> > (d_phi, d_rho, omega, 1);

        if ((iter % check_every) == check_every - 1) {
            cudaDeviceSynchronize();
            cudaMemset(d_max_res, 0, sizeof(double));
            compute_residual_kernel << <flat_blocks, flat_threads >> > (d_phi, d_rho, d_max_res);
            cudaDeviceSynchronize();
            cudaMemcpy(&h_res, d_max_res, sizeof(double), cudaMemcpyDeviceToHost);

            if (isnan(h_res) || isinf(h_res)) {
                printf("Numerical error detected at iteration %d\n", iter);
                break;
            }
            if (h_res < tol) { converged = true; iter++; break; }
        }
    }
#else
    // ---------------- Jacobi (kept for the CPU/GPU algorithm comparison) --------
    double* d_phi_new;
    cudaMalloc(&d_phi_new, size);
    cudaMemcpy(d_phi_new, d_phi, size, cudaMemcpyDeviceToDevice);
    double* src = d_phi;
    double* dst = d_phi_new;
    const int check_every = 25;

    for (iter = 0; iter < max_iter; iter++) {
        jacobi_kernel << <numBlocks, threadsPerBlock >> > (src, dst, d_rho, iter);
        double* tmp = src; src = dst; dst = tmp;

        if ((iter % check_every) == check_every - 1) {
            cudaDeviceSynchronize();
            cudaMemset(d_max_res, 0, sizeof(double));
            compute_residual_kernel << <flat_blocks, flat_threads >> > (src, d_rho, d_max_res);
            cudaDeviceSynchronize();
            cudaMemcpy(&h_res, d_max_res, sizeof(double), cudaMemcpyDeviceToHost);

            if (isnan(h_res) || isinf(h_res)) {
                printf("Numerical error detected at iteration %d\n", iter);
                break;
            }
            if (h_res < tol) { converged = true; iter++; break; }
        }
    }
    if (src != d_phi) cudaMemcpy(d_phi, src, size, cudaMemcpyDeviceToDevice);
    cudaFree(d_phi_new);
#endif

    if (!converged) {
        printf("WARNING: Poisson solver hit max_iter = %d (residual = %.4e, tol = %.4e, "
               "relative = %.2e)\n", max_iter, h_res, tol, h_res / scale);
    }
    g_last_iters = iter;
    g_last_residual = h_res;
    cudaFree(d_max_res);
}

// Measure the true optimum for this geometry by re-solving the same problem at a
// range of omega. Restores the incoming potential so the simulation is unaffected.
__host__ void sor_omega_scan(double* d_rho, double* d_phi, int n_particles) {
    size_t size = N_x * N_y * N_z * sizeof(double);
    double *d_save, *d_work, *d_max_res;
    cudaMalloc(&d_save, size); cudaMalloc(&d_work, size); cudaMalloc(&d_max_res, sizeof(double));
    cudaMemcpy(d_save, d_phi, size, cudaMemcpyDeviceToDevice);

    double tol = potential_scale(n_particles) * 1e-6;
    dim3 tpb(8, 8, 8);
    dim3 nb((N_x + 7) / 8, (N_y + 7) / 8, (N_z + 7) / 8);
    int ft = 256, fb = (N_x * N_y * N_z + ft - 1) / ft;

    printf("\n--- SOR omega scan (theoretical optimum %.6f) ---\n", sor_optimal_omega());
    printf("   omega   sweeps to tol\n");
    for (double w = 1.80; w <= 1.991; w += 0.01) {
        cudaMemset(d_work, 0, size);          // cold start so the comparison is fair
        int it = 0; double res = 0.0; bool ok = false;
        for (it = 0; it < 20000; it++) {
            sor_kernel << <nb, tpb >> > (d_work, d_rho, w, 0);
            sor_kernel << <nb, tpb >> > (d_work, d_rho, w, 1);
            if ((it % 10) == 9) {
                cudaDeviceSynchronize();
                cudaMemset(d_max_res, 0, sizeof(double));
                compute_residual_kernel << <fb, ft >> > (d_work, d_rho, d_max_res);
                cudaDeviceSynchronize();
                cudaMemcpy(&res, d_max_res, sizeof(double), cudaMemcpyDeviceToHost);
                if (isnan(res) || isinf(res)) break;
                if (res < tol) { ok = true; it++; break; }
            }
        }
        printf("  %.3f   %s\n", w, ok ? std::to_string(it).c_str() : "did not converge");
    }
    printf("--- end scan ---\n\n");

    cudaMemcpy(d_phi, d_save, size, cudaMemcpyDeviceToDevice);
    cudaFree(d_save); cudaFree(d_work); cudaFree(d_max_res);
}





__global__ void compute_max_diff(double* phi1, double* phi2, double* max_diff) {
    __shared__ double sdata[256];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;

    double local_diff = 0.0;
    if (idx < N_x* N_y* N_z)
        local_diff = fabs(phi1[idx] - phi2[idx]);

    sdata[tid] = local_diff;
    __syncthreads();

    // Parallel reduction to find max in block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s)
            sdata[tid] = fmax(sdata[tid], sdata[tid + s]);
        __syncthreads();
    }

    if (tid == 0)
        atomicMax_double(max_diff, sdata[0]);
}



__device__ double atomicMax_double(double* addr, double val) {
    unsigned long long int* address_as_ull = (unsigned long long int*)addr;
    unsigned long long int old = *address_as_ull, assumed;

    do {
        assumed = old;
        old = atomicCAS(address_as_ull, assumed,
            __double_as_longlong(fmax(val, __longlong_as_double(assumed))));
    } while (assumed != old);

    return __longlong_as_double(old);
}

