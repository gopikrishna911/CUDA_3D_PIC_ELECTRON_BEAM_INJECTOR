#include "simulation.cuh"

__global__ void electric_field_kernel(const double* phi, double* __restrict__ Ex, double* __restrict__ Ey, double* __restrict__ Ez)
{
    // global linear index
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= N_x * N_y * N_z) return;

    /* i‑major mapping */
    int i = gid / (N_y * N_z);
    int j = (gid / N_z) % N_y;
    int k = gid % N_z;

    double x = -R + i * dx;
    double y = -R + j * dy;
    double z = -0.5 * H + k * dz;

    // ------ optional masking inside a cylinder ------
#if Z_NEUMANN
    // Neumann ends: the end planes carry a solved potential, so the transverse
    // field is evaluated there too; E_z = 0 there by the boundary condition.
    (void)z;
    if (!(sqrt(x * x + y * y) < R) || (k == 0 && !NEU_IN) || (k == N_z - 1 && !NEU_OUT)) {
         Ex[gid] = Ey[gid] = Ez[gid] = 0.0;
         return;
    }
#else
    if (!is_inside_cylinder_dev(x,y,z)) {
         Ex[gid] = Ey[gid] = Ez[gid] = 0.0;
         return;
    }
#endif

       // neighbour indices, clamped
    int ip = min(i + 1, N_x - 1), im = max(i - 1, 0);
    int jp = min(j + 1, N_y - 1), jm = max(j - 1, 0);
    int kp = min(k + 1, N_z - 1), km = max(k - 1, 0);

    // Finite differences. Dividing by the actual index span (2 in the interior,
    // 1 where the stencil was clamped at an edge) keeps the one-sided
    // differences at k=0 and k=N_z-1 from being halved.
    Ex[gid] = -(phi[IDX(ip, j, k)] - phi[IDX(im, j, k)]) / ((ip - im) * dx);
    Ey[gid] = -(phi[IDX(i, jp, k)] - phi[IDX(i, jm, k)]) / ((jp - jm) * dy);
#if LSC_QS
    Ez[gid] = -CZ_QS * (phi[IDX(i, j, kp)] - phi[IDX(i, j, km)]) / ((kp - km) * dz);
#else
    Ez[gid] = -(phi[IDX(i, j, kp)] - phi[IDX(i, j, km)]) / ((kp - km) * dz);
#endif
#if Z_NEUMANN
    if ((k == 0 && NEU_IN) || (k == N_z - 1 && NEU_OUT)) Ez[gid] = 0.0;
#endif
}
