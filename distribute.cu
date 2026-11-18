#include "simulation.cuh"

__global__ void distribute_charge_kernel(Particle* p, int num_particles, double* rho_grid) 
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_particles) return;   // FIX: was 'tid >= N', which capped deposition
                                        // at the first N particles regardless of how many
                                        // had been injected.

    const double x0 = -R;
    const double y0 = -R;
    const double z0 = -0.5 * H;

    double xp = p[tid].x;
    double yp = p[tid].y;
    double zp = p[tid].z;

    int i = (int)floor((xp - x0) / dx);
    int j = (int)floor((yp - y0) / dy);
    int k = (int)floor((zp - z0) / dz);

    if (i < 0 || i >= N_x - 1 || j < 0 || j >= N_y - 1 || k < 0 || k >= N_z - 1) return;

    double wx = (xp - x0) / dx - i;
    double wy = (yp - y0) / dy - j;
    double wz = (zp - z0) / dz - k;

    double one_minus_x = 1.0 - wx;
    double one_minus_y = 1.0 - wy;
    double one_minus_z = 1.0 - wz;

    const double epsilon = 1e-3;

    // Grid point positions (identical to CPU)
    double xg[8] = { x0 + i * dx, x0 + (i + 1) * dx, x0 + i * dx, x0 + i * dx,
                    x0 + (i + 1) * dx, x0 + (i + 1) * dx, x0 + i * dx, x0 + (i + 1) * dx };
    double yg[8] = { y0 + j * dy, y0 + j * dy, y0 + (j + 1) * dy, y0 + j * dy,
                    y0 + (j + 1) * dy, y0 + j * dy, y0 + (j + 1) * dy, y0 + (j + 1) * dy };

    // CIC weights
    double weights[8] = {
        one_minus_x * one_minus_y * one_minus_z,
        wx * one_minus_y * one_minus_z,
        one_minus_x * wy * one_minus_z,
        one_minus_x * one_minus_y * wz,
        wx * wy * one_minus_z,
        wx * one_minus_y * wz,
        one_minus_x * wy * wz,
        wx * wy * wz
    };


    // Case 1: Very close to a grid point
    if (fabs(wx) < epsilon && fabs(wy) < epsilon && fabs(wz) < epsilon && IS_INSIDE(xg[0], yg[0])) {
        atomicAdd(&rho_grid[IDX(i, j, k)], e);
        return;
    }

    // Case 2: Very close to an edge (x-aligned)
    if (fabs(wy) < epsilon && fabs(wz) < epsilon) {
        if (IS_INSIDE(xg[0], yg[0])) atomicAdd(&rho_grid[IDX(i, j, k)], e * one_minus_x);
        if (IS_INSIDE(xg[1], yg[1])) atomicAdd(&rho_grid[IDX(i + 1, j, k)], e * wx);
        return;
    }

    // Case 3: Very close to an edge (y-aligned)
    if (fabs(wx) < epsilon && fabs(wz) < epsilon) {
        if (IS_INSIDE(xg[0], yg[0])) atomicAdd(&rho_grid[IDX(i, j, k)], e * one_minus_y);
        if (IS_INSIDE(xg[2], yg[2])) atomicAdd(&rho_grid[IDX(i, j + 1, k)], e * wy);
        return;
    }

    // Case 4: Very close to an edge (z-aligned)
    if (fabs(wx) < epsilon && fabs(wy) < epsilon) {
        if (IS_INSIDE(xg[0], yg[0])) atomicAdd(&rho_grid[IDX(i, j, k)], e * one_minus_z);
        if (IS_INSIDE(xg[3], yg[3])) atomicAdd(&rho_grid[IDX(i, j, k + 1)], e * wz);
        return;
    }

    // Case 5: Very close to a face (xy-plane)
    if (fabs(wz) < epsilon) {
        if (IS_INSIDE(xg[0], yg[0])) atomicAdd(&rho_grid[IDX(i, j, k)], e * one_minus_x * one_minus_y);
        if (IS_INSIDE(xg[1], yg[1])) atomicAdd(&rho_grid[IDX(i + 1, j, k)], e * wx * one_minus_y);
        if (IS_INSIDE(xg[2], yg[2])) atomicAdd(&rho_grid[IDX(i, j + 1, k)], e * one_minus_x * wy);
        if (IS_INSIDE(xg[4], yg[4])) atomicAdd(&rho_grid[IDX(i + 1, j + 1, k)], e * wx * wy);
        return;
    }

    // Case 6: Very close to a face (yz-plane)
    if (fabs(wx) < epsilon) {
        if (IS_INSIDE(xg[0], yg[0])) atomicAdd(&rho_grid[IDX(i, j, k)], e * one_minus_y * one_minus_z);
        if (IS_INSIDE(xg[2], yg[2])) atomicAdd(&rho_grid[IDX(i, j + 1, k)], e * wy * one_minus_z);
        if (IS_INSIDE(xg[3], yg[3])) atomicAdd(&rho_grid[IDX(i, j, k + 1)], e * one_minus_y * wz);
        if (IS_INSIDE(xg[6], yg[6])) atomicAdd(&rho_grid[IDX(i, j + 1, k + 1)], e * wy * wz);
        return;
    }

    // Case 7: Very close to a face (xz-plane)
    if (fabs(wy) < epsilon) {
        if (IS_INSIDE(xg[0], yg[0])) atomicAdd(&rho_grid[IDX(i, j, k)], e * one_minus_x * one_minus_z);
        if (IS_INSIDE(xg[1], yg[1])) atomicAdd(&rho_grid[IDX(i + 1, j, k)], e * wx * one_minus_z);
        if (IS_INSIDE(xg[3], yg[3])) atomicAdd(&rho_grid[IDX(i, j, k + 1)], e * one_minus_x * wz);
        if (IS_INSIDE(xg[5], yg[5])) atomicAdd(&rho_grid[IDX(i + 1, j, k + 1)], e * wx * wz);
        return;
    }

    // Case 8: General case with boundary normalization
    double sum_valid = 0.0;
    bool mask[8];
    for (int m = 0; m < 8; m++) {
        mask[m] = IS_INSIDE(xg[m], yg[m]);
        if (mask[m]) sum_valid += weights[m];
    }
    if (sum_valid == 0.0) return;

    if (mask[0]) atomicAdd(&rho_grid[IDX(i, j, k)], e * weights[0] / sum_valid);
    if (mask[1]) atomicAdd(&rho_grid[IDX(i + 1, j, k)], e * weights[1] / sum_valid);
    if (mask[2]) atomicAdd(&rho_grid[IDX(i, j + 1, k)], e * weights[2] / sum_valid);
    if (mask[3]) atomicAdd(&rho_grid[IDX(i, j, k + 1)], e * weights[3] / sum_valid);
    if (mask[4]) atomicAdd(&rho_grid[IDX(i + 1, j + 1, k)], e * weights[4] / sum_valid);
    if (mask[5]) atomicAdd(&rho_grid[IDX(i + 1, j, k + 1)], e * weights[5] / sum_valid);
    if (mask[6]) atomicAdd(&rho_grid[IDX(i, j + 1, k + 1)], e * weights[6] / sum_valid);
    if (mask[7]) atomicAdd(&rho_grid[IDX(i + 1, j + 1, k + 1)], e * weights[7] / sum_valid);
}