#ifndef SIMULATION_H
#define SIMULATION_H

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "constants.h"

#include <cuda.h>
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <thrust/host_vector.h>
#include <thrust/device_vector.h>
#include <thrust/scan.h>
#include <thrust/sort.h>
#include <thrust/copy.h>
#include <thrust/remove.h>

typedef struct {
    double x, y, z;     // Position
    double vx, vy, vz;  // Velocity
    int alive;          // Activity flag
    int slice_index;    //slice number
} Particle;

constexpr auto NN = 312;
constexpr auto MM = 156;
constexpr auto MATRIX_A = 0xB5026F5AA96619E9ULL;
constexpr auto UM = 0xFFFFFFFF80000000ULL;
constexpr auto LM = 0x7FFFFFFFULL;
struct MTState {
    unsigned long long mt[NN];
    int mti;
};

#define IDX(i,j,k) ((i) * N_y * N_z + (j) * N_z + (k))

__device__ inline bool IS_INSIDE(double x, double y) { return (x * x + y * y) <= (R * R); }

unsigned long long generate_seed(int step);

__global__ void reset_rho_kernel(double* rho);

__global__ void inject_particles_kernel(Particle* particles, int* num_particles, int N_inject, int current_step, unsigned long long seed);

//==========================================================================================================================================
//==========================================================================================================================================

__device__ static inline void init_genrand64(MTState* state, unsigned long long seed) {
    state->mt[0] = seed;
    state->mti = 1;
    for (int i = 1; i < NN; i++) {
        state->mt[i] = (6364136223846793005ULL * (state->mt[i - 1] ^ (state->mt[i - 1] >> 62)) + i);
    }
}

//==========================================================================================================================================
//==========================================================================================================================================

__device__ static inline double genrand64_real(MTState* state) {
    int i;
    unsigned long long x;
    static __device__ unsigned long long mag01[2] = { 0ULL, MATRIX_A };

    if (state->mti >= NN) {
        if (state->mti == NN + 1) {
            init_genrand64(state, 5489ULL);
        }

        for (i = 0; i < NN - MM; i++) {
            x = (state->mt[i] & UM) | (state->mt[i + 1] & LM);
            state->mt[i] = state->mt[i + MM] ^ (x >> 1) ^ mag01[(int)(x & 1ULL)];
        }
        for (; i < NN - 1; i++) {
            x = (state->mt[i] & UM) | (state->mt[i + 1] & LM);
            state->mt[i] = state->mt[i + (MM - NN)] ^ (x >> 1) ^ mag01[(int)(x & 1ULL)];
        }
        x = (state->mt[NN - 1] & UM) | (state->mt[0] & LM);
        state->mt[NN - 1] = state->mt[MM - 1] ^ (x >> 1) ^ mag01[(int)(x & 1ULL)];

        state->mti = 0;
    }

    x = state->mt[state->mti++];

    x ^= (x >> 29) & 0x5555555555555555ULL;
    x ^= (x << 17) & 0x71D67FFFEDA60000ULL;
    x ^= (x << 37) & 0xFFF7EEE000000000ULL;
    x ^= (x >> 43);

    return (x >> 12) * (1.0 / 4503599627370496.0);
}

//==========================================================================================================================================
//==========================================================================================================================================

__global__ void distribute_charge_kernel(Particle* p, int num_particles, double* rho_grid);

__host__ void init_stencil_geometry();

__host__ void cuda_poisson_solver(double* d_rho, double* d_phi, int n_particles);

__global__ void sor_kernel(double* phi, const double* rho, double omega, int color);

__host__ double sor_optimal_omega();

__host__ void sor_omega_scan(double* d_rho, double* d_phi, int n_particles);

extern int    g_last_iters;
extern double g_last_residual;

__global__ void compute_max_diff(double* phi1, double* phi2, double* max_diff);

__global__ void compute_residual_kernel(const double* phi, const double* rho, double* max_res);

__device__ double atomicMax_double(double* addr, double val);

__global__ void electric_field_kernel(const double* phi, double* __restrict__ Ex, double* __restrict__ Ey, double* __restrict__ Ez);

__device__ inline double tri_interp(const double* F, double x, double y, double z);

//__device__ double fBx(double x, double y, double s, double phi);
//
//__device__ double fBy(double x, double y, double s, double phi);
//
//__device__ double fBs(double x, double y, double s, double phi);

//==========================================================================================================================================
//==========================================================================================================================================

__device__ static inline double fBx(double x, double y, double s, double phi) {
    double C = x * cos(phi) + y * sin(phi);
    double B_l = x * x + y * y - C * C + (s - L) * (s - L);
    double B_r = x * x + y * y - C * C + s * s;

    double I_l = C * log((b_sol - C + sqrt((b_sol - C) * (b_sol - C) + B_l)) / (a_sol - C + sqrt((a_sol - C) * (a_sol - C) + B_l))) + sqrt((b_sol - C) * (b_sol - C) + B_l) - sqrt((a_sol - C) * (a_sol - C) + B_l);
    double I_r = C * log((b_sol - C + sqrt((b_sol - C) * (b_sol - C) + B_r)) / (a_sol - C + sqrt((a_sol - C) * (a_sol - C) + B_r))) + sqrt((b_sol - C) * (b_sol - C) + B_r) - sqrt((a_sol - C) * (a_sol - C) + B_r);

    return mag_factor * (I_l - I_r) * cos(phi);
}

//==========================================================================================================================================
//==========================================================================================================================================

__device__ static inline double fBy(double x, double y, double s, double phi) {
    double C = x * cos(phi) + y * sin(phi);
    double B_l = x * x + y * y - C * C + (s - L) * (s - L);
    double B_r = x * x + y * y - C * C + s * s;

    double I_l = C * log((b_sol - C + sqrt((b_sol - C) * (b_sol - C) + B_l)) / (a_sol - C + sqrt((a_sol - C) * (a_sol - C) + B_l))) + sqrt((b_sol - C) * (b_sol - C) + B_l) - sqrt((a_sol - C) * (a_sol - C) + B_l);
    double I_r = C * log((b_sol - C + sqrt((b_sol - C) * (b_sol - C) + B_r)) / (a_sol - C + sqrt((a_sol - C) * (a_sol - C) + B_r))) + sqrt((b_sol - C) * (b_sol - C) + B_r) - sqrt((a_sol - C) * (a_sol - C) + B_r);

    return mag_factor * (I_l - I_r) * sin(phi);
}

//==========================================================================================================================================
//==========================================================================================================================================

__device__ static inline double fBs(double x, double y, double s, double phi) {
    // printf("Helo from fBs");
    if (x == 0 && y == 0) {
        x = y = 1e-12;
        if (s == 0)
            s = 1e-12;
        if (s == L)
            s = L - 1e-12;
    }
    double C = x * cos(phi) + y * sin(phi);
    double B = x * x + y * y - C * C;
    double B_l = x * x + y * y - C * C + (s - L) * (s - L);
    double B_r = x * x + y * y - C * C + s * s;

    double I_l = (L - s) * log((b_sol - C + sqrt((b_sol - C) * (b_sol - C) + B_l)) / (a_sol - C + sqrt((a_sol - C) * (a_sol - C) + B_l))) + 0.5 * C
        * log(((sqrt((b_sol - C) * (b_sol - C) + B_l) - (L - s)) * (sqrt((a_sol - C) * (a_sol - C) + B_l) + (L - s))) / ((sqrt((b_sol - C) * (b_sol - C) + B_l) + (L - s)) * (sqrt((a_sol - C) * (a_sol - C) + B_l) - (L - s))))
        + sqrt(B) * (atan(((L - s) * (a_sol - C)) / (sqrt(B) * sqrt((a_sol - C) * (a_sol - C) + B_l))) - atan(((L - s) * (b_sol - C)) / (sqrt(B) * sqrt((b_sol - C) * (b_sol - C) + B_l))));

    double I_r = s * log((b_sol - C + sqrt((b_sol - C) * (b_sol - C) + B_r)) / (a_sol - C + sqrt((a_sol - C) * (a_sol - C) + B_r))) + 0.5 * C
        * log(((sqrt((b_sol - C) * (b_sol - C) + B_r) - s) * (sqrt((a_sol - C) * (a_sol - C) + B_r) + s)) / ((sqrt((b_sol - C) * (b_sol - C) + B_r) + s) * (sqrt((a_sol - C) * (a_sol - C) + B_r) - s)))
        + sqrt(B) * (atan((s * (a_sol - C)) / (sqrt(B) * sqrt((a_sol - C) * (a_sol - C) + B_r))) - atan((s * (b_sol - C)) / (sqrt(B) * sqrt((b_sol - C) * (b_sol - C) + B_r))));

    return mag_factor * (I_l + I_r);
}

__device__ inline void solenoid_field_table(double x, double y, double z, double* Bx, double* By, double* Bz);

__device__ inline void modified_magnetic_field(double x, double y, double z, double* Bx, double* By, double* Bz);

__device__ inline void magnetic_field(double x, double y, double z, double* Bx, double* By, double* Bz);

__device__ inline void gauss_field_solver(double x, double y, double s, double* Bx, double* By, double* Bs);

__device__ double f_in(double z_mm);

__device__ double f_out(double z_mm);

__global__ void boris_push_kernel(Particle* prt, int num_particles, double* Ex, double* Ey, double* Ez, double dt);

__global__ void remove_escaped_particles_kernel(Particle* particles, int* num_particles,
                                                Particle* exit_screen, int* n_exit, int max_exit);

int compact_particles(Particle* d_particles, int num_particles_host);

void save_particle_snapshot(Particle *particles, int num_particles, int t);


__device__ inline double a_forward(double x, double y) {
    if ((x + dx) * (x + dx) + y * y > R * R) {
        double x_boundary = sqrt(R * R - y * y);
        double dist = x_boundary - x;
        return (dist > 0.0) ? dist / dx : 0.0;
    }
    return 1.0;
}

__device__ inline double a_backward(double x, double y) {
    if ((x - dx) * (x - dx) + y * y > R * R) {
        double x_boundary = -sqrt(R * R - y * y);
        double dist = x - x_boundary;
        return (dist > 0.0) ? dist / dx : 0.0;
    }
    return 1.0;
}

__device__ inline double b_forward(double x, double y) {
    if (x * x + (y + dy) * (y + dy) > R * R) {
        double y_boundary = sqrt(R * R - x * x);
        double dist = y_boundary - y;
        return (dist > 0.0) ? dist / dy : 0.0;
    }
    return 1.0;
}

__device__ inline double b_backward(double x, double y) {
    if (x * x + (y - dy) * (y - dy) > R * R) {
        double y_boundary = -sqrt(R * R - x * x);
        double dist = y - y_boundary;
        return (dist > 0.0) ? dist / dy : 0.0;
    }
    return 1.0;
}

static __device__ inline bool is_inside_cylinder_dev(double x, double y, double z) {
    double r = sqrt(x * x + y * y);
    return (r < R) && (z > -H / 2) && (z < H / 2);
}

__host__ inline double potential_scale(int total_particles) {
    double sys_volume = PI * R * R * H;
    double total_charge = total_particles * macro_chg;
    double rho0 = total_charge / sys_volume;
    return (rho0 * R * R) / permt;
}

#endif