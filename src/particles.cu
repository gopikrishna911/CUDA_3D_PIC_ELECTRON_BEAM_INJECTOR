#include "simulation.cuh"

__global__ void inject_particles_kernel(Particle* particles, int* num_particles, int N_inject, int current_step, unsigned long long seed) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N_inject) return;




    double x, y, r, theta;

    //MTState local_state;
    //init_genrand64(&local_state, seed + idx);
    //r = R0_beam * sqrt(genrand64_real(&local_state));
    //theta = 2.0 * PI * genrand64_real(&local_state);
    
    curandStateXORWOW_t local_state;
    //curandStateMRG32k3a local_state;
    curand_init(-seed * 536870911, idx, current_step, &local_state);
    r = R0_beam * sqrt(curand_uniform_double(&local_state));
    theta = 2.0 * PI * curand_uniform_double(&local_state);

    x = r * cos(theta);
    y = r * sin(theta);


    // Atomic increment to get unique particle index
    int p_idx = atomicAdd(num_particles, 1);
    //if (p_idx >= MAX_PARTICLES) { return; }

    // Initialize particle
    particles[p_idx].x = x;
    particles[p_idx].y = y;
    // Half a cell inside the domain. Injecting exactly on z = -H/2 puts the
    // particle on grid plane k=0, which is_inside_cylinder_dev() excludes (its z
    // test is strict), so E is forced to zero there and most of the deposited
    // charge lands on a node the solver never updates.
    particles[p_idx].z = -0.5 * H + 0.5 * dz;
    // sigma_th2 = kT/m is already the variance of one velocity component,
    // so the standard deviation is sqrt(sigma_th2). (Was multiplied by 3.)
    particles[p_idx].vz = rel_beta0 * vel_c + curand_normal_double(&local_state) * sqrt(sigma_th2);

    // For a uniform disc of radius R0_beam, sigma_x = R0_beam/2, so
    //   eps_n = (beta*gamma) * sigma_x * (sigma_v/vz)  =>  sigma_v = 2*eps_n*vz/(beta*gamma*R0)
    // The original factor of sqrt(2) understated sigma_v by sqrt(2).
    double sigma_v = beam_emit * particles[p_idx].vz * 2.0 / (rel_beta0 * rel_gamma0 * R0_beam);

    particles[p_idx].vx = curand_normal_double(&local_state) * sigma_v;
    particles[p_idx].vy = curand_normal_double(&local_state) * sigma_v;
    particles[p_idx].alive = 1;
    particles[p_idx].slice_index = current_step;
}

__global__ void remove_escaped_particles_kernel(Particle* particles, int* num_particles,
                                                Particle* exit_screen, int* n_exit, int max_exit)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_particles = *num_particles;
    if (idx >= total_particles) return;

    Particle p = particles[idx];
    double r2 = p.x * p.x + p.y * p.y;

    bool in_pipe          = (r2 <= R * R);
    bool past_exit        = (p.z >  0.5 * H);
    bool behind_entrance  = (p.z < -0.5 * H);

    // Particles that leave through the downstream face are recorded on a virtual
    // screen at z = +H/2. They are back-drifted to the plane so that every
    // recorded particle is measured at the same z; a fixed-time snapshot instead
    // mixes particles at different longitudinal positions and inflates the
    // apparent transverse emittance.
    if (in_pipe && past_exit && p.vz > 0.0) {
        double dt_back = (p.z - 0.5 * H) / p.vz;
        Particle q = p;
        q.x -= p.vx * dt_back;
        q.y -= p.vy * dt_back;
        q.z  = 0.5 * H;
        int s = atomicAdd(n_exit, 1);
        if (s < max_exit) exit_screen[s] = q;
    }

    particles[idx].alive = in_pipe && !past_exit && !behind_entrance;
}


struct is_dead
{
    __host__ __device__ bool operator()(const Particle& p) const { return !p.alive; }
};

int compact_particles(Particle* d_particles, int num_particles_host)      // <- value, not pointer
{
    thrust::device_ptr<Particle> t_first(d_particles);
    thrust::device_ptr<Particle> t_last = t_first + num_particles_host;

    thrust::device_ptr<Particle> new_end =
        thrust::remove_if(thrust::device, t_first, t_last, is_dead());

    return static_cast<int>(new_end - t_first);
}

__global__ void reset_rho_kernel(double* rho) {
    // Flat 1D indexing. This kernel previously computed i,j,k from blockIdx.x/y/z
    // but was launched with a 1D grid, so blockIdx.y/z and threadIdx.y/z were
    // always zero: it cleared only rho[IDX(i,0,0)] for i < N_x, i.e. 61 cells out
    // of N_x*N_y*N_z. Charge therefore accumulated across every timestep.
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N_x * N_y * N_z) return;
    rho[idx] = 0.0;
}



void save_particle_snapshot(Particle *particles, int num_particles, int t) {
    char filename[64];
    snprintf(filename, sizeof(filename), "particles_t%03d_test2.csv", t);

    FILE *fp = fopen(filename, "w");
    if (!fp) {
        perror("Error opening particle snapshot file");
        return;
    }

    fprintf(fp, "x[m],\t y[m],\t z[m],\t vx[m/s],\t vy[m/s],\t vz[m/s],\t slice\n");

    for (int i = 0; i < num_particles; i++) {
        Particle p = particles[i];
        fprintf(fp, "%.6e,\t %.6e,\t %.6e,\t %.6e,\t %.6e,\t %.6e,\t %d\n", p.x, p.y, p.z, p.vx, p.vy, p.vz, p.slice_index);
    }

    fclose(fp);
}