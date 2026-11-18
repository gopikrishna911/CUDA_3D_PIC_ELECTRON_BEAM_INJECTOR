#include "simulation.cuh"
#include "solenoid_table.h"

__global__ void boris_push_kernel(Particle* prt, int num_particles, double* Ex, double* Ey, double* Ez, double dt)
{
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= num_particles) return;

    Particle p = prt[id];

    //int i=2, j=3, k=5;
    //int idx = IDX(i, j, k);
    //if (id < 5) printf("Ex=%.3e Ey=%.3e Ez=%.3e\n", Ex[idx], Ey[idx], Ez[idx]);

    double ex = tri_interp(Ex, p.x, p.y, p.z);
    double ey = tri_interp(Ey, p.x, p.y, p.z);
    double ez = tri_interp(Ez, p.x, p.y, p.z);

    double bx, by, bz;
    //bx = 0.0;   by = 0.0;   bz=0.0;
    modified_magnetic_field(p.x, p.y, p.z, &bx, &by, &bz);
    //magnetic_field(p.x, p.y, p.z, &bx, &by, &bz);

    const double c2_inv = 1.0 / (vel_c * vel_c);

#if BEAM_SELF_B
    // Self-magnetic field of the beam. For a charge distribution drifting with
    // velocity v, B_self = (v x E)/c^2. Including it reduces the net radial
    // space-charge force from qE_r to qE_r/gamma^2; omitting it overestimates
    // space-charge defocusing by beta^2 (~17% at beta = 0.413).
    bx += (p.vy * ez - p.vz * ey) * c2_inv;
    by += (p.vz * ex - p.vx * ez) * c2_inv;
    bz += (p.vx * ey - p.vy * ex) * c2_inv;
#endif

    const double qom = -e_over_m;

    // --- velocity -> proper velocity u = gamma*v ---
    double v2 = p.vx * p.vx + p.vy * p.vy + p.vz * p.vz;
    double gam = 1.0 / sqrt(1.0 - v2 * c2_inv);
    double ux = p.vx * gam, uy = p.vy * gam, uz = p.vz * gam;

    // --- first half electric impulse ---
    double uxm = ux + qom * ex * dt * 0.5;
    double uym = uy + qom * ey * dt * 0.5;
    double uzm = uz + qom * ez * dt * 0.5;

    // gamma evaluated at the half step sets the rotation angle
    double gam_m = sqrt(1.0 + (uxm * uxm + uym * uym + uzm * uzm) * c2_inv);
    double half_dt_over_gam = dt * 0.5 / gam_m;

    double tx = qom * bx * half_dt_over_gam;
    double ty = qom * by * half_dt_over_gam;
    double tz = qom * bz * half_dt_over_gam;

    double t2 = tx * tx + ty * ty + tz * tz;
    double sx = 2.0 * tx / (1.0 + t2);
    double sy = 2.0 * ty / (1.0 + t2);
    double sz = 2.0 * tz / (1.0 + t2);

    double upx = uxm + (uym * tz - uzm * ty);
    double upy = uym + (uzm * tx - uxm * tz);
    double upz = uzm + (uxm * ty - uym * tx);

    double uxp = uxm + (upy * sz - upz * sy);
    double uyp = uym + (upz * sx - upx * sz);
    double uzp = uzm + (upx * sy - upy * sx);

    // --- second half electric impulse ---
    ux = uxp + qom * ex * dt * 0.5;
    uy = uyp + qom * ey * dt * 0.5;
    uz = uzp + qom * ez * dt * 0.5;

    // --- proper velocity -> velocity ---
    double gam_new = sqrt(1.0 + (ux * ux + uy * uy + uz * uz) * c2_inv);
    p.vx = ux / gam_new;
    p.vy = uy / gam_new;
    p.vz = uz / gam_new;

    p.x += p.vx * dt;
    p.y += p.vy * dt;
    p.z += p.vz * dt;

    prt[id] = p;
}


__device__ inline double tri_interp(const double* F, double x, double y, double z)
{
    const double x0 = -R;
    const double y0 = -R;
    const double z0 = -0.5 * H;

    int i = (int)floor((x - x0) / dx);
    int j = (int)floor((y - y0) / dy);
    int k = (int)floor((z - z0) / dz);

    // clamp to valid cell (leave result 0 if out of bounds)
    if (i < 0 || i >= N_x - 1 || j < 0 || j >= N_y - 1 || k < 0 || k >= N_z - 1)  return 0.0;

    double wx = (x - x0) / dx - i;
    double wy = (y - y0) / dy - j;
    double wz = (z - z0) / dz - k;

    double c000 = F[IDX(i, j, k)];
    double c100 = F[IDX(i + 1, j, k)];
    double c010 = F[IDX(i, j + 1, k)];
    double c110 = F[IDX(i + 1, j + 1, k)];
    double c001 = F[IDX(i, j, k + 1)];
    double c101 = F[IDX(i + 1, j, k + 1)];
    double c011 = F[IDX(i, j + 1, k + 1)];
    double c111 = F[IDX(i + 1, j + 1, k + 1)];

    // standard trilinear
    double c00 = c000 * (1 - wx) + c100 * wx;
    double c01 = c001 * (1 - wx) + c101 * wx;
    double c10 = c010 * (1 - wx) + c110 * wx;
    double c11 = c011 * (1 - wx) + c111 * wx;

    double c0 = c00 * (1 - wy) + c10 * wy;
    double c1 = c01 * (1 - wy) + c11 * wy;

    return c0 * (1 - wz) + c1 * wz;
}


// Solenoid field from the tabulated COMSOL on-axis map. Off-axis components come
// from the paraxial expansion, so div B = curl B = 0 to this order and the radial
// component is derived consistently rather than assumed negligible:
//     B_z(r,z) = B0(z) - (r^2/4) B0"(z)
//     B_r(r,z) = -(r/2) B0'(z)
// Writing B_x = (B_r/r)*x avoids any division by r on axis.
__device__ inline void solenoid_field_table(double x, double y, double z,
                                            double* Bx, double* By, double* Bz)
{
    double zi = (z - TBL_Z0) / TBL_DZ;
    int i = (int)floor(zi);
    if (i < 0)         { i = 0;          zi = 0.0; }
    if (i > TBL_N - 2) { i = TBL_N - 2;  zi = (double)(TBL_N - 1); }
    double w = zi - (double)i;

    double B0 = tbl_B0[i] * (1.0 - w) + tbl_B0[i + 1] * w;
    double B1 = tbl_B1[i] * (1.0 - w) + tbl_B1[i + 1] * w;
    double B2 = tbl_B2[i] * (1.0 - w) + tbl_B2[i + 1] * w;

    double r2 = x * x + y * y;
    *Bz = NI * (B0 - 0.25 * r2 * B2);
    double Br_over_r = NI * (-0.5 * B1);
    *Bx = Br_over_r * x;
    *By = Br_over_r * y;
}

__device__ inline void modified_magnetic_field(double x, double y, double z, double* Bx, double* By, double* Bz)
{
#if USE_FIELD_TABLE
    solenoid_field_table(x, y, z, Bx, By, Bz);
#else
    magnetic_field(x, y, z, Bx, By, Bz);            // Tesla
    double r2 = x * x + y * y;
    if (r2 <= 1.0e-4) {                             // r <= 0.01 m
        double BzG = *Bz * 1e4;                     // to gauss
        double zmm = z * 1e3;
        BzG *= (fabs(z) <= 0.5 * L) ? f_in(zmm) : f_out(zmm);
        *Bz = BzG * 1e-4;                           // back to Tesla
    }
#endif
}


__device__ inline void magnetic_field(double x, double y, double z, double* Bx, double* By, double* Bz)
{
   double s = z + 0.5 * L;                   
   gauss_field_solver(x, y, s, Bx, By, Bz);
}


__device__ inline void gauss_field_solver(double x, double y, double s, double* Bx, double* By, double* Bs)
{
   *Bx = *By = *Bs = 0.0;
   double nodes[64] = {
    -0.0243502926634244,  0.0243502926634244,  -0.0729931217877990,  0.0729931217877990, -0.1214628192961206,  0.1214628192961206,  -0.1696444204239928,  0.1696444204239928,
    -0.2174236437400071,  0.2174236437400071,  -0.2646871622087674,  0.2646871622087674, -0.3113228719902110,  0.3113228719902110,  -0.3572201583376681,  0.3572201583376681,
    -0.4022701579639916,  0.4022701579639916,  -0.4463660172534641,  0.4463660172534641, -0.4894031457070530,  0.4894031457070530,  -0.5312794640198946,  0.5312794640198946,
    -0.5718956462026340,  0.5718956462026340,  -0.6111553551723933,  0.6111553551723933, -0.6489654712546573,  0.6489654712546573,  -0.6852363130542333,  0.6852363130542333,
    -0.7198818501716109,  0.7198818501716109,  -0.7528199072605319,  0.7528199072605319, -0.7839723589433414,  0.7839723589433414,  -0.8132653151227975,  0.8132653151227975,
    -0.8406292962525803,  0.8406292962525803,  -0.8659993981540928,  0.8659993981540928, -0.8893154459951141,  0.8893154459951141,  -0.9105221370785028,  0.9105221370785028,
    -0.9295691721319396,  0.9295691721319396,  -0.9464113748584028,  0.9464113748584028, -0.9610087996520538,  0.9610087996520538,  -0.9733268277899110,  0.9733268277899110,
    -0.9833362538846260,  0.9833362538846260,  -0.9910133714767443,  0.9910133714767443, -0.9963401167719553,  0.9963401167719553,  -0.9993050417357722,  0.9993050417357722
   };

   double weights[64] = {
       0.0486909570091397,  0.0486909570091397,  0.0485754674415034,  0.0485754674415034, 0.0483447622348030,  0.0483447622348030,  0.0479993885964583,  0.0479993885964583,
       0.0475401657148303,  0.0475401657148303,  0.0469681828162100,  0.0469681828162100, 0.0462847965813144,  0.0462847965813144,  0.0454916279274181,  0.0454916279274181,
       0.0445905581637566,  0.0445905581637566,  0.0435837245293235,  0.0435837245293235, 0.0424735151236536,  0.0424735151236536,  0.0412625632426235,  0.0412625632426235,
       0.0399537411327203,  0.0399537411327203,  0.0385501531786156,  0.0385501531786156, 0.0370551285402400,  0.0370551285402400,  0.0354722132568824,  0.0354722132568824,
       0.0338051618371416,  0.0338051618371416,  0.0320579283548516,  0.0320579283548516, 0.0302346570724025,  0.0302346570724025,  0.0283396726142595,  0.0283396726142595,
       0.0263774697150547,  0.0263774697150547,  0.0243527025687109,  0.0243527025687109, 0.0222701738083833,  0.0222701738083833,  0.0201348231535302,  0.0201348231535302,
       0.0179517157756973,  0.0179517157756973,  0.0157260304760247,  0.0157260304760247, 0.0134630478967186,  0.0134630478967186,  0.0111681394601311,  0.0111681394601311,
       0.0088467598263639,  0.0088467598263639,  0.0065044579689784,  0.0065044579689784, 0.0041470332605625,  0.0041470332605625,  0.0017832807216964,  0.0017832807216964
   };
#pragma unroll
   for (int n = 0; n < 64; ++n) {
       double theta = PI * (1.0 + nodes[n]);
       double w = PI * weights[n];
       *Bx += w * fBx(x, y, s, theta);
       *By += w * fBy(x, y, s, theta);
       *Bs += w * fBs(x, y, s, theta);
   }
}


__device__ double f_in(double z_mm)
{
    return fit_a0 * (1.0 + cosh(fit_b0 * z_mm));
}

__device__ double f_out(double z_mm)
{
    double az = fabs(z_mm), z2 = z_mm * z_mm;
    return 1.0 + fit_a1 * az + fit_a2 * z2 + fit_a3 * az * z2 + fit_a4 * z2 * z2;
}