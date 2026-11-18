#ifndef CONSTANTS_H
#define CONSTANTS_H

#include <math.h>


// #define N 1e7        // Number of particles
constexpr double H = 0.402;          // Cylinder Box height (m);
constexpr double R = 0.030;            // Cylinder radius (m)
constexpr int N_x = 61;           // Grid points in x;
constexpr int N_y = 61;          // Grid points in y
constexpr int N_z = 403;           // Grid points in z
constexpr double PI = 3.14159265359;
constexpr double dx = (2.0 * R / (N_x - 1));  // Grid spacing x
constexpr double dy = (2.0 * R / (N_y - 1));  // Grid spacing y
constexpr double dz = (H / (N_z - 1));        // Grid spacing z
constexpr double e_chg = 1.60217663e-19;
constexpr double macro_fac = 1.513441e4;
constexpr double macro_chg = macro_fac * e_chg;
constexpr double permt = 8.85418782e-12;

constexpr double Ip = 1000.0;                       //mA
constexpr double step = dx * 1e3;               //mm
constexpr double rest_mE = 510.99895 * 1e3;     //eV
constexpr double T0 = 50.0 * 1e3;                 //eV
constexpr double rel_gamma0 = (T0 + rest_mE) / (rest_mE);
// constexpr double rel_beta0 = sqrt(rel_gamma0 * rel_gamma0 - 1) / rel_gamma0;
constexpr double rel_beta0 = 0.41268698;

// N (macroparticles per slice) and the bunch timing are derived from the beam
// current further down, once dt is defined.
constexpr double beam_emit = 30.0e-6;   // normalized rms emittance, m-rad.
                                        // 30 pi mm-mrad in accelerator convention means
                                        // eps = 30 mm-mrad; the "pi" belongs to the unit
                                        // label (ellipse area = pi*eps), not the value.
constexpr double vel_c = 299792458.0;           //ms-1
constexpr double e_over_m = 1.7588200084e11;    //C . kg-1
constexpr double R0_beam = 4 * 1e-3;            // m
constexpr double m_e = 9.109383714e-31;         //kg
constexpr double Temp = 1350;					//Kelvin
constexpr double k_Boltzmann = 1.380649e-23;		//J per K
constexpr double sigma_th2 = k_Boltzmann * Temp / m_e;		//thermal velocity

constexpr double e = (macro_chg / (permt * dx * dy * dz));

constexpr double L = 0.25;          //solenoid length
constexpr double a_sol = 0.032;
constexpr double b_sol = 0.0368;
constexpr double NI = 6000;         // NI in A (magnetomotive force)
constexpr double mag_factor = (NI * 1e-7) / (L * (b_sol - a_sol));
constexpr double MU_0 = 4 * PI * 1e-7;

// Include the beam's own magnetic field in the Lorentz force (net radial
// space-charge force becomes qE_r/gamma^2). Set to 0 to reproduce the
// electrostatic-only behaviour of the original code.
#define BEAM_SELF_B 1

// Quasi-static relativistic field solve.
//   1 = solve (grad_perp^2 + gamma0^-2 d_z^2) phi = -rho/eps0 and take
//       E_z = -gamma0^-2 dphi/dz: the rest-frame electrostatic field of a bunch
//       moving at gamma0, expressed in the laboratory frame. Together with
//       BEAM_SELF_B this is the full first-order relativistic space-charge force.
//   0 = static laboratory-frame solve (as in the submitted manuscript), which
//       overestimates the longitudinal space-charge field by up to gamma0^2.
#define LSC_QS 1
constexpr double CZ_QS = LSC_QS ? 1.0 / (rel_gamma0 * rel_gamma0) : 1.0;

// Space charge on/off. With 0 the deposition, Poisson solve and field
// evaluation are skipped and E stays zero, so particles feel only the external
// solenoid. Running a case both ways and differencing isolates the space-charge
// contribution while the external field -- including its off-axis nonlinearity --
// cancels identically.
#define SPACE_CHARGE 1

// ---- ASTRA benchmark mode ----
// 1 = load the initial distribution from an ASTRA particle file instead of
//     injecting slice by slice, and log sigma_x / eps_n vs z in ASTRA's
//     Xemit column format so the two codes can be plotted together.
#define BENCHMARK_MODE 1
#define BENCH_FILE  "bench.ini"
#define BENCH_EMIT_EVERY 8          // steps between emittance records (~1 mm)

// Poisson solver.
//   1 = red-black SOR (recommended; ~93x fewer sweeps than Jacobi on this grid)
//   0 = Jacobi, kept so the CPU and GPU can be timed on the same algorithm
// Axial end-plane condition for the field solve.
//   0 = Dirichlet, phi = 0 at z = +-H/2 (production setting)
//   1 = Neumann, dphi/dz = 0 at both planes. Only used to bracket the effect of
//       the end planes: Dirichlet and Neumann place image charges of opposite
//       sign, so the open-boundary result lies between the two.
//   2 = Neumann at the exit plane only, entrance Dirichlet
//   3 = Neumann at the entrance plane only, exit Dirichlet
#define Z_NEUMANN 0
#if Z_NEUMANN == 1 || Z_NEUMANN == 3
#define NEU_IN 1
#else
#define NEU_IN 0
#endif
#if Z_NEUMANN == 1 || Z_NEUMANN == 2
#define NEU_OUT 1
#else
#define NEU_OUT 0
#endif

// Injection seed. 0 = random (default). Any other value makes the injection
// deterministic, so two runs differing only in one setting can be compared
// without sampling noise.
#define FIXED_SEED 0

#define USE_SOR 1
// Over-relaxation factor. 0 = use the theoretical optimum computed from the grid
// dimensions (1.917593 for 61x61x403). Set >0 to override, e.g. after an
// omega scan for the actual cylindrical geometry.
#define SOR_OMEGA 0.0
// Run a one-off omega scan at timestep SOR_SCAN_STEP and print the result.
#define SOR_SCAN      0
#define SOR_SCAN_STEP 800

// Solenoid field model.
//   1 = tabulated COMSOL on-axis map + paraxial off-axis expansion (recommended)
//   0 = Biot-Savart quadrature + the f_in/f_out empirical correction below
#define USE_FIELD_TABLE 1

// ---- MuMETAL shielding correction to the on-axis solenoid field ----
// Values are those published in Table 1 of the manuscript. Keep this the single
// source of truth; integrator.cu previously carried a different, ~10% divergent set.
constexpr double fit_a0 = 0.500501;      // core region, |z| < L/2
constexpr double fit_b0 = 0.004670;
constexpr double fit_a1 = -3.066358e-02; // tail region, |z| >= L/2
constexpr double fit_a2 =  8.985148e-04;
constexpr double fit_a3 = -7.527939e-06;
constexpr double fit_a4 =  1.857738e-08;

constexpr double dt = 1e-12;

// ---------------- bunch definition ----------------
// Peak current 1 A, bunched into 60 deg of a 107.5 MHz RF period.
// Mean current over the full RF cycle is then 1 A * (60/360) ~ 167 mA.
constexpr double I_peak = 1.0;                              // A
constexpr double f_rf = 107.5e6;                            // Hz
constexpr double rf_phase_deg = 60.0;                       // deg of RF filled
constexpr double bunch_length_t = (rf_phase_deg / 360.0) / f_rf;   // ~1.5504 ns
constexpr double I_mean = I_peak * (rf_phase_deg / 360.0);  // ~0.1667 A

constexpr double q_slice = I_peak * dt;                     // 1 pC per 1 ps slice
constexpr int N = (int)(q_slice / (e_chg * macro_fac));     // macroparticles per slice
constexpr int inject_steps = (int)(bunch_length_t / dt);    // 1550 slices

constexpr double flight_time = H / (vel_c * rel_beta0);
// Run long enough for the last-injected slice to traverse the full domain,
// with 10% margin since focusing and space charge perturb the transit time.
constexpr unsigned int timesteps =
    (unsigned int)(1.10 * flight_time / dt) + inject_steps;

#endif