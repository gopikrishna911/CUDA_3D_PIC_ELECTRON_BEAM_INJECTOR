// Isolates the field solver from the rest of the code.
// Fills rho analytically for a uniform cylindrical beam (no particles, no CIC),
// solves with the same Shortley-Weller stencil and red-black SOR as the kernel,
// and compares E_r against the exact result for a long beam in a grounded pipe:
//     E_r = lambda*r/(2 pi eps0 a^2)   r < a
//     E_r = lambda/(2 pi eps0 r)       a < r < R
// Run with different z-boundary conditions and beam placements to see which
// combination reproduces the analytic field.
//
//   g++ -O2 -std=c++17 test_poisson.cpp -o test_poisson && ./test_poisson

#include <cstdio>
#include <cmath>
#include <vector>
#include <cstring>

constexpr double H = 0.402, R = 0.03;
constexpr int N_x = 61, N_y = 61, N_z = 403;
constexpr double PI = 3.14159265358979;
constexpr double dx = 2.0 * R / (N_x - 1);
constexpr double dy = 2.0 * R / (N_y - 1);
constexpr double dz = H / (N_z - 1);
constexpr double permt = 8.85418782e-12;
constexpr double vel_c = 299792458.0, beta0 = 0.41268618;
constexpr double a_beam = 4.0e-3, I_peak = 1.0;

#define IDX(i,j,k) ((size_t)(i) * N_y * N_z + (size_t)(j) * N_z + (k))

static inline bool inside(double x, double y, double z) {
    return (sqrt(x*x + y*y) < R) && (z > -H/2) && (z < H/2);
}
static inline double a_fwd(double x,double y){ if((x+dx)*(x+dx)+y*y>R*R){double b=sqrt(R*R-y*y),d=b-x;return d>0?d/dx:0.0;} return 1.0; }
static inline double a_bwd(double x,double y){ if((x-dx)*(x-dx)+y*y>R*R){double b=-sqrt(R*R-y*y),d=x-b;return d>0?d/dx:0.0;} return 1.0; }
static inline double b_fwd(double x,double y){ if(x*x+(y+dy)*(y+dy)>R*R){double b=sqrt(R*R-x*x),d=b-y;return d>0?d/dy:0.0;} return 1.0; }
static inline double b_bwd(double x,double y){ if(x*x+(y-dy)*(y-dy)>R*R){double b=-sqrt(R*R-x*x),d=y-b;return d>0?d/dy:0.0;} return 1.0; }

enum ZBC { DIRICHLET, NEUMANN };

// One red-black SOR sweep. zbc selects the treatment of the k=0 / k=N_z-1 planes.
static void sweep(std::vector<double>& phi, const std::vector<double>& rho,
                  double omega, int color, ZBC zbc)
{
    int k_lo = (zbc == DIRICHLET) ? 1 : 0;
    int k_hi = (zbc == DIRICHLET) ? N_z - 2 : N_z - 1;
    for (int i = 1; i < N_x - 1; ++i)
    for (int j = 1; j < N_y - 1; ++j)
    for (int k = k_lo; k <= k_hi; ++k) {
        if (((i + j + k) & 1) != color) continue;
        double x = -R + i*dx, y = -R + j*dy, z = -0.5*H + k*dz;
        if (!inside(x, y, z)) continue;

        double ax=a_fwd(x,y), px=a_bwd(x,y), by=b_fwd(x,y), qy=b_bwd(x,y);
        double alx=2.0/(ax*(ax+px)), bex=2.0/(px*(px+ax));
        double aly=2.0/(by*(by+qy)), bey=2.0/(qy*(qy+by));
        double gam=-2.0*(ax*px*by*qy+ax*px+by*qy)/(ax*by*px*qy);

        double uA = inside(x+dx,y,z) ? phi[IDX(i+1,j,k)] : 0.0;
        double uP = inside(x-dx,y,z) ? phi[IDX(i-1,j,k)] : 0.0;
        double uB = inside(x,y+dy,z) ? phi[IDX(i,j+1,k)] : 0.0;
        double uQ = inside(x,y-dy,z) ? phi[IDX(i,j-1,k)] : 0.0;

        double uC, uRr;
        if (k == N_z-1)      uC = phi[IDX(i,j,k-1)];   // Neumann: mirror the interior
        else                 uC = phi[IDX(i,j,k+1)];
        if (k == 0)          uRr = phi[IDX(i,j,k+1)];  // Neumann: mirror the interior
        else                 uRr = phi[IDX(i,j,k-1)];

        double rhs = dx*dx*rho[IDX(i,j,k)];
        double gs = -(alx*uA + bex*uP + aly*uB + bey*uQ + uC + uRr - rhs)/gam;
        phi[IDX(i,j,k)] += omega*(gs - phi[IDX(i,j,k)]);
    }
}

static double residual(const std::vector<double>& phi, const std::vector<double>& rho, ZBC zbc)
{
    int k_lo=(zbc==DIRICHLET)?1:0, k_hi=(zbc==DIRICHLET)?N_z-2:N_z-1;
    double m=0.0;
    for (int i=1;i<N_x-1;++i) for(int j=1;j<N_y-1;++j) for(int k=k_lo;k<=k_hi;++k){
        double x=-R+i*dx,y=-R+j*dy,z=-0.5*H+k*dz;
        if(!inside(x,y,z)) continue;
        double ax=a_fwd(x,y),px=a_bwd(x,y),by=b_fwd(x,y),qy=b_bwd(x,y);
        double alx=2.0/(ax*(ax+px)),bex=2.0/(px*(px+ax));
        double aly=2.0/(by*(by+qy)),bey=2.0/(qy*(qy+by));
        double gam=-2.0*(ax*px*by*qy+ax*px+by*qy)/(ax*by*px*qy);
        double uA=inside(x+dx,y,z)?phi[IDX(i+1,j,k)]:0.0, uP=inside(x-dx,y,z)?phi[IDX(i-1,j,k)]:0.0;
        double uB=inside(x,y+dy,z)?phi[IDX(i,j+1,k)]:0.0, uQ=inside(x,y-dy,z)?phi[IDX(i,j-1,k)]:0.0;
        double uC=(k==N_z-1)?phi[IDX(i,j,k-1)]:phi[IDX(i,j,k+1)];
        double uRr=(k==0)?phi[IDX(i,j,k+1)]:phi[IDX(i,j,k-1)];
        double r=fabs(alx*uA+bex*uP+aly*uB+bey*uQ+uC+uRr+gam*phi[IDX(i,j,k)]-dx*dx*rho[IDX(i,j,k)]);
        if(r>m) m=r;
    }
    return m;
}

int main()
{
    const double lambda = I_peak / (beta0 * vel_c);          // C/m
    const double rho_phys = lambda / (PI * a_beam * a_beam);  // C/m^3
    const double s = rho_phys / permt;                        // V/m^2
    printf("lambda = %.4e C/m,  rho = %.4e C/m^3,  rho/eps0 = %.4e V/m^2\n", lambda, rho_phys, s);
    printf("analytic E_r(a=4mm) = %.4e V/m\n\n", s * a_beam / 2.0);

    double rj=(cos(PI/(N_x-1))+cos(PI/(N_y-1))+cos(PI/(N_z-1)))/3.0;
    double omega=2.0/(1.0+sqrt(1.0-rj*rj));

    struct Case { const char* name; double z0, z1; ZBC zbc; };
    Case cases[] = {
        {"long beam, centred, DIRICHLET ends", -0.15,  0.15, DIRICHLET},
        {"long beam, centred, NEUMANN   ends", -0.15,  0.15, NEUMANN  },
        {"short bunch AT entrance, DIRICHLET", -0.201,-0.1886, DIRICHLET},
        {"short bunch AT entrance, NEUMANN  ", -0.201,-0.1886, NEUMANN  },
        {"short bunch 20mm in,     DIRICHLET", -0.181,-0.1686, DIRICHLET},
        {"short bunch 20mm in,     NEUMANN  ", -0.181,-0.1686, NEUMANN  },
    };

    for (auto& c : cases) {
        std::vector<double> rho((size_t)N_x*N_y*N_z, 0.0), phi((size_t)N_x*N_y*N_z, 0.0);
        // fill rho analytically: uniform density inside r<a_beam and z in [z0,z1]
        for (int i=0;i<N_x;++i) for(int j=0;j<N_y;++j) for(int k=0;k<N_z;++k){
            double x=-R+i*dx,y=-R+j*dy,z=-0.5*H+k*dz;
            if (sqrt(x*x+y*y) <= a_beam && z >= c.z0 && z <= c.z1) rho[IDX(i,j,k)] = s;
        }
        int it=0; double res=0;
        for (it=0; it<4000; ++it) {
            sweep(phi,rho,omega,0,c.zbc); sweep(phi,rho,omega,1,c.zbc);
            if (it%20==19){ res=residual(phi,rho,c.zbc); if(res < s*dx*dx*1e-8) { it++; break; } }
        }
        // E_r along +x at the longitudinal centre of the beam
        int kc = (int)lround((0.5*(c.z0+c.z1) + 0.5*H)/dz);
        int j = (N_y-1)/2;

        // dump the first case for plotting: potential and radial field along
        // four directions, which also demonstrates the azimuthal symmetry the
        // Cartesian mesh must reproduce
        if (&c == &cases[0]) {
            FILE* fp = fopen("poisson_validation.csv", "w");
            fprintf(fp, "r_mm,dir,phi_num,phi_ana,Er_num,Er_ana\n");
            const char* dn[4] = {"y=0", "x=0", "x=y", "x=-y"};
            const int di[4][2] = {{1,0},{0,1},{1,1},{1,-1}};
            int ic = (N_x-1)/2, jc = (N_y-1)/2;
            for (int d = 0; d < 4; ++d) {
                double norm = (di[d][0] && di[d][1]) ? sqrt(2.0) : 1.0;
                for (int n = -24; n <= 24; ++n) {
                    int i = ic + n*di[d][0], jj = jc + n*di[d][1];
                    if (i < 1 || i >= N_x-1 || jj < 1 || jj >= N_y-1) continue;
                    double rr = fabs(n)*dx*norm;
                    double ph = phi[IDX(i,jj,kc)];
                    double Ex = -(phi[IDX(i+di[d][0],jj+di[d][1],kc)]
                                - phi[IDX(i-di[d][0],jj-di[d][1],kc)])/(2*dx*norm);
                    double pa = (rr <= a_beam)
                        ? -s*(a_beam*a_beam - rr*rr)/4.0
                          - s*a_beam*a_beam*log(R/a_beam)/2.0
                        : -s*a_beam*a_beam*log(R/rr)/2.0;
                    double Ea = (rr <= a_beam) ? s*rr/2.0
                                               : s*a_beam*a_beam/(2.0*fmax(rr,1e-12));
                    fprintf(fp, "%.4f,%s,%.6e,%.6e,%.6e,%.6e\n",
                            rr*1e3, dn[d], ph, pa, (n<0?-Ex:Ex), Ea);
                }
            }
            fclose(fp);
            printf("      wrote poisson_validation.csv\n");
        }
        printf("%s   (%d sweeps, res %.2e)\n", c.name, it, res);
        printf("      r(mm)      E_r numeric      E_r analytic    ratio\n");
        for (double rmm : {1.0,2.0,4.0,6.0,10.0,15.0,20.0}) {
            int i = (int)lround((rmm*1e-3 + R)/dx);
            int im = i-1, ip = i+1;
            double Ex = -(phi[IDX(ip,j,kc)] - phi[IDX(im,j,kc)])/(2*dx);
            double r = rmm*1e-3;
            double an = (r <= a_beam) ? s*r/2.0 : s*a_beam*a_beam/(2.0*r);
            printf("   %7.1f   %14.4e   %14.4e   %6.3f\n", rmm, Ex, an, Ex/an);
        }
        printf("      phi on axis at beam centre = %.4e V\n\n", phi[IDX((N_x-1)/2,j,kc)]);
    }
    return 0;
}
