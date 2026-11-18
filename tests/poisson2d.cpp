// 2D reduction of test_poisson.cpp for a z-uniform beam.
// For phi independent of z the 3D stencil's axial term vanishes and the
// Shortley-Weller equation reduces to the 2D one with gamma_2D = gamma_3D + 2.
// Same stencil, same red-black SOR, same Dirichlet wall, same E_r estimator.
//
// usage: ./poisson2d h_mm deposit
//   deposit = node   : rho = s at nodes with r <= a (exactly what test_poisson does)
//             count  : same nodes, rho rescaled so total charge = lambda
//             area   : rho = s * (fraction of the node's h x h cell inside r<a)
#include <cstdio>
#include <cmath>
#include <vector>
#include <cstring>
#include <cstdlib>
#include <omp.h>

constexpr double R = 0.03, a = 4.0e-3, PI = 3.14159265358979323846;
constexpr double permt = 8.85418782e-12, vel_c = 299792458.0, beta0 = 0.41268618;

int main(int argc, char** argv) {
    double h = atof(argv[1]) * 1e-3;
    const char* dep = argv[2];
    int N = (int)lround(2*R/h) + 1;
    auto X = [&](int i){ return -R + i*h; };
    auto inside = [&](double x,double y){ return std::sqrt(x*x+y*y) < R; };
    auto af=[&](double x,double y){ if((x+h)*(x+h)+y*y>R*R){double d=std::sqrt(R*R-y*y)-x;return d>0?d/h:0.0;} return 1.0; };
    auto ab=[&](double x,double y){ if((x-h)*(x-h)+y*y>R*R){double d=x+std::sqrt(R*R-y*y);return d>0?d/h:0.0;} return 1.0; };
    auto bf=[&](double x,double y){ if(x*x+(y+h)*(y+h)>R*R){double d=std::sqrt(R*R-x*x)-y;return d>0?d/h:0.0;} return 1.0; };
    auto bb=[&](double x,double y){ if(x*x+(y-h)*(y-h)>R*R){double d=y+std::sqrt(R*R-x*x);return d>0?d/h:0.0;} return 1.0; };

    size_t n2=(size_t)N*N;
    std::vector<double> alx(n2),bex(n2),aly(n2),bey(n2),gam(n2);
    std::vector<char> in(n2),xp(n2),xm(n2),yp(n2),ym(n2);
    for(int i=0;i<N;++i) for(int j=0;j<N;++j){
        size_t q=(size_t)i*N+j; double x=X(i),y=X(j);
        in[q]=inside(x,y); xp[q]=inside(x+h,y); xm[q]=inside(x-h,y); yp[q]=inside(x,y+h); ym[q]=inside(x,y-h);
        if(!in[q]) continue;
        double ax=af(x,y),px=ab(x,y),by=bf(x,y),qy=bb(x,y);
        alx[q]=2/(ax*(ax+px)); bex[q]=2/(px*(px+ax)); aly[q]=2/(by*(by+qy)); bey[q]=2/(qy*(qy+by));
        gam[q]=-(alx[q]+bex[q]+aly[q]+bey[q]);          // 2D: no axial pair
    }

    const double lambda = 1.0/(beta0*vel_c), s = lambda/(PI*a*a)/permt;
    std::vector<double> rho(n2,0.0), phi(n2,0.0);
    long nnode=0;
    for(int i=0;i<N;++i) for(int j=0;j<N;++j){
        double x=X(i),y=X(j); size_t q=(size_t)i*N+j;
        if(!strcmp(dep,"cic")){
            // node density = (1/h^2) * integral of chi_disc * tent(x) * tent(y),
            // i.e. the infinite-particle limit of the CIC deposition used by the code
            if(std::sqrt(x*x+y*y) > a + 1.5*h) { rho[q]=0; continue; }
            int M=48; double acc=0;
            for(int u=0;u<2*M;++u) for(int v=0;v<2*M;++v){
                double tu=(u+0.5)/M-1.0, tv=(v+0.5)/M-1.0;       // in [-1,1]
                double xs=x+tu*h, ys=y+tv*h;
                if(xs*xs+ys*ys<a*a) acc+=(1-std::fabs(tu))*(1-std::fabs(tv));
            }
            rho[q]=s*acc/(M*M);
        } else if(!strcmp(dep,"area")){
            // fraction of the cell [x-h/2,x+h/2]x[y-h/2,y+h/2] inside r<a, 40x40 subsamples
            int M=40, c=0;
            for(int u=0;u<M;++u) for(int v=0;v<M;++v){
                double xs=x+(u+0.5)/M*h-h/2, ys=y+(v+0.5)/M*h-h/2;
                if(xs*xs+ys*ys<a*a) ++c;
            }
            rho[q]=s*(double)c/(M*M);
        } else if(std::sqrt(x*x+y*y)<=a){ rho[q]=s; ++nnode; }
    }
    double Q=0; for(double v:rho) Q+=v*h*h;          // (rho/eps0) integrated = lambda/eps0 if exact
    if(!strcmp(dep,"count")||!strcmp(dep,"cic")){ double f=(lambda/permt)/Q; for(double&v:rho) v*=f; Q*=f; }

    double rj=std::cos(PI/(N-1)), w=2/(1+std::sqrt(1-rj*rj));
    double tol = s*h*h*1e-10;
    int it=0; double res=1;
    for(it=0; it<200000; ++it){
        for(int col=0;col<2;++col){
            #pragma omp parallel for schedule(static)
            for(int i=1;i<N-1;++i) for(int j=1;j<N-1;++j){
                if(((i+j)&1)!=col) continue; size_t q=(size_t)i*N+j; if(!in[q]) continue;
                double uA=xp[q]?phi[q+N]:0, uP=xm[q]?phi[q-N]:0, uB=yp[q]?phi[q+1]:0, uQ=ym[q]?phi[q-1]:0;
                double gs=-(alx[q]*uA+bex[q]*uP+aly[q]*uB+bey[q]*uQ - h*h*rho[q])/gam[q];
                phi[q]+=w*(gs-phi[q]);
            }
        }
        if(it%50==49){
            double m=0;
            #pragma omp parallel for reduction(max:m)
            for(int i=1;i<N-1;++i) for(int j=1;j<N-1;++j){ size_t q=(size_t)i*N+j; if(!in[q]) continue;
                double uA=xp[q]?phi[q+N]:0, uP=xm[q]?phi[q-N]:0, uB=yp[q]?phi[q+1]:0, uQ=ym[q]?phi[q-1]:0;
                double r=std::fabs(alx[q]*uA+bex[q]*uP+aly[q]*uB+bey[q]*uQ+gam[q]*phi[q]-h*h*rho[q]); if(r>m)m=r; }
            res=m; if(res<tol){ ++it; break; }
        }
    }
    int c=(N-1)/2;
    double phi0=phi[(size_t)c*N+c];
    double phi0_an = -(lambda/(4*PI*permt))*(1+2*std::log(R/a));
    printf("h=%.4f mm  N=%d  deposit=%s  charge/lambda=%.5f  sweeps=%d\n", h*1e3, N, dep, Q/(lambda/permt), it);
    printf("  phi(0) = %.3f V   analytic %.3f V   ratio %.5f\n", phi0, phi0_an, phi0/phi0_an);
    double emax=0;
    for(int i=0;i<N;++i) for(int j=0;j<N;++j){ size_t q=(size_t)i*N+j; if(!in[q]) continue;
        double rr=std::sqrt(X(i)*X(i)+X(j)*X(j));
        double pa=(rr<=a)? -s*(a*a-rr*rr)/4 - s*a*a*std::log(R/a)/2 : -s*a*a*std::log(R/rr)/2;
        emax=std::fmax(emax,std::fabs(phi[q]-pa)); }
    printf("  max|phi-phi_an|/|phi_an(0)| over the plane = %.3e\n", emax/std::fabs(phi0_an));
    printf("  r(mm)   |E_r|/analytic\n");
    for(double rmm : {1.0,2.0,4.0,6.0,10.0,15.0,20.0}){
        int i=(int)lround((rmm*1e-3+R)/h);
        double Ex=-(phi[(size_t)(i+1)*N+c]-phi[(size_t)(i-1)*N+c])/(2*h);
        double r=rmm*1e-3, an=(r<=a)? s*r/2 : s*a*a/(2*r);
        printf("  %5.1f   %.5f\n", rmm, std::fabs(Ex)/an);
    }
    return 0;
}
