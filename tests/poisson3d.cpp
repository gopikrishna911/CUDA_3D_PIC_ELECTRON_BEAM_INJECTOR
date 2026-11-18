// 3D Shortley-Weller + red-black SOR, the paper's geometry (R = 30 mm, H = 402 mm).
// Transverse stencil geometry tabulated once (as in the production code).
// Fixes the Neumann case of test_poisson.cpp, whose end planes were never updated
// because inside() rejects z = +-H/2.
//
// usage: ./poisson3d h_mm z0_mm z1_mm zbc(D|N) deposit(node|cic)
#include <cstdio>
#include <cmath>
#include <vector>
#include <cstring>
#include <cstdlib>
#include <omp.h>
constexpr double R=0.03, H=0.402, a=4.0e-3, PI=3.14159265358979323846;
constexpr double permt=8.85418782e-12, vel_c=299792458.0, beta0=0.41268618;

int main(int argc,char**argv){
    double h=atof(argv[1])*1e-3, z0=atof(argv[2])*1e-3, z1=atof(argv[3])*1e-3;
    bool neu = argv[4][0]=='N'; const char* dep=argv[5];
    int N=(int)lround(2*R/h)+1, Nz=(int)lround(H/h)+1;
    double hz=H/(Nz-1);
    auto X=[&](int i){return -R+i*h;}; auto Z=[&](int k){return -H/2+k*hz;};
    auto ins=[&](double x,double y){return std::sqrt(x*x+y*y)<R;};
    auto af=[&](double x,double y){ if((x+h)*(x+h)+y*y>R*R){double d=std::sqrt(R*R-y*y)-x;return d>0?d/h:0.0;} return 1.0; };
    auto ab=[&](double x,double y){ if((x-h)*(x-h)+y*y>R*R){double d=x+std::sqrt(R*R-y*y);return d>0?d/h:0.0;} return 1.0; };
    auto bf=[&](double x,double y){ if(x*x+(y+h)*(y+h)>R*R){double d=std::sqrt(R*R-x*x)-y;return d>0?d/h:0.0;} return 1.0; };
    auto bb=[&](double x,double y){ if(x*x+(y-h)*(y-h)>R*R){double d=y+std::sqrt(R*R-x*x);return d>0?d/h:0.0;} return 1.0; };
    size_t n2=(size_t)N*N, n3=n2*Nz;
    std::vector<double> alx(n2),bex(n2),aly(n2),bey(n2),gam(n2),tr(n2,0.0);
    std::vector<char> in(n2),xp(n2),xm(n2),yp(n2),ym(n2);
    const double lambda=1.0/(beta0*vel_c), s=lambda/(PI*a*a)/permt;
    for(int i=0;i<N;++i)for(int j=0;j<N;++j){ size_t q=(size_t)i*N+j; double x=X(i),y=X(j);
        in[q]=ins(x,y); xp[q]=ins(x+h,y); xm[q]=ins(x-h,y); yp[q]=ins(x,y+h); ym[q]=ins(x,y-h);
        if(in[q]){ double ax=af(x,y),px=ab(x,y),by=bf(x,y),qy=bb(x,y);
            alx[q]=2/(ax*(ax+px)); bex[q]=2/(px*(px+ax)); aly[q]=2/(by*(by+qy)); bey[q]=2/(qy*(qy+by));
            gam[q]=-(alx[q]+bex[q]+aly[q]+bey[q]+2.0*(h*h)/(hz*hz)*((getenv("QS")&&atoi(getenv("QS")))?1.0/(((50e3+510.99895e3)/510.99895e3)*((50e3+510.99895e3)/510.99895e3)):1.0)); }
        // transverse deposit profile (same for every z inside the beam)
        if(!strcmp(dep,"cic")){ if(std::sqrt(x*x+y*y)<=a+1.5*h){ int M=48; double acc=0;
            for(int u=0;u<2*M;++u)for(int v=0;v<2*M;++v){ double tu=(u+0.5)/M-1, tv=(v+0.5)/M-1;
                double xs=x+tu*h, ys=y+tv*h; if(xs*xs+ys*ys<a*a) acc+=(1-std::fabs(tu))*(1-std::fabs(tv)); }
            tr[q]=s*acc/(M*M);} }
        else if(std::sqrt(x*x+y*y)<=a) tr[q]=s;
    }
    if(!strcmp(dep,"cic")){ double Q=0; for(double v:tr) Q+=v*h*h; double f=(lambda/permt)/Q; for(double&v:tr) v*=f; }
    std::vector<double> phi(n3,0.0), lz(Nz,0.0);
    for(int k=0;k<Nz;++k){ double z=Z(k); lz[k]=(z>=z0-1e-12 && z<=z1+1e-12)?1.0:0.0; }
    const double g0=(50e3+510.99895e3)/510.99895e3;
    const bool qs = getenv("QS") && atoi(getenv("QS"));
    const double czs = qs ? 1.0/(g0*g0) : 1.0;            // axial operator factor
    const double cz=(h*h)/(hz*hz)*czs;
    int k_lo=neu?0:1, k_hi=neu?Nz-1:Nz-2;
    double rj=(2*std::cos(PI/(N-1))+std::cos(PI/(Nz-1)))/3, w=2/(1+std::sqrt(1-rj*rj));
    auto upd=[&](int i,int j,int k,bool apply,double& resid){
        size_t q=(size_t)i*N+j, b=q*Nz;
        double uA=xp[q]?phi[b+(size_t)N*Nz+k]:0, uP=xm[q]?phi[b-(size_t)N*Nz+k]:0;
        double uB=yp[q]?phi[b+Nz+k]:0, uQ=ym[q]?phi[b-Nz+k]:0;
        double uC = (k==Nz-1) ? phi[b+k-1] : phi[b+k+1];      // Neumann ghost = mirror
        double uR = (k==0)    ? phi[b+k+1] : phi[b+k-1];
        double rhs=h*h*tr[q]*lz[k];
        double L=alx[q]*uA+bex[q]*uP+aly[q]*uB+bey[q]*uQ+cz*(uC+uR);
        if(apply){ double gs=-(L-rhs)/gam[q]; phi[b+k]+=w*(gs-phi[b+k]); }
        else resid=std::fabs(L+gam[q]*phi[b+k]-rhs);
    };
    double tol=s*h*h*1e-9; int it=0; double res=1;
    for(it=0;it<100000;++it){
        for(int col=0;col<2;++col){
            #pragma omp parallel for collapse(2) schedule(static)
            for(int i=1;i<N-1;++i)for(int j=1;j<N-1;++j){ if(!in[(size_t)i*N+j]) continue;
                for(int k=k_lo;k<=k_hi;++k){ if(((i+j+k)&1)!=col) continue; double d; upd(i,j,k,true,d);} }
        }
        if(it%25==24){ double m=0;
            #pragma omp parallel for collapse(2) reduction(max:m)
            for(int i=1;i<N-1;++i)for(int j=1;j<N-1;++j){ if(!in[(size_t)i*N+j]) continue;
                for(int k=k_lo;k<=k_hi;++k){ double r; upd(i,j,k,false,r); if(r>m)m=r; } }
            res=m; if(res<tol){++it;break;} }
    }
    int c=(N-1)/2, kc=(int)lround((0.5*(z0+z1)+H/2)/hz);
    auto P=[&](int i,int j,int k){return phi[((size_t)i*N+j)*Nz+k];};
    printf("h=%.3f mm  grid %dx%dx%d  ends=%s  deposit=%s  beam z=[%.1f,%.1f] mm  sweeps=%d\n",
           h*1e3,N,N,Nz,neu?"Neumann":"Dirichlet",dep,z0*1e3,z1*1e3,it);
    printf("  phi(0) at beam centre = %.4f V\n", P(c,c,kc));
    if(argc>6){   // same CSV layout as test_poisson.cpp, for figure 3
        FILE* fp=fopen(argv[6],"w");
        fprintf(fp,"r_mm,dir,phi_num,phi_ana,Er_num,Er_ana\n");
        const char* dn[4]={"y=0","x=0","x=y","x=-y"}; const int di[4][2]={{1,0},{0,1},{1,1},{1,-1}};
        int nmax=(int)lround(24e-3/h);
        for(int d=0;d<4;++d){ double nrm=(di[d][0]&&di[d][1])?std::sqrt(2.0):1.0;
            for(int n=-nmax;n<=nmax;++n){ int i=c+n*di[d][0], jj=c+n*di[d][1];
                if(i<1||i>=N-1||jj<1||jj>=N-1) continue;
                double rr=std::fabs((double)n)*h*nrm, ph=P(i,jj,kc);
                double Ex=-(P(i+di[d][0],jj+di[d][1],kc)-P(i-di[d][0],jj-di[d][1],kc))/(2*h*nrm);
                double pa=(rr<=a)? -s*(a*a-rr*rr)/4 - s*a*a*std::log(R/a)/2 : -s*a*a*std::log(R/rr)/2;
                double Ea=(rr<=a)? s*rr/2 : s*a*a/(2*std::fmax(rr,1e-12));
                fprintf(fp,"%.4f,%s,%.6e,%.6e,%.6e,%.6e\n",rr*1e3,dn[d],ph,pa,(n<0?-Ex:Ex),Ea); } }
        fclose(fp); printf("  wrote %s\n",argv[6]); }
    if(getenv("EZDUMP")){ FILE* fz=fopen(getenv("EZDUMP"),"w"); fprintf(fz,"z_mm,Ez_axis,phi_axis\n");
        for(int k=1;k<Nz-1;++k){ double ez=-czs*(P(c,c,k+1)-P(c,c,k-1))/(2*hz); fprintf(fz,"%.3f,%.6e,%.6e\n",Z(k)*1e3,ez,P(c,c,k)); }
        fclose(fz); }
    printf("  r(mm)  E_r/E_r(long beam analytic)\n");
    for(double rmm:{1.0,2.0,4.0,6.0,10.0,15.0,20.0}){ int i=(int)lround((rmm*1e-3+R)/h);
        double Ex=-(P(i+1,c,kc)-P(i-1,c,kc))/(2*h); double r=rmm*1e-3, an=(r<=a)?s*r/2:s*a*a/(2*r);
        printf("  %5.1f  %.5f\n",rmm,std::fabs(Ex)/an); }
    return 0;
}
