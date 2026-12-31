/* Symmetric max-norm PSD ADMM step. Arrays use Fortran column order. */
#include <math.h>
#include <stddef.h>

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

/* Project R onto its entrywise l1 ball by solving sum(|R|-t)_+=radius.
   The lower triangle carries weight two off diagonal, one on diagonal.
   Newton steps on this piecewise-linear convex function converge from
   below in finitely many active-set changes (up to floating point error). */
API int step(int n, double *P, const double *B, double *Y, double *U,
             double *M, double *cache, double radius, double *threshold,
             int check, double *report)
{
    size_t k=0;
    for(int j=0; j<n; ++j) {
        for(int i=j; i<n; ++i) {
            size_t a=(size_t)j*n+i;
            cache[k++]=P[a]+U[a]-B[a];
        }
    }
    double t=*threshold;
    for(int iter=0; iter<80; ++iter) {
        size_t count=0, pos=0;
        double excess=0;
        for(int j=0; j<n; ++j) {
            double v=fabs(cache[pos++])-t;
            if(v>0) {excess+=v; ++count;}
            for(int i=j+1;i<n;++i) {
                v=fabs(cache[pos++])-t;
                if(v>0) {excess+=2*v; count+=2;}
            }
        }
        if(t==0 && excess<=radius) break;
        if(!count) {t=0; continue;}
        double nt=fmax(0.,t+(excess-radius)/count);
        if(fabs(nt-t)<=4e-16*(1+fabs(t))) {t=nt;break;}
        t=nt;
        if(iter==79) return 0;
    }
    *threshold=t;
    k=0;
    double primal=0,res=0,rp=0,rd=0;
    for(int j=0; j<n; ++j) {
        for(int i=j; i<n; ++i) {
            size_t a=(size_t)j*n+i;
            double r=cache[k++],old=Y[a];
            double y=B[a]+r-copysign(fmax(fabs(r)-t,0.),r);
            double dy=P[a]-y;
            double u=U[a]+dy;
            Y[a]=y; U[a]=u; M[a]=y-u;
            if(check) {
                double mult=(i==j)?1.:2.;
                primal=fmax(primal,fabs(P[a]-B[a]));
                res=fmax(res,fabs(dy));
                rp+=mult*dy*dy;
                rd+=mult*(y-old)*(y-old);
            }
        }
    }
    if(check) {report[0]=primal;report[1]=res;report[2]=sqrt(rp);report[3]=sqrt(rd);}
    return 1;
}

API void rescale(int n, double ratio, const double *Y, double *U, double *M)
{
    for(int j=0; j<n; ++j) {
        for(int i=j; i<n; ++i) {
            size_t a=(size_t)j*n+i;
            U[a]*=ratio;
            M[a]=Y[a]-U[a];
        }
    }
}
