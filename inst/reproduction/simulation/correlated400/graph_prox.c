/* Fused float32 operators for the lifted graph projection. Each input and
   output has row-major storage. Compiler contraction is disabled so that
   the multiply, subtract and add operations retain the NumPy ordering. */
#include <math.h>
#include <stddef.h>

#if defined(_WIN32)
#define API __declspec(dllexport)
#else
#define API
#endif

API void reflect_graph(int n, const float *restrict point,
        const float *restrict thresh, const float *restrict width,
        float *restrict reflection, float *restrict soft,
        float *restrict clipped) {
    const size_t n2=(size_t)n*n;
    const float *x=point, *z=point+n2;
    float *rx=reflection, *rz=reflection+n2;
    /* One tile from each side of the diagonal stays in L1/L2. */
    for (int ib=0; ib<n; ib+=32) {
        int im=ib+32<n?ib+32:n;
        for (int jb=0; jb<n; jb+=32) {
            int jm=jb+32<n?jb+32:n;
            for (int i=ib;i<im;i++) for(int j=jb;j<jm;j++) {
                size_t k=(size_t)i*n+j, kt=(size_t)j*n+i;
                float sx=.5f*(x[k]+x[kt]);
                float sz=.5f*(z[k]+z[kt]);
                float magnitude=fabsf(sx)-thresh[k], w=width[k];
                float sk=copysignf(magnitude>0.f?magnitude:0.f,sx);
                float spill=sz-(sz>w?w:(sz< -w?-w:sz));
                float ck=z[k]-spill;
                soft[k]=sk; clipped[k]=ck;
                rx[k]=2.f*sk-x[k]; rz[k]=2.f*ck-z[k];
            }
        }
    }
}

API void spectral_graph(int count, float *restrict x, float *restrict z,
        const float *restrict eig,const float *restrict inv,const float *restrict offset) {
    for (int k=0;k<count;k++) {
        float t=z[k]+offset[k], rx=x[k], e=eig[k];
        float xhat=(rx+e*t)*inv[k];
        x[k]=e*(t-e*rx)*inv[k];
        z[k]=e*xhat;
    }
}

API void finish_graph(int count,const float *restrict point,
        const float *restrict soft,const float *restrict clipped,
        const float *restrict rhs,const float *restrict projection,
        float *restrict residual) {
    for (int k=0;k<count;k++) {
        residual[k]=(soft[k]-point[k])+projection[k];
        residual[count+k]=(projection[count+k]-rhs[k])-clipped[k];
    }
}
