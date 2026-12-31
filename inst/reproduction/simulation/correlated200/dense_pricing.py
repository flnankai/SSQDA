"""Dense interior-point restricted LPs with unrestricted Dantzig pricing."""
from time import perf_counter
import numpy as np
from scipy import linalg
from fast_dantzig import _Master,envelope_result
from pixel_seed_master import _operator
from solver import symmetric_dtrace_seed


def _step(s,ds):
    bad=ds<0
    return min(1.,float(np.min(-s[bad]/ds[bad]))) if np.any(bad) else 1.


def _ipm(A,c,l,u,x,deadline,verbose=False):
    n=len(c); m=len(l)
    # G=[-I;-A;A], G x + s = [0;-l;u].
    def times(v):
        a=A@v
        return np.r_[-v,-a,a]
    def trans(v):
        return -v[:n]+A.T@(v[n+m:]-v[n:n+m])
    rhs=np.r_[np.zeros(n),-l,u]
    floor=.01
    s=np.maximum(rhs-times(x),floor)
    z=np.ones(n+2*m)
    for it in range(105):
        if perf_counter()>deadline:break
        rp=times(x)+s-rhs; rd=c+trans(z); mu=s@z/len(z)
        primal=c@x; dual=-rhs@z
        if verbose and it%10==0:print('ipm',it,mu,primal,dual,flush=True)
        if max(abs(rp).max(),abs(rd).max())<1e-8 and abs(primal-dual)<1e-9*max(1.,abs(primal)):
            break
        d=z/s
        B=np.asfortranarray(A*np.sqrt(d[n:n+m]+d[n+m:])[:,None])
        H=linalg.blas.dsyrk(1.,B,trans=1,lower=1)
        H.flat[::n+1]+=d[:n]
        scale=np.sqrt(np.diag(H))
        H/=scale[:,None];H/=scale[None,:]
        try:factor=linalg.cho_factor(H,lower=True,check_finite=False)
        except linalg.LinAlgError:
            H.flat[::n+1]+=2e-13
            try:factor=linalg.cho_factor(H,lower=True,check_finite=False)
            except linalg.LinAlgError:break
        def direction(rc):
            zz=(rc+z*rp)/s
            dx=linalg.cho_solve(factor,(-rd-trans(zz))/scale,check_finite=False)/scale
            gx=times(dx)
            return dx,-rp-gx,zz+d*gx
        _,dsa,dza=direction(-s*z)
        ap=_step(s,dsa);ad=_step(z,dza)
        mua=(s+ap*dsa)@(z+ad*dza)/len(s)
        sigma=np.clip(mua/mu,0.,1.)**3
        dx,ds,dz=direction(sigma*mu-s*z-dsa*dza)
        ap=min(1.,.995*_step(s,ds));ad=min(1.,.995*_step(z,dz))
        if not np.isfinite(dx).all() or min(ap,ad)<1e-12:break
        x=x+ap*dx;s=s+ap*ds;z=z+ad*dz
    return x,z[n+m:]-z[n:n+m]


def solve(a,b,lam,*,tol=1e-6,warm=None,dual_warm=None,seconds=180.,verbose=False):
    start=perf_counter()
    m=_Master(a,b); i,j=m.i,m.j; weight=m.weight
    seed,_=symmetric_dtrace_seed(a,b,lam*(1.-2e-5),initial=warm,max_iter=1500,kkt_tolerance=1e-7)
    xv=seed[i,j]
    cols=np.flatnonzero(abs(xv)>1e-9)
    if not len(cols):return None
    signs=np.sign(xv[cols]); rows=cols.copy();x=abs(xv[cols])
    for outer in range(40):
        if perf_counter()>start+seconds or len(cols)>3800 or len(cols)*len(rows)>14_000_000:return None
        if verbose:print('master',outer,len(rows),len(cols),round(perf_counter()-start,2),flush=True)
        A=np.empty((len(rows),len(cols)))
        for k in range(0,len(rows),96):
            A[k:k+96]=m.block(rows[k:k+96],cols)*signs
        l=m.bvec[rows]-lam;u=m.bvec[rows]+lam
        x,dy=_ipm(A,weight[cols],l,u,x,start+seconds,verbose)
        xx=np.zeros_like(a); yy=np.zeros_like(a)
        coeff=np.zeros(len(i))
        np.add.at(coeff,cols,x*signs)
        xx[i,j]=xx[j,i]=coeff
        yy[i[rows],j[rows]]=yy[j[rows],i[rows]]=dy/weight[rows]
        result=envelope_result(a,b,lam,xx,yy,tol,start,"dense_restricted_IPM",outer+1)
        if result is not None:return result
        price=_operator(yy,a,b)[i,j]
        residual=abs((_operator(xx,a,b)-(a-b))[i,j])-lam
        if verbose:print('price',residual.max(),abs(price).max(),np.sum(abs(xx)),flush=True)
        if residual.max()<.006*max(1.,m.lzero) and abs(price).max()<1.65:
            from newton_dantzig import reduced_face
            fit=reduced_face(a,b,lam,xx,yy,fraction=.84)
            if fit is not None:
                out=envelope_result(a,b,lam,*fit,tol,start,"dense_IPM_profiled_face",outer+1)
                if out is not None:return out
        residual[rows]=-np.inf
        reduced=abs(price)-1.
        sg=-np.sign(price)
        reduced[cols[sg[cols]==signs]]=-np.inf
        def pick(v,eps):
            idx=np.flatnonzero(v>eps)
            return idx[np.argsort(-v[idx])[:max(120,len(rows)//3)]]
        rr=pick(residual,2e-9*max(1.,m.lzero)); cc=pick(reduced,2e-8)
        if not len(rr) and not len(cc):return None
        rows=np.r_[rows,rr];cols=np.r_[cols,cc]
        signs=np.r_[signs,sg[cc]]
        x=np.r_[np.maximum(x,0.),np.zeros(len(cc))]
    return None
