"""Numerically solve the original symmetric Dantzig LP by lifted graph splitting."""
from collections import deque
from time import perf_counter
import hashlib

import numpy as np
from scipy import linalg

from fast_dantzig import envelope_result
from newton_dantzig import certificate
from large_face import priced_face


class FeasibleCorrection:
    """Construct an explicit full-space primal witness for complementary class kernels."""
    def __init__(self,a,b,*,singular_union=False):
        self.a,self.b=a,b
        if singular_union:
            val,vec=linalg.eigh(a+b,check_finite=False)
            keep=val>len(a)*np.finfo(float).eps*val[-1]
            whitening=(vec[:,keep]/np.sqrt(val[keep])).T
            whitened=whitening@a@whitening.T
        else:
            chol=linalg.cholesky(a+b,lower=True,check_finite=False)
            ia=linalg.solve_triangular(chol,a,lower=True,check_finite=False)
            whitened=linalg.solve_triangular(chol,ia.T,lower=True,check_finite=False).T
        ev,rot=linalg.eigh((whitened+whitened.T)/2,check_finite=False)
        self.inverse=(rot.T@whitening if singular_union else
                      linalg.solve_triangular(chol,rot,trans=1,lower=True,check_finite=False).T)
        values=np.clip(ev,0.,1.)
        coef=np.outer(values,1-values)
        coef=(coef+coef.T)/2
        self.reciprocal=np.divide(1.,coef,out=np.zeros_like(coef),where=coef>1e-11)
        spaces=[]
        for cov in (a,b):
            val,u=linalg.eigh(cov,check_finite=False)
            spaces.append(u[:,val<1e-12*val[-1]])
        ua,db,vh=linalg.svd(spaces[0].T@spaces[1],full_matrices=False,check_finite=False)
        if spaces[0].shape[1]!=spaces[1].shape[1] or (not singular_union and max(db,default=0.)>1-1e-7):
            raise ValueError("Expected equal-rank scatters with disjoint null spaces")
        self.u=spaces[0]@ua
        self.v=spaces[1]@vh.T
        self.d=np.outer(db,db)
        self.singular_union=singular_union
        if singular_union:
            self.d=np.minimum(self.d,1.)
            self.plus=.5/(1.+self.d)
            self.minus=np.divide(.5,1.-self.d,out=np.zeros_like(self.d),where=1.-self.d>1e-9)

    def component(self,y):
        u,v,d=self.u,self.v,self.d
        p,q=u.T@y@u,v.T@y@v
        if self.singular_union:
            total=self.plus*(p+q)
            difference=self.minus*(p-q)
            return u@(total+difference)@u.T+v@(total-difference)@v.T
        left=(p-d*q)/(1-d*d)
        return u@left@u.T+v@(q-d*left)@v.T

    def correct(self,x,lam,iterations=80):
        a,b=self.a,self.b
        raw=(a@x)@b
        target=(a-b)-(raw+raw.T)/2
        radius=lam*(1-1e-6)
        old=np.clip(target,-radius,radius)
        y=old
        tk=1.
        for it in range(iterations):
            new=np.clip(y+self.component(target-y),-radius,radius)
            if it%4==0:
                residual=new+self.component(target-new)
                if np.abs(residual).max()<lam*(1-1e-8):
                    h=self.inverse@(target-residual)@self.inverse.T
                    dx=self.inverse.T@(h*self.reciprocal)@self.inverse
                    full=x+(dx+dx.T)/2
                    prod=(a@full)@b
                    if np.max(abs((prod+prod.T)/2-(a-b)))<lam:
                        return full
            nt=(1+np.sqrt(1+4*tk*tk))/2
            y=new+(tk-1)/nt*(new-old)
            old,tk=new,nt
        return None


def solve(a, b, lam, *, tol=1e-6, seconds=200., warm=None, dual_warm=None,
          depth=6, stride=16, step=None, graph_scale=None, state=None, observe=None,
          dtype=np.float32, polish=None, native_step=True, max_iterations=None):
    start=perf_counter()
    weak=lam <= .051 * np.max(np.abs(a-b))
    if graph_scale is None:
        graph_scale=9. if weak else 1.
    if step is None:
        step=.5 if weak else .16
    v=(np.diag(a)*np.diag(b))**(-.25)
    weights=np.outer(v,v)
    aa,bb=a*weights,b*weights
    rhs=(a-b)*weights*graph_scale
    lower_width=lam*weights*graph_scale
    d1,u=linalg.eigh(aa,check_finite=False)
    d2,vv=linalg.eigh(bb,check_finite=False)
    # On the empirical range the graph projection has the usual spectral
    # denominator. Off that range its x component is the identity and its
    # image component is the fixed offset -rhs. Avoid dense null-space GEMMs
    # in the p=400 folds; every accepted primal/dual pair is still verified
    # using the two original, unrestricted scatter matrices below.
    kept1 = d1 > len(a)*np.finfo(float).eps*d1[-1]
    kept2 = d2 > len(b)*np.finfo(float).eps*d2[-1]
    reduced = len(a) >= 300 and max(kept1.sum(), kept2.sum()) < .65*len(a)
    if reduced:
        d1, u = d1[kept1], u[:, kept1]
        d2, vv = d2[kept2], vv[:, kept2]
    rhs_work = np.asarray(rhs,dtype=dtype)
    eig=np.outer(d1,d2)*graph_scale
    inverse=np.asarray(1/(1+eig**2),dtype=dtype)
    offset=np.asarray(u.T@rhs@vv,dtype=dtype)
    u=np.ascontiguousarray(u,dtype=dtype)
    vv=np.ascontiguousarray(vv,dtype=dtype)
    eig=np.asarray(eig,dtype=dtype)
    threshold=np.asarray(step*weights,dtype=dtype)
    lower_width=np.asarray(lower_width,dtype=dtype)
    x=np.zeros_like(a) if warm is None else warm/weights
    z=graph_scale*(aa@x@bb)-rhs
    if dual_warm is not None:
        dual=dual_warm/(weights*graph_scale)
        x-=step*graph_scale*(aa@dual@bb)
        z+=step*dual
    point=np.asarray(np.stack((x,z)),dtype=dtype)
    previous_iterations=0
    if state is not None:
        key=hashlib.sha256(np.ascontiguousarray(a).tobytes())
        key.update(np.ascontiguousarray(b).tobytes())
        key.update(np.array([lam,step,graph_scale],dtype="<f8").tobytes())
        if state.get("signature")!=key.hexdigest():
            state.clear()
            state["signature"]=key.hexdigest()
        if "point" in state:
            if state["point"].shape!=point.shape or not np.isfinite(state["point"]).all():
                raise ValueError("Invalid saved graph iterate")
            point=state["point"].astype(dtype,copy=True)
            previous_iterations=state["iterations"]
    kernel=None
    if native_step and reduced and dtype==np.float32:
        inputs=(u,vv,eig,inverse,offset,threshold,lower_width,rhs_work)
        if all(x.dtype==np.float32 and x.flags.c_contiguous and x.flags.aligned
               for x in (*inputs,point)):
            try:
                from correlated400.graph_kernel import GraphStep
                kernel=GraphStep(*inputs)
            except (ImportError,OSError,AttributeError):
                # The portable NumPy operators implement the same iteration.
                pass
    points,resids=deque(maxlen=depth),deque(maxlen=depth)
    previous_point=previous_residual=None
    previous_norm=np.inf
    it=0
    last_check=start
    last_polish=-np.inf
    last_lp=-np.inf
    correction=None
    while (perf_counter()-start < seconds or it==0) and (
            max_iterations is None or previous_iterations+it < max_iterations):
        it+=1
        x,z=point
        if kernel is not None:
            residual=kernel.evaluate(point)
            soft=kernel.soft
        else:
            sx=.5*(x+x.T)
            soft=np.sign(sx)*np.maximum(abs(sx)-threshold,0.)
            sz=.5*(z+z.T)
            spill=sz-np.clip(sz,-lower_width,lower_width)
            clipped=z-spill
            xref=u.T@(2*soft-x)@vv
            zref=u.T@(2*clipped-z)@vv
            xhat=(xref+eig*(zref+offset))*inverse
            if reduced:
                dx = soft-x + u@(eig*(zref+offset-eig*xref)*inverse)@vv.T
                dz = u@(eig*xhat)@vv.T-rhs_work-clipped
            else:
                dx=u@xhat@vv.T-soft
                dz=u@(eig*xhat-offset)@vv.T-clipped
            residual=np.stack((dx,dz))
        update=1.7*residual
        if depth and it%stride==0:
            norm=np.linalg.norm(residual)
            if norm > 1.4*previous_norm:
                points.clear()
                resids.clear()
            if previous_point is not None:
                points.append((point-previous_point).ravel())
                resids.append((residual-previous_residual).ravel())
            if len(resids)>=2:
                differences=np.array(resids)
                gram=np.asarray(differences@differences.T,dtype=np.float64)
                gram.flat[::len(gram)+1]+=1e-7*max(1e-15,np.trace(gram)/len(gram))
                alpha=linalg.solve(gram,differences@residual.ravel(),assume_a="pos",check_finite=False)
                change=alpha@(np.array(points)+1.7*differences)
                if np.linalg.norm(change)<8*stride*norm and np.sum(abs(alpha))<20:
                    update-=change.reshape(point.shape)
            previous_point=point
            previous_residual=residual.copy() if kernel is not None else residual
            previous_norm=norm
        point=point+update
        now=perf_counter()
        at_limit = max_iterations is not None and previous_iterations+it >= max_iterations
        if now-last_check<8 and now-start<seconds and not at_limit:
            continue
        last_check=now
        if kernel is not None:
            sz=.5*(z+z.T)
            spill=sz-np.clip(sz,-lower_width,lower_width)
        primal=soft*weights
        dual=spill*(graph_scale/step)*weights
        seen=certificate(primal,dual,a,b,lam)
        support=int(np.count_nonzero(np.triu(abs(primal)>1e-7)))
        active=int(np.count_nonzero(np.triu(abs(dual)>1e-7)))
        if observe:
            observe(it,now-start,seen["relative_gap"],seen["violation"],support,active)
        out=envelope_result(a,b,lam,primal,dual,tol,start,"lifted_graph_anderson",it)
        if out is not None:
            return out
        if at_limit:
            if state is not None:
                state.update(point=point,x=primal,y=dual,iterations=previous_iterations+it)
            return None
        if (len(a)>=300 and not weak and max(support,active)<=750
                and min(support,active)>0 and now-last_lp>=28):
            # These two proximal supports often identify the optimal face
            # before the graph iterates attain a small relative gap.
            from fast_dantzig import solve as incremental_lp
            candidate=incremental_lp(a,b,lam,tol=tol,warm=primal,dual_warm=dual,
                                     seconds=3.5,entry_cap=1000000)
            last_lp=perf_counter()
            if candidate is not None:
                verified=envelope_result(a,b,lam,candidate.x,candidate.metadata["dual"],
                                         tol,start,"graph_support_ranged_lp",it)
                if verified is not None:
                    return verified
        # At p=400 a single intersection-of-convex-sets correction can cost
        # dozens of graph steps. Reserve it for near-optimal pairs, where
        # improving primal feasibility can actually yield a full certificate.
        correction_gap = 1e-4 if reduced else .01
        if seen["relative_gap"]<correction_gap:
            try:
                if correction is None:
                    correction=FeasibleCorrection(a,b,singular_union=reduced and len(d1)+len(d2)<len(a))
                feasible=correction.correct(primal,lam)
            except (ValueError,linalg.LinAlgError):
                feasible=None
            if feasible is not None:
                out=envelope_result(a,b,lam,feasible,dual,tol,start,"lifted_graph_feasible",it)
                if out is not None:
                    return out
                if state is not None:
                    state["feasible"]=feasible
        if state is not None:
            state.update(point=point,x=primal,y=dual,iterations=previous_iterations+it)
        size=max(support,active)
        small=size<=3800
        total_iterations=previous_iterations+it
        rough_sparse=size<=400 and total_iterations>=200 and seen["relative_gap"]>=.03
        # At a near-boundary penalty the graph residual can oscillate even
        # after both supports are well identified. Price this mature face
        # against every original LP coordinate before iterating further.
        mature_face = (reduced and total_iterations >= max(30000, 1.65*size)
                       and seen["relative_gap"] < .04)
        enough=(rough_sparse or (small and seen["relative_gap"]<.03) or
                (graph_scale>=3 and seen["relative_gap"]<.12 and total_iterations>=2000) or
                (seen["relative_gap"]<.003 and total_iterations>=2.13*size) or mature_face)
        if enough and now-last_polish>=(18 if small else 75) and now-start<seconds:
            pricing_start=perf_counter()
            if polish is None:
                fraction=.67 if rough_sparse else (.95 if small else .975)
                budget=1200. if mature_face else 140.
                if max_iterations is not None:
                    budget=min(budget,max(0.,seconds-(pricing_start-start)))
                pair=priced_face(a,b,lam,primal,dual,fraction=fraction,seconds=budget) if budget>0 else None
            else:
                pair=polish(a,b,lam,primal,dual)
            if perf_counter()-pricing_start>.4:
                last_polish=perf_counter()
            if pair is not None:
                out=envelope_result(a,b,lam,*pair,tol,start,"lifted_graph_anderson_pricing",it)
                if out is not None:
                    return out
    if state is not None and it and max_iterations is not None:
        state.update(point=point,iterations=previous_iterations+it)
    return None
