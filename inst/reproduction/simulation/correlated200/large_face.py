"""Price a large Dantzig basis using a smaller LP, then check the full original problem."""
from time import perf_counter
import os
import warnings

import numpy as np
from scipy import linalg,optimize
from scipy.optimize._highspy import _core as highs

from fast_dantzig import _operator, envelope_result


def _room_for_core(n, nc, nr):
    if os.name!="nt":
        return True
    import ctypes
    class MemoryStatus(ctypes.Structure):
        _fields_=[("size",ctypes.c_uint32),("load",ctypes.c_uint32),
                  ("total",ctypes.c_uint64),("available",ctypes.c_uint64),
                  ("other",ctypes.c_uint64*5)]
    status=MemoryStatus()
    status.size=ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return True
    estimated=8*(2*n*n+4*n*(nc+nr)+12*nc*nr)
    return status.available>=4*1024**3+estimated


def priced_face(a,b,lam,x,y,*,fraction=.975,seconds=140.):
    """Return a certified matrix pair or None, factoring the proposed core only once."""
    from newton_dantzig import reduced_face
    i,j=np.triu_indices(len(a))
    magnitude=max(1.,float(np.max(abs(a-b))))
    residual=(_operator(x,a,b)-(a-b))[i,j]
    grad=_operator(y,a,b)[i,j]
    grad/=max(1.,float(np.max(abs(grad))))
    margin=max(1e-6*magnitude,8*max(0.,float(np.max(abs(residual)))-lam))
    xs=abs(x[i,j])>1e-7
    ys=abs(y[i,j])>max(1e-7,.75*margin/magnitude)
    n=int(fraction*min(np.count_nonzero(xs),np.count_nonzero(ys)))
    nc=int(np.count_nonzero(xs|(abs(grad)>=1-max(.0002,min(.1,8*margin/magnitude)))))-n
    nr=int(np.count_nonzero(ys|(abs(residual)>=lam-margin)))-n
    if n==0 or max(nc,nr)>2200 or not _room_for_core(n,nc,nr):
        return None
    if n<3500 or (max(nc,nr)<160 and n<=10000):
        return reduced_face(a,b,lam,x,y,fraction=fraction)
    fit=polish(a,b,lam,x,y,fraction=fraction,seconds=seconds)
    if fit is not None:
        return fit.x,fit.metadata["dual"]
    return None


class _ReducedLP:
    """Maintain the basis as the priced master gains coordinates."""
    def __init__(self):
        self.lp=highs._Highs()
        for name,value in (("output_flag",False),("threads",1),("presolve","off"),
                           ("primal_feasibility_tolerance",1e-9),("dual_feasibility_tolerance",1e-9)):
            self.lp.setOptionValue(name,value)
        self.rows={}
        self.cols={}

    def solve(self, row_keys, col_keys, matrix, lower, upper, costs, limits, remaining, hint=None):
        old_rows=np.fromiter((self.rows.get(k,-1) for k in row_keys),int)
        col_indices=np.fromiter((self.cols.get(k,-1) for k in col_keys),int)
        addc=np.flatnonzero(col_indices<0)
        if len(addc):
            r=np.flatnonzero(old_rows>=0)
            rows=r[np.argsort(old_rows[r])]
            block=np.ascontiguousarray(matrix[np.ix_(rows,addc)].T)
            result=self.lp.addCols(len(addc),costs[addc],np.zeros(len(addc)),limits[addc],
                block.size,np.arange(len(addc)+1,dtype=np.int32)*len(rows),
                np.tile(np.arange(len(rows),dtype=np.int32),len(addc)),block.ravel())
            if result==highs.HighsStatus.kError:
                return None
            for j in addc:
                col_indices[j]=self.cols[col_keys[j]]=len(self.cols)
        addr=np.flatnonzero(old_rows<0)
        if len(addr):
            cols=np.argsort(col_indices)
            block=np.ascontiguousarray(matrix[np.ix_(addr,cols)])
            result=self.lp.addRows(len(addr),lower[addr],upper[addr],block.size,
                np.arange(len(addr)+1,dtype=np.int32)*len(cols),
                np.tile(np.arange(len(cols),dtype=np.int32),len(addr)),block.ravel())
            if result==highs.HighsStatus.kError:
                return None
            for j in addr:
                old_rows[j]=self.rows[row_keys[j]]=len(self.rows)
        if hint is not None:
            support,faces=hint
            enum=highs.HighsBasisStatus
            cb=[enum.kLower]*len(col_indices)
            rb=[enum.kBasic]*len(old_rows)
            for j in support:
                cb[col_indices[j]]=enum.kBasic
            for row,sense in faces:
                rb[old_rows[row]]=enum.kUpper if sense>0 else enum.kLower
            basis=highs.HighsBasis()
            basis.col_status,basis.row_status=cb,rb
            self.lp.setBasis(basis)
        self.lp.setOptionValue("solver","simplex" if self.lp.getBasis().valid else "ipm")
        self.lp.setOptionValue("time_limit",self.lp.getRunTime()+max(1.,remaining))
        self.lp.run()
        if self.lp.getModelStatus()==highs.HighsModelStatus.kNotset:
            # Other single-task API calls can initialize a different HiGHS
            # scheduler before this LP. The worker has no concurrent solves.
            highs._Highs.resetGlobalScheduler(True)
            self.lp.run()
        if self.lp.getModelStatus()==highs.HighsModelStatus.kInfeasible:
            return "infeasible",None,None
        if self.lp.getModelStatus()!=highs.HighsModelStatus.kOptimal:
            return None
        solution=self.lp.getSolution()
        return "ok",np.asarray(solution.col_value)[col_indices],np.asarray(solution.row_dual)[old_rows]


def polish(a,b,lam,primal,dual,*,tol=1e-6,fraction=.975,seconds=420.,observe=None):
    begin=perf_counter()
    ii,jj=np.triu_indices(len(a))
    w=np.where(ii==jj,1.,2.)
    x0,y0=primal[ii,jj],dual[ii,jj]
    rhs=(a-b)[ii,jj]
    res=_operator(primal,a,b)[ii,jj]-rhs
    grad=_operator(dual,a,b)[ii,jj]
    grad=grad/max(1.,max(abs(grad)))
    mag=max(1.,max(abs(rhs)))
    margin=max(1e-6*mag,8*max(0.,max(abs(res))-lam))
    ax=abs(x0)>1e-7
    ay=abs(y0)>max(1e-7,.75*margin/mag)
    n=int(fraction*min(sum(ax),sum(ay)))
    if n<1:
        return None
    core=np.sort(np.argpartition(abs(x0),-n)[-n:])
    active=np.sort(np.argpartition(abs(y0),-n)[-n:])
    d,sg=np.sign(x0[core]),np.sign(y0[active])
    freec=np.ones(len(ii),bool);freec[core]=False
    freer=np.ones(len(ii),bool);freer[active]=False
    cols=np.flatnonzero(freec&(ax|(abs(grad)>=1-max(.0002,min(.1,8*margin/mag)))))
    rows=np.flatnonzero(freer&(ay|(abs(res)>=lam-margin)))
    # The global primal/dual prices below admit omitted coordinates. Keep
    # the first IPM small when an imperfect iterate suggests many near ties.
    def initial_pool(ids, primary, secondary):
        if len(ids)<=1500:
            return ids
        def largest(values,k):
            return ids[np.argpartition(values[ids],-k)[-k:]]
        return np.union1d(largest(primary,1000),largest(secondary,350))
    cols=initial_pool(cols,abs(x0),abs(grad))
    rows=initial_pool(rows,abs(y0),abs(res))
    if not _room_for_core(n,len(cols),len(rows)):
        return None

    def block(ri,ci):
        out=np.empty((len(ri),len(ci)),order="F")
        v,z=ii[ci],jj[ci]
        for j in range(0,len(ri),96):
            idx=ri[j:j+96]
            r,s=ii[idx,None],jj[idx,None]
            same=a[r,v]*b[s,z]+b[r,v]*a[s,z]
            swapped=a[r,z]*b[s,v]+b[r,z]*a[s,v]
            out[j:j+len(idx)]=(same+swapped*(v!=z))*.5
        return out

    with warnings.catch_warnings():
        warnings.simplefilter("error",linalg.LinAlgWarning)
        try:
            lu=linalg.lu_factor(block(active,core),overwrite_a=True,check_finite=False)
        except (linalg.LinAlgError,linalg.LinAlgWarning):
            return None
    def inv(mat,trans=0):
        return linalg.lu_solve(lu,mat,trans=trans,overwrite_b=True,check_finite=False)
    h=inv(rhs[active]+lam*sg)
    cost0=w[core]*d
    proj=inv(block(active,cols)) if len(cols) else np.empty((n,0))
    relax=np.empty((n,0))
    flips,slacks=np.empty(0,int),np.empty(0,int)
    K=block(rows,core)
    # This generous cap ensures a bounded restricted LP even with wrong
    # provisional core signs. The unrestricted certificate checks the result.
    cap=16*max(1.,np.sum(abs(primal)))
    availablec=freec.copy();availablec[cols]=False
    availabler=freer.copy();availabler[rows]=False
    master=_ReducedLP()
    # At this size the dense factorization can itself exceed the LP budget.
    # Once computed, allow the priced master its own time to reuse that basis.
    pricing_start=perf_counter() if n>10000 else begin
    for cycle in range(24):
        nr,nc=len(rows),len(cols)
        rem=seconds-(perf_counter()-pricing_start)
        if rem<=0 or max(nr,nc+len(flips)+len(slacks))>3400:
            return None
        M=block(rows,cols)-K@proj
        shifted=rhs[rows]-K@h
        fitted=cost0@proj
        G=np.column_stack((M,-M,-K@relax,np.zeros((nr,len(flips)))))
        A=d[flips,None]*proj[flips]
        S=np.column_stack((A,-A,d[flips,None]*relax[flips],-np.eye(len(flips))))
        costs=np.r_[w[cols]-fitted,w[cols]+fitted,-cost0@relax,2*w[core[flips]]]
        col_keys=[(kind,int(j)) for kind,ids in ((0,cols),(1,cols),(2,slacks),(3,flips)) for j in ids]
        row_keys=[(kind,int(j)) for kind,ids in ((0,rows),(1,flips)) for j in ids]
        bounds_abs=d[flips]*h[flips]
        hint=None
        if cycle==0:
            count=min(np.count_nonzero(x0[cols]),np.count_nonzero(y0[rows]))
            if count:
                c=np.argsort(abs(x0[cols]))[-count:]
                r=np.argsort(abs(y0[rows]))[-count:]
                hint=(np.where(x0[cols[c]]>0,c,c+nc),zip(r,np.sign(y0[rows[r]])))
        native=master.solve(row_keys,col_keys,np.vstack((G,S)),np.r_[shifted-lam,np.full(len(flips),-np.inf)],
                    np.r_[shifted+lam,bounds_abs],costs,
                    np.r_[np.full(2*nc,cap),np.full(len(slacks),2*lam),np.full(len(flips),np.inf)],rem,hint)
        if native is None:
            return None
        phase=native[0]=="infeasible"
        if phase:
            constraints=np.vstack((G,-G,S))
            bound=np.r_[shifted+lam,-shifted+lam,bounds_abs]
            bounds=([(0.,cap)]*(2*nc)+[(0.,2*lam)]*len(slacks)
                    +[(0.,None)]*(len(flips)+1))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore",optimize.OptimizeWarning)
                sol=optimize.linprog(np.r_[np.zeros(len(costs)),1.],
                        A_ub=np.column_stack((constraints,-np.ones(len(bound)))),b_ub=bound,
                        bounds=bounds,method="highs-ipm",options=dict(threads=1,
                        time_limit=max(1.,seconds-(perf_counter()-pricing_start)),
                        primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9))
            if not sol.success:
                if observe: observe("LP",cycle,n,nc,nr,sol.message)
                return None
            vector=sol.x
            q=sol.ineqlin.marginals
            eta=q[nr:2*nr]-q[:nr]
            flip_duals=q[2*nr:]
        else:
            _,vector,marginals=native
            eta=-marginals[:nr]
            flip_duals=marginals[nr:]
        u=vector[:nc]-vector[nc:2*nc]
        v=vector[2*nc:2*nc+len(slacks)]
        eff=np.zeros(n) if phase else cost0.copy()
        eff[flips]+=d[flips]*flip_duals
        eta0=inv(-eff-K.T@eta,trans=1)
        z=np.zeros(len(ii));dy=np.zeros(len(ii))
        z[core]=h-proj@u-relax@v;z[cols]=u
        dy[active]=eta0/w[active];dy[rows]=eta/w[rows]
        D=np.zeros_like(a);Y=np.zeros_like(a)
        D[ii,jj]=D[jj,ii]=z
        Y[ii,jj]=Y[jj,ii]=dy
        fit=envelope_result(a,b,lam,D,Y,tol,begin,"large_profiled_original_Dantzig",cycle)
        if fit is not None:
            return fit
        g=_operator(Y,a,b)[ii,jj]
        rr=_operator(D,a,b)[ii,jj]-rhs
        def extra(values,available,batch):
            candidates=np.flatnonzero(available&(values>3e-9))
            return candidates if len(candidates)<=batch else candidates[np.argpartition(-values[candidates],batch-1)[:batch]]
        newc=extra(abs(g)-(0 if phase else 1.),availablec,350)
        newr=extra(abs(rr)-lam,availabler,350)
        newflip=np.setdiff1d(np.flatnonzero(d*z[core]<-3e-9),flips)
        newslack=np.setdiff1d(np.flatnonzero(sg*eta0<-3e-9),slacks)
        if observe:
            observe("price",cycle,n,nc,nr,len(newc),len(newr),len(newflip),len(newslack),
                    round(max(abs(rr))-lam,9),round(max(abs(g)),7),round(perf_counter()-begin,1))
        if not any(map(len,(newc,newr,newflip,newslack))):
            return None
        if len(newc):
            availablec[newc]=False
            cols=np.r_[cols,newc]
            proj=np.column_stack((proj,inv(block(active,newc))))
        if len(newr):
            availabler[newr]=False
            rows=np.r_[rows,newr]
            K=np.vstack((K,block(newr,core)))
        if len(newslack):
            rhs_slack=np.zeros((n,len(newslack)),order="F")
            rhs_slack[newslack,np.arange(len(newslack))]=sg[newslack]
            relax=np.column_stack((relax,inv(rhs_slack)))
            slacks=np.r_[slacks,newslack]
        flips=np.r_[flips,newflip]
    return None
