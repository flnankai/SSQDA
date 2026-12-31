"""Certify the full DA-QDA tuning grid on the simulated class samples."""
import numpy as np
from scipy import linalg
from scipy.sparse.linalg import LinearOperator, cg
from time import perf_counter
from da_adapter import ActiveDTrace, NullDirections, solve_linear
from da_recovery import projected_bound


class DASelectionUnresolved(ArithmeticError):
    """A numerical failure prevents certification of selection or refitting."""


def _valid_levels(module, X, y, folds, ratios, proof_steps=1400):
    """A strict null-space recession witness rules out a level and its weaker suffix."""
    surviving = len(ratios)
    proofs = []
    for f, tr in enumerate([*(tr for tr, _ in folds), np.arange(len(y))]):
        groups, _, cov = module._means_covariances(X[tr], y[tr])
        # Scale BOTH classes by the same exact power of two. The existing
        # floating-point certificate bounds assume data of magnitude at most one.
        magnitude = max(np.max(np.abs(group)) for group in groups)
        scale = 2.**np.ceil(np.log2(max(magnitude,1.)))
        difference = (cov[0]-cov[1]) / scale**2
        maximum = float(np.max(np.abs(difference)))
        if maximum == 0:
            continue
        left, right = (NullDirections(g/scale) for g in groups)
        while surviving > 1:
            target = float(ratios[surviving-1])
            lower = projected_bound(difference, left, right, target*maximum, max_steps=proof_steps) / maximum
            if lower <= target + 1.e-8:
                break
            proofs.append(dict(fold=f, ratio=target, lower=float(lower)))
            surviving -= 1
    return surviving, proofs


def _polish(s0,s1,c,z,penalty,tolerance):
    """Solve the lasso equations on an estimated signed support, then check every coordinate."""
    p=len(c)
    diag=np.outer(s0.diagonal(),s1.diagonal()).ravel()
    if diag.min()<=0:
        return None
    step=1/diag.reshape(p,p)
    z=z.copy()
    previous=None
    for _ in range(7):
        grad=s0@z@s1-c
        trial=z-step*grad
        idx=np.flatnonzero(abs(trial)>step*penalty)
        if not len(idx) or len(idx)>30000:
            return None
        signs=np.sign(trial.ravel()[idx])
        if previous is not None and np.array_equal(idx,previous[0]) and np.array_equal(signs,previous[1]):
            return None
        previous=idx,signs
        weights=1./np.sqrt(diag[idx])
        work=np.zeros_like(z)
        def mv(v):
            work.flat[idx]=weights*v
            return weights*(s0@work@s1).ravel()[idx]
        op=LinearOperator((len(idx),len(idx)),matvec=mv,dtype=np.float64)
        target=weights*(c.ravel()[idx]-penalty*signs)
        values,info=cg(op,target,x0=z.ravel()[idx]/weights,rtol=1.e-9,atol=tolerance*.04,maxiter=250)
        z.fill(0)
        z.flat[idx]=weights*values
        if info<0 or not np.isfinite(z).all():
            return None
        grad=s0@z@s1-c
        error=np.maximum(abs(grad)-penalty,0.)
        active=z!=0
        error[active]=abs(grad[active]+penalty*np.sign(z[active]))
        kkt=float(np.max(error))
        if kkt<=tolerance:
            return z,grad,kkt
    return None


def _row_direction(s0,s1,indices,diagonal,g,signs,penalty,tolerance,kkt,damping_scale,row):
    """Use the restricted row Hessian to precondition its nearly null directions."""
    size=len(s0)
    row_ids,columns=np.divmod(indices,size)
    within=np.flatnonzero(row_ids==row)
    if not len(within):
        return None
    d=np.maximum(diagonal[indices],1.e-8)
    damping=damping_scale*min(1.,max(kkt,1.e-5))*d
    damping[within]*=1.e-4
    block=s0[row,row]*s1[np.ix_(columns[within],columns[within])]
    block.flat[::len(block)+1]+=damping[within]+1.e-13
    try:
        factor=linalg.cho_factor(block,lower=True,check_finite=False)
    except linalg.LinAlgError:
        return None
    work=np.zeros_like(s0)
    def matvec(v):
        work.flat[indices]=v
        return (s0@work@s1).ravel()[indices]+damping*v
    def precondition(v):
        result=v/(d+damping)
        result[within]=linalg.cho_solve(factor,v[within],check_finite=False)
        return result
    shape=(len(indices),len(indices))
    op=LinearOperator(shape,matvec=matvec,dtype=np.float64)
    pre=LinearOperator(shape,matvec=precondition,dtype=np.float64)
    direction,info=cg(op,-g-penalty*signs,M=pre,rtol=.001,atol=.02*tolerance,maxiter=400)
    return direction if info>=0 and np.isfinite(direction).all() else None


def _orthant_newton(s0,s1,c,z,penalty,tolerance,row=None):
    """Resolve nearly singular faces by damped Newton descent in a feasible orthant."""
    diagonal=np.outer(s0.diagonal(),s1.diagonal()).ravel()
    if diagonal.min()<=0:
        return None
    z=z.copy()
    damping_scale=.05 if row is None else .0005
    for iteration in range(120 if row is None else 140):
        if row is not None:
            rest=s0[row]@z-s0[row,row]*z[row]
            conditional,_=solve_linear(s0[row,row]*s1,c[row]-rest@s1,penalty,initial=z[row],
                tol=.01*tolerance/max(1.,np.max(abs(c))),maxiter=1000)
            if conditional is not None:
                z[row]=conditional
        gradient=s0@z@s1-c
        active=z!=0
        violation=np.maximum(abs(gradient)-penalty,0.)
        violation[active]=abs(gradient[active]+penalty*np.sign(z[active]))
        kkt=float(violation.max())
        if kkt<=tolerance:
            return z,gradient,kkt,iteration
        indices=np.flatnonzero(active | (abs(gradient)>penalty+.15*tolerance))
        old=z.ravel()[indices]
        g=gradient.ravel()[indices]
        signs=np.where(old!=0.,np.sign(old),-np.sign(g))
        work=np.zeros_like(z)
        if row is not None:
            direction=_row_direction(s0,s1,indices,diagonal,g,signs,penalty,tolerance,kkt,damping_scale,row)
            if direction is None:
                return None
        else:
            weights=1./np.sqrt(diagonal[indices])
            rhs=-weights*(g+penalty*signs)
            damping=max(2.e-7,damping_scale*kkt)
            def matvec(direction):
                work.flat[indices]=weights*direction
                return weights*(s0@work@s1).ravel()[indices]+damping*direction
            op=LinearOperator((len(indices),len(indices)),matvec=matvec,dtype=np.float64)
            direction,info=cg(op,rhs,rtol=.0015,atol=.02*tolerance,maxiter=1000)
            if info<0 or not np.isfinite(direction).all():
                return None
            direction*=weights
        fraction=1.
        for _ in range(24 if row is None else 30):
            trial=old+fraction*direction
            trial[trial*signs<=0.]=0.
            delta=trial-old
            work.flat[indices]=delta
            change=(g@delta+penalty*np.sum(abs(trial)-abs(old))
                    +.5*np.sum(work*(s0@work@s1)))
            if change<0.:
                break
            fraction*=.5
        else:
            damping_scale=6.*damping_scale if row is None else min(8.*damping_scale,10.)
            continue
        z.flat[indices]=trial
        if fraction<.125:
            damping_scale=min(2.*damping_scale,10.)
        else:
            damping_scale=max(.6*damping_scale,.001 if row is None else 1.e-6)
    return None


class HybridDTrace:
    """Active-set solve for sparse levels, then spectral ADMM with original KKT checks."""
    def __init__(self, S0, S1, tol=1.e-5, maxiter=3000):
        self.s0, self.s1 = S0, S1
        self.c = S0-S1
        self.maximum = float(np.max(np.abs(self.c)))
        self.tol = tol * max(1., self.maximum)
        self.quadratic = ActiveDTrace(S0,S1,tol,maxiter)
        self.z = np.zeros_like(S0)
        self.rho = max(float(np.median(np.diag(S0))*np.median(np.diag(S1))), 1.e-6)
        self.dual = self.c/self.rho
        d0, self.u = linalg.eigh(S0,check_finite=False)
        d1, self.v = linalg.eigh(S1,check_finite=False)
        if min(d0[0],d1[0]) < -1.e-8*max(1.,d0[-1],d1[-1]):
            raise ValueError("Indefinite class scatter in DA-QDA")
        self.curvature = np.outer(np.maximum(d0,0),np.maximum(d1,0))
        self.maxiter = max(18000,int(maxiter))
        self.try_orthant=False

    def solve(self,penalty):
        if penalty >= .18*self.maximum:
            result, diag = self.quadratic.solve(penalty)
            if result is not None:
                self.z = result.copy()
                self.dual = (self.c-self.s0@result@self.s1)/self.rho
                return result,diag
        if self.try_orthant:
            # Detect one-row concentration using a reproducible short cold start.
            # Row choice changes the preconditioner only; all coefficients stay free.
            probe=HybridDTrace(self.s0,self.s1)
            probe.maxiter=300
            cold,cold_diagnostics=probe.solve(penalty)
            polished=None
            if cold is not None:
                self.z=cold.copy()
                self.dual=(self.c-self.s0@cold@self.s1)/self.rho
                return cold,cold_diagnostics
            seed=cold_diagnostics['retry_state'][0]
            counts=np.count_nonzero(seed,axis=1)
            row=int(np.argmax(counts))
            masses=np.sort(abs(seed).sum(axis=1))
            if masses[-1]>3.*masses[-2] and counts[row]>len(seed)/2:
                polished=_orthant_newton(self.s0,self.s1,self.c,seed,penalty,self.tol,row)
            if polished is None:
                polished=_orthant_newton(self.s0,self.s1,self.c,self.z,penalty,self.tol)
            if polished is not None:
                self.z,grad,kkt,iterations=polished
                self.dual=-grad/self.rho
                objective=.5*np.sum(self.z*(grad-self.c))+penalty*np.sum(abs(self.z))
                return self.z,dict(converged=True,iterations=iterations,kkt_max=kkt,
                                   tolerance=self.tol,objective=float(objective),solver='orthant_newton_full_kkt')
        z, dual, rho = self.z, self.dual, self.rho
        inverse=1./(self.curvature+rho)
        for i in range(1,self.maxiter+1):
            rhs=self.c+rho*(z-dual)
            core=(self.u.T@rhs@self.v)*inverse
            b=self.u@core@self.v.T
            extrapolated=1.6*b-.6*z
            proposal=extrapolated+dual
            old=z
            z=np.sign(proposal)*np.maximum(abs(proposal)-penalty/rho,0.)
            dual=proposal-z
            if i%25:
                continue
            grad=self.s0@z@self.s1-self.c
            active=z!=0.
            violation=np.maximum(abs(grad)-penalty,0.)
            violation[active]=abs(grad[active]+penalty*np.sign(z[active]))
            kkt=float(np.max(violation))
            if kkt>self.tol and ((i%500==0 and kkt<8*self.tol) or i==self.maxiter):
                fit=_polish(self.s0,self.s1,self.c,z,penalty,self.tol)
                if fit is not None:
                    z,grad,kkt=fit
                    dual=-grad/rho
            if kkt<=self.tol:
                self.z,self.dual,self.rho=z,dual,rho
                objective=.5*np.sum(z*(grad-self.c))+penalty*np.sum(abs(z))
                return z,dict(converged=True,iterations=i,kkt_max=kkt,tolerance=self.tol,
                              objective=float(objective),solver='spectral_admm_full_kkt')
            primal=linalg.norm(b-z)
            diff=rho*linalg.norm(z-old)
            new=rho
            if primal>8.*diff:
                new=min(2.*rho,1.e8)
            elif diff>8.*primal:
                new=max(.5*rho,1.e-8)
            if new!=rho:
                dual*=rho/new
                rho=new
                inverse=1./(self.curvature+rho)
        return None,dict(converged=False,iterations=self.maxiter,kkt_max=kkt,tolerance=self.tol,
                         retry_state=(z,dual,rho))


def fit_cv(module, methods, X, y, folds, seed, cfg, linear_factory=None, quadratic_factory=None,
           proof_steps=1400):
    """Remove only strictly unbounded D levels and certify every remaining candidate."""
    start=perf_counter()
    ratios=tuple(cfg.get('da_d_ratios',module.DA_D_RATIOS))
    linear=tuple(cfg.get('da_linear_ratios',module.DA_LINEAR_RATIOS))
    if tuple(methods)!=('DA-QDA',) or np.any(np.diff(ratios)>=0):
        raise ValueError("Expected descending original DA-QDA grid")
    n,proofs=_valid_levels(module,X,y,folds,ratios,proof_steps)
    original_d,original_beta=module.DTraceADMM,module.solve_quadratic_lasso
    quadratic_factory=quadratic_factory or HybridDTrace
    module.DTraceADMM, module.solve_quadratic_lasso=quadratic_factory,solve_linear
    try:
        opts=dict(cfg,da_d_ratios=ratios[:n])
        loss={}
        proposals={}
        linear_proofs={}
        fold_solvers={}
        def set_linear(f, train):
            if linear_factory is None:
                return
            if f not in fold_solvers:
                fold_solvers[f]=linear_factory(X[train],y[train])
            module.solve_quadratic_lasso=fold_solvers[f]
        def proven_linear_failure(f,cid,item):
            proof=item['diagnostics'].get('linear_solver',{})
            if proof.get('reason')!='certified_linear_recession':
                return False
            linear_proofs.setdefault(cid,dict(fold=f,lower=proof['lower'],penalty=item['params']['linear_lambda']))
            return True
        def record(f,grid):
            val=folds[f][1]
            for item in grid:
                j=ratios.index(item['params']['d_ratio'])
                k=int(item['candidate_id'].split('_l')[-1])
                rec=loss.setdefault(f'da_d{j:02d}_l{k:02d}',{})
                if item["status"]=="ok":
                    prediction=np.asarray(item["model"].predict(X[val]))
                    if prediction.shape!=y[val].shape or not np.isin(prediction,(0,1)).all():
                        raise ValueError("Invalid DA validation prediction")
                    errors=int(np.count_nonzero(prediction!=y[val]))
                    if f in rec and rec[f]!=errors:
                        raise ArithmeticError("A certified DA validation count changed on retry")
                    rec[f]=errors
                elif not proven_linear_failure(f,f'da_d{j:02d}_l{k:02d}',item):
                    diag=item['diagnostics']['d_solver']
                    if 'retry_state' in diag:
                        proposals[f,j]=(diag['kkt_max']/diag['tolerance'],diag['retry_state'])
        for f,(train,val) in enumerate(folds):
            set_linear(f,train)
            grid=module.fit_path(X[train],y[train],'DA-QDA',(seed+1009*f)%(2**32-1),config=opts)
            if len(grid)!=n*len(linear):
                raise ValueError("Incomplete DA candidate catalogue")
            record(f,grid)
        retried=set()
        while True:
            complete={c:sum(v.values()) for c,v in loss.items() if c not in linear_proofs and len(v)==len(folds)}
            winner=min(complete,key=lambda c:(complete[c],c))
            unresolved={c:sorted(set(range(len(folds)))-v.keys()) for c,v in loss.items()
                        if c not in linear_proofs and len(v)<len(folds) and (sum(v.values()),c)<(complete[winner],winner)}
            if not unresolved:
                set_linear(len(folds),np.arange(len(y)))
                chosen,=module.fit_path(X,y,'DA-QDA',seed,config=opts,selected_id=winner)
                if chosen['status']=='ok':
                    break
                if proven_linear_failure(len(folds),winner,chosen):
                    continue
                raise DASelectionUnresolved(("DA selected refit unresolved",winner,chosen['status']))
            possible={(f,int(c.split('_')[1][1:])) for c,missing in unresolved.items() for f in missing}
            eligible=(possible & proposals.keys())-retried
            if not eligible:
                raise DASelectionUnresolved(("DA candidates can still win",winner,complete[winner],unresolved))
            f,j=min(eligible,key=lambda key:(proposals[key][0],key))
            retried.add((f,j))
            state=proposals[f,j][1]
            def resume(*args,**kwargs):
                solver=quadratic_factory(*args,**kwargs)
                solver.z,solver.dual,solver.rho=state
                solver.maxiter=max(solver.maxiter,60000)
                solver.try_orthant=True
                return solver
            module.DTraceADMM=resume
            train=folds[f][0]
            set_linear(f,train)
            subgrid=module.fit_path(X[train],y[train],'DA-QDA',(seed+1009*f)%(2**32-1),
                                    config=dict(opts,da_d_ratios=(ratios[j],)))
            record(f,subgrid)
            module.DTraceADMM=quadratic_factory
    finally:
        module.DTraceADMM,module.solve_quadratic_lasso=original_d,original_beta
    row=dict(method='DA-QDA',status='ok',selected_candidate=winner,selected_params=chosen['params'],
             cv_error=complete[winner]/len(y),cv_bound_pruned_candidates=len(loss)-len(complete)-len(linear_proofs),
             elapsed_fit_seconds=perf_counter()-start)
    if len(complete)+len(linear_proofs)<len(loss):
        row["cv_validation_bounds"]={
            c:dict(observed_errors=sum(v.values()),scored_folds=sorted(v))
            for c,v in loss.items() if c not in complete and c not in linear_proofs}
    row['cv_candidate_count']=len(ratios)*len(linear)
    row['cv_invalid_candidates']=(len(ratios)-n)*len(linear)+len(linear_proofs)
    if linear_proofs:
        row['cv_linear_recession_certificates']=linear_proofs
    row['cv_recession_certificates']=proofs
    row['cv_selection_certified']=True
    return [(row,chosen['model'])]
