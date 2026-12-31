"""Primal-feasible LP pivots with basis-inverse updates and full certificates.

This independent helper starts only if its guessed face is fully primal
feasible. Standard ratio tests retain feasibility. Success still requires a
full unrestricted primal-dual certificate; any numerical/iteration failure
is explicit. No population support or precomputed answer enters the solver.
"""
from __future__ import annotations

from time import perf_counter
import warnings

import numpy as np
from scipy import linalg

def _operator(A, S0, S1):
    value = S0@A@S1
    return .5*(value+value.T)


def _block(S0, S1, ii, jj, rows, cols):
    ri, rj, ci, cj = ii[rows], jj[rows], ii[cols], jj[cols]
    K = .5*(S0[ri[:,None],ci]*S1[cj,rj[:,None]]
            +S1[ri[:,None],ci]*S0[cj,rj[:,None]])
    K += .5*(S0[ri[:,None],cj]*S1[ci,rj[:,None]]
             +S1[ri[:,None],cj]*S0[ci,rj[:,None]])*(ci != cj)[None,:]
    return K





def _inverse(S0,S1,ii,jj,S,T):
    with warnings.catch_warnings():
        warnings.simplefilter('error',linalg.LinAlgWarning)
        return linalg.inv(_block(S0,S1,ii,jj,T,S),check_finite=False,overwrite_a=True)


def _factor(S0,S1,B,lam,ii,jj,S,T,senses,inverse):
    x = inverse@(B[ii[T],jj[T]]+lam*senses)
    weights = np.where(ii[S]==jj[S],1.,2.)
    eta = inverse.T@(-weights*np.sign(x))
    A,Y = np.zeros_like(B),np.zeros_like(B)
    A[ii[S],jj[S]]=x;A[jj[S],ii[S]]=x
    v=eta/np.where(ii[T]==jj[T],1.,2.)
    Y[ii[T],jj[T]]=v;Y[jj[T],ii[T]]=v
    r=_operator(A,S0,S1)-B
    g=_operator(Y,S0,S1)
    scale=max(1.,float(np.max(np.abs(g))))
    obj=float(np.abs(A).sum())
    lower=float((-np.sum(B*Y)-lam*np.abs(Y).sum())/scale)
    dg=dict(objective=obj,dual_lower=lower,relative_gap=(obj-lower)/max(1.,obj,abs(lower)),
            residual_max=float(np.max(np.abs(r))),violation=max(0.,float(np.max(np.abs(r)))-lam),
            unscaled_dual_norm=scale,wrong_dual_signs=int(np.sum(eta*senses < -1e-9)),
            active_columns=len(S),active_rows=len(T))
    return x,eta,A,Y/scale,r,g,dg


def simplex_polish_dantzig_face(S0,S1,lam,raw,dual,*,max_pivots=300,
                                primal_tol=1e-8,gap_tol=1e-6,support_tol=1e-9,
                                max_basis=3000,time_limit=10.,refactor_every=25):
    """Return a certified original LP solution, or explicit failure diagnostics."""
    start=perf_counter()
    S0,S1,raw,dual=[.5*(np.asarray(v,dtype=float)+np.asarray(v,dtype=float).T)
                   for v in (S0,S1,raw,dual)]
    B=S0-S1;p=len(B);ii,jj=np.triu_indices(p);allidx=np.arange(len(ii))
    S=np.flatnonzero(np.abs(raw[ii,jj])>support_tol)
    T=np.flatnonzero(np.abs(dual[ii,jj])>support_tol)
    senses=np.sign(dual[ii[T],jj[T]])
    pricing=np.abs(_operator(dual,S0,S1)[ii,jj])
    if len(T)>len(S):
        inactive=np.setdiff1d(allidx,S)
        add=inactive[np.argsort(-pricing[inactive],kind='stable')[:len(T)-len(S)]]
        S=np.r_[S,add]
    elif len(S)>len(T):
        take=np.argsort(-np.abs(raw[ii[S],jj[S]]),kind='stable')[:len(T)]
        S=S[take]
    records=[];status='pivot_limit';last=None
    absolute_tol=primal_tol*max(1.,float(np.max(np.abs(B))))
    if not len(S) or len(S)!=len(T) or len(S)>max_basis:
        return dict(status='unsupported_initial_face',x=None,dual=None,seconds=perf_counter()-start,
                    iterations=0,metadata=dict(records=records))
    visited=set()
    inverse=None
    refactorizations=0
    for iteration in range(max_pivots+1):
        if perf_counter()-start>time_limit:
            status='face_simplex_time_limit';break
        key=(tuple(sorted(S.tolist())),tuple(sorted(zip(T.tolist(),senses.tolist()))))
        if key in visited:
            status='face_simplex_cycle';break
        visited.add(key)
        try:
            if inverse is None or iteration % refactor_every == 0:
                inverse=_inverse(S0,S1,ii,jj,S,T)
                refactorizations+=1
            x,eta,A,Y,r,g,dg=_factor(S0,S1,B,lam,ii,jj,S,T,senses,inverse)
            if dg['violation']>absolute_tol and iteration % refactor_every:
                inverse=_inverse(S0,S1,ii,jj,S,T)
                refactorizations+=1
                x,eta,A,Y,r,g,dg=_factor(S0,S1,B,lam,ii,jj,S,T,senses,inverse)
        except (linalg.LinAlgError,linalg.LinAlgWarning) as exc:
            status='singular_face';records.append(dict(iteration=iteration,message=str(exc)));break
        last=(A,Y,dg)
        record=dict(iteration=iteration,seconds=perf_counter()-start,**dg)
        records.append(record)
        if dg['violation']>absolute_tol:
            status='initial_or_pivot_face_not_primal_feasible';break
        if -1e-9<=dg['relative_gap']<=gap_tol:
            return dict(status='certified_active_face_simplex',x=A,dual=Y,
                        seconds=perf_counter()-start,iterations=iteration,**dg,
                        metadata=dict(records=records,primal_support=S,dual_support=T,
                                      basis_inverse_refactorizations=refactorizations,
                                      full_unrestricted_certificate=True))
        if iteration==max_pivots:break

        wrong=np.flatnonzero(eta*senses < -1e-9)
        direction=np.zeros_like(B)
        entering_col=None;leaving_row=None
        if len(wrong):
            # Release the binding row whose multiplier points the wrong way.
            leaving_row=int(wrong[np.argmax(np.abs(eta[wrong]))])
            rhs=np.zeros(len(T));rhs[leaving_row]=-senses[leaving_row]
            dx=inverse@rhs
            direction[ii[S],jj[S]]=dx;direction[jj[S],ii[S]]=dx
            candidates_rows=np.setdiff1d(allidx,np.delete(T,leaving_row))
            pivot_kind='release_wrong_dual_row'
        else:
            inactive=np.setdiff1d(allidx,S)
            if not len(inactive):status='no_entering_column';break
            gradient=g[ii,jj]
            entering_col=int(inactive[np.argmax(np.abs(gradient[inactive]))])
            if abs(gradient[entering_col]) <= 1.+1e-9:
                status='face_dual_precision_limit';break
            sign=-np.sign(gradient[entering_col])
            column=_block(S0,S1,ii,jj,T,np.array([entering_col]))[:,0]
            dx=inverse@(-sign*column)
            direction[ii[S],jj[S]]=dx;direction[jj[S],ii[S]]=dx
            direction[ii[entering_col],jj[entering_col]]=sign
            direction[jj[entering_col],ii[entering_col]]=sign
            candidates_rows=np.setdiff1d(allidx,T)
            pivot_kind='enter_dual_violating_column'
        dr=_operator(direction,S0,S1)[ii,jj]
        residual=r[ii,jj]
        # First coefficient to hit zero, keeping all current coefficient signs.
        coefficient_candidates=np.flatnonzero(x*dx < -1e-16)
        best_time=np.inf;event=None;index=None;new_sense=None
        if len(coefficient_candidates):
            times=-x[coefficient_candidates]/dx[coefficient_candidates]
            j=int(np.argmin(times));best_time=float(times[j])
            event='coefficient_zero';index=int(coefficient_candidates[j])
        # First currently free output constraint to hit either box boundary.
        moving=candidates_rows[np.abs(dr[candidates_rows])>1e-12]
        if len(moving):
            bound=lam*np.sign(dr[moving])
            times=(bound-residual[moving])/dr[moving]
            # At an already binding row a zero-length degenerate pivot is valid.
            valid=times >= -1e-8
            if np.any(valid):
                valid_rows=moving[valid];times=np.maximum(times[valid],0.)
                j=int(np.argmin(times))
                if times[j] < best_time:
                    best_time=float(times[j]);event='constraint_bound';index=int(valid_rows[j])
                    new_sense=float(np.sign(dr[index]))
        record.update(pivot_kind=pivot_kind,step=best_time,event=event)
        if event is None or not np.isfinite(best_time):
            status='no_finite_ratio_event';break
        if event=='coefficient_zero':
            if entering_col is not None:
                column=_block(S0,S1,ii,jj,T,np.array([entering_col]))[:,0]
                q=inverse@column
                if abs(q[index])>1e-10:
                    q[index]-=1.
                    inverse=inverse-np.outer(q,inverse[index,:])/(q[index]+1.)
                else:
                    inverse=None
                S=S.copy();S[index]=entering_col
            else:
                colmask=np.arange(len(S))!=index
                rowmask=np.arange(len(T))!=leaving_row
                denominator=inverse[index,leaving_row]
                if abs(denominator)>1e-10:
                    inverse=(inverse[np.ix_(colmask,rowmask)]
                             -np.outer(inverse[colmask,leaving_row],inverse[index,rowmask])/denominator)
                else:
                    inverse=None
                S=np.delete(S,index);T=np.delete(T,leaving_row);senses=np.delete(senses,leaving_row)
        elif leaving_row is not None:
            if T[leaving_row] != index:
                row=_block(S0,S1,ii,jj,np.array([index]),S)[0]
                v=row@inverse
                denominator=v[leaving_row]
                if abs(denominator)>1e-10:
                    v[leaving_row]-=1.
                    inverse=inverse-np.outer(inverse[:,leaving_row],v)/denominator
                else:
                    inverse=None
            T=T.copy();senses=senses.copy();T[leaving_row]=index;senses[leaving_row]=new_sense
        else:
            column=_block(S0,S1,ii,jj,T,np.array([entering_col]))[:,0]
            row=_block(S0,S1,ii,jj,np.array([index]),S)[0]
            diagonal=_block(S0,S1,ii,jj,np.array([index]),np.array([entering_col]))[0,0]
            u=inverse@column;v=row@inverse
            schur=diagonal-row@u
            if abs(schur)>1e-10:
                n=len(S)
                new_inverse=np.empty((n+1,n+1))
                new_inverse[:n,:n]=inverse+np.outer(u,v)/schur
                new_inverse[:n,n]=-u/schur
                new_inverse[n,:n]=-v/schur
                new_inverse[n,n]=1./schur
                inverse=new_inverse
            else:
                inverse=None
            S=np.r_[S,entering_col];T=np.r_[T,index];senses=np.r_[senses,new_sense]
        if len(S)>max_basis:
            status='face_basis_resource_limit';break
    return dict(status=status,x=None,dual=None,seconds=perf_counter()-start,
                iterations=len(records),metadata=dict(records=records,
                    basis_inverse_refactorizations=refactorizations,
                    full_unrestricted_certificate=False,
                    last_diagnostic=None if last is None else last[2]))
