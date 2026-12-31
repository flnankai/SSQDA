"""Enclose the mathematical spatial median and Huber scatter for an empirical class."""
from decimal import Decimal, localcontext
from fractions import Fraction
from functools import lru_cache
import numpy as np


def down(x): return np.nextafter(x,-np.inf)
def up(x): return np.nextafter(x,np.inf)

def add(a,b): return down(a[0]+b[0]),up(a[1]+b[1])
def sub(a,b): return down(a[0]-b[1]),up(a[1]-b[0])
def mul(a,b):
    values=[a[i]*b[j] for i in range(2) for j in range(2)]
    return down(np.minimum.reduce(values)),up(np.maximum.reduce(values))
def posdiv(a,b):
    if np.any(np.asarray(b[0])<=0):raise ArithmeticError("Denominator must be positive")
    return mul(a,(down(1./b[1]),up(1./b[0])))
def sq(a):
    lo,hi=a
    return down(np.where((lo<=0)&(hi>=0),0.,np.minimum(lo*lo,hi*hi))),up(np.maximum(lo*lo,hi*hi))
def root(a): return down(np.sqrt(np.maximum(a[0],0.))),up(np.sqrt(a[1]))
def total(a,axis=0):
    lo,hi=(np.moveaxis(np.asarray(v),axis,0) for v in a)
    l=np.zeros(lo.shape[1:]); h=l.copy()
    for i in range(len(lo)):l,h=down(l+lo[i]),up(h+hi[i])
    return l,h
def point(a):return a,a


def atan_bounds(x):
    p=x
    s=Fraction()
    for i in range(60):
        s+=p/(2*i+1)
        p*=-x*x
    return s,s+p/121

@lru_cache(maxsize=1)
def t5_reference():
    # With t=sqrt(5)*u, the t5 CDF is 1/2 plus
    # [atan(u)+4u/(3(1+u²))+u(1-u²)/(3(1+u²)²)]/pi.
    from methods_ssqda import _T5_MAD
    a,b=atan_bounds(Fraction(1,5)); c,d=atan_bounds(Fraction(1,239))
    pi4=(4*a-d,4*b-c)
    center=_T5_MAD/np.sqrt(3.)
    ll,hh=center-1.e-11,center+1.e-11
    for arg,want in ((ll,False),(hh,True)):
        u=Fraction.from_float(arg);p,q=atan_bounds(u)
        extra=4*u/(3*(1+u*u))+u*(1-u*u)/(3*(1+u*u)**2)
        assert (p+extra>pi4[1] if want else q+extra<pi4[0])
    return mul((ll,hh),root(point(3.)))


def median(a):
    n=len(a[0])
    if n%2: return tuple(np.sort(q,axis=0)[n//2] for q in a)
    lo,hi=(np.sort(q,axis=0) for q in a)
    l,h=add((lo[n//2-1],hi[n//2-1]),(lo[n//2],hi[n//2]))
    return .5*l,.5*h

def bracket_root(z,threshold,estimate,initial):
    width=initial
    for _ in range(20):
        low,high=down(estimate-width),up(estimate+width)
        def score(t):
            a,b=sub(z,point(t)); al,ah=threshold
            return total((np.minimum(np.maximum(a,-ah),al),np.minimum(np.maximum(b,-al),ah)))
        if np.all(score(low)[0]>0) and np.all(score(high)[1]<0):return low,high
        width*=2.
    raise ArithmeticError("Exact Huber roots could not be bracketed")


def _median_geometry(x,m):
    """Full interval gradient and strong convexity over a ball containing the median."""
    n=len(x)
    w=sub(point(x),point(m));r=root(total(sq(w),1))
    u=posdiv(w,(r[0][:,None],r[1][:,None]))
    g=posdiv(total(u),point(n))
    gradient=root(total(sq(g)))[1]
    R=1.e-4
    angular=up(R/down(r[0]-R))
    a,b=slice(0,n-1,2),slice(1,n,2)
    cos=total(mul(tuple(q[a] for q in u),tuple(q[b] for q in u)),1)
    dot=np.maximum(abs(cos[0]),abs(cos[1]))
    gap=np.maximum(0.,down(down(down(1.-dot)-angular[a])-angular[b]))
    ub=down(gap/up(np.maximum(r[1][a],r[1][b])+R))
    curvature=down(total(point(ub))[0]/n)
    if curvature<=0 or gradient>=down(curvature*R):
        raise ArithmeticError("Stationarity did not certify a unique interior median")
    e=up(gradient/curvature)
    return e,gradient,curvature,w,r,u


def median_error(x,group):
    """Verified Euclidean distance from the fitted center to the exact spatial median."""
    return float(_median_geometry(np.asarray(x,dtype=float),group["median"])[0])


def bound(x,group):
    """Bound ||S_hat-S_exact||max for the delta=2 rule with unit multipliers.

    Input rows and fitted median are the exact binary observations under study.
    Couples of directions bound the smallest Hessian eigenvalue throughout a ball.
    Strict, interval-evaluated Huber scores enclose the two exact moment roots.
    """
    x=np.asarray(x,dtype=float);n,p=x.shape
    if group['diagnostics']['huber_delta']!=2 or group['diagnostics']['pilot_scale_fallback']:
        raise ValueError("The certificate assumes the nondegenerate delta=2 MAD rule")
    m=group['median']
    e,gradient,curvature,w,r,u=_median_geometry(x,m)
    fitted=x-m
    uhat=fitted/np.linalg.norm(fitted,axis=1)[:,None]
    norm_err=up(np.max(np.maximum(abs(u[0]-uhat),abs(u[1]-uhat))))
    unit_delta=up(norm_err+up(e/down(r[0].min()-e)))
    # For binary Gram factors, the absolute dot-product error is bounded by
    # gamma_(2n+4) max|u_ij|²; the extra terms cover division and scalar rounding.
    envelope=up(max(np.max(abs(uhat)),1.)+unit_delta)
    shape_error=up(2.01*envelope*unit_delta + (4*n+16)*np.finfo(float).eps*envelope**2)
    ex=sub(point(x),median(point(x)))
    abs_ex=(np.where((ex[0]<=0)&(ex[1]>=0),0.,np.minimum(abs(ex[0]),abs(ex[1]))),
            np.maximum(abs(ex[0]),abs(ex[1])))
    mad=median(abs_ex)
    scale=posdiv((np.max(mad[0]),np.max(mad[1])),t5_reference())
    with localcontext() as ctx:
        ctx.prec=70
        ln=float(Decimal(p).ln())
    factor=root(posdiv(point(n),(down(ln),up(ln))))
    a1=mul(scale,factor);a2=mul(mul(root(point(8.)),sq(scale)),factor)
    true_w=add(w,(-e,e))
    h1=bracket_root(true_w,a1,group["huber_first"],max(4*e,1e-9))
    h2=bracket_root(sq(true_w),a2,group["huber_second"],max(8*float(np.max(abs(fitted)))*e,1e-8))
    low,high=sub(h2,sq(h1))
    trace=total((np.maximum(0.,low),np.maximum(0.,high)))
    old=group['trace_huber']
    terr=up(max(abs(trace[0]-old),abs(trace[1]-old)))
    shape=np.max(abs(group['shape']))
    serr=up(terr*shape + trace[1]*shape_error + 8*np.finfo(float).eps*old*shape)
    return dict(gradient=float(gradient),curvature=float(curvature),median_error=float(e),
                trace_error=float(terr),shape_error=float(shape_error),scatter_error=float(serr))
