"""Reusable float32 buffers for the reduced Dantzig graph projection."""
import ctypes
import os
from pathlib import Path
import sys
from functools import lru_cache

import numpy as np

HERE=Path(__file__).resolve().parent
LIBRARY = HERE / ("graph_prox" + (".dll" if os.name == "nt" else ".dylib" if sys.platform == "darwin" else ".so"))
FLOATS=np.ctypeslib.ndpointer(dtype=np.float32,flags=("C_CONTIGUOUS","ALIGNED"))


@lru_cache(maxsize=1)
def native():
    dll=ctypes.CDLL(str(LIBRARY))
    for name,count in (("reflect_graph",6),("spectral_graph",5),("finish_graph",6)):
        f=getattr(dll,name)
        f.argtypes=[ctypes.c_int]+[FLOATS]*count
        f.restype=None
    return dll


class GraphStep:
    def __init__(self,u,v,eig,inverse,offset,threshold,width,rhs):
        self.u,self.v=u,v
        self.eig,self.inverse,self.offset=eig,inverse,offset
        self.threshold,self.width,self.rhs=threshold,width,rhs
        self.n=u.shape[0]
        self.ref=np.empty((2,self.n,self.n),dtype="f")
        self.soft=np.empty_like(rhs)
        self.clipped=np.empty_like(rhs)
        self.core=np.empty((2,u.shape[1],v.shape[1]),dtype="f")
        self.forward=np.empty((u.shape[1],self.n),dtype="f")
        self.backward=np.empty((self.n,v.shape[1]),dtype="f")
        self.residual=np.empty_like(self.ref)
        self.dll=native()

    def evaluate(self,point):
        dll=self.dll
        dll.reflect_graph(self.n,point,self.threshold,self.width,self.ref,self.soft,self.clipped)
        for k in (0,1):
            np.matmul(self.u.T,self.ref[k],out=self.forward)
            np.matmul(self.forward,self.v,out=self.core[k])
        dll.spectral_graph(self.eig.size,self.core[0],self.core[1],
                           self.eig,self.inverse,self.offset)
        for k in (0,1):
            np.matmul(self.u,self.core[k],out=self.backward)
            np.matmul(self.backward,self.v.T,out=self.ref[k])
        dll.finish_graph(self.n*self.n,point,self.soft,self.clipped,self.rhs,self.ref,self.residual)
        return self.residual
