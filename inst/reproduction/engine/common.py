"""Shared classification metrics and training configuration."""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / 'config.json').read_text(encoding="utf-8"))

def fingerprint(*arrays):
    h=hashlib.sha256()
    for x in arrays:
        h.update(np.ascontiguousarray(x).view(np.uint8))
    return h.hexdigest()


def metrics(y,pred):
    y=np.asarray(y);pred=np.asarray(pred)
    if pred.shape!=y.shape or not np.all(np.isin(pred,[0,1])):
        raise ValueError('Predictions must be one-dimensional labels0/1')
    tp=int(np.sum((y==1)&(pred==1)));tn=int(np.sum((y==0)&(pred==0)))
    fp=int(np.sum((y==0)&(pred==1)));fn=int(np.sum((y==1)&(pred==0)))
    denom=np.sqrt(float((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)))
    return dict(error=(fp+fn)/len(y),specificity=tn/(tn+fp),sensitivity=tp/(tp+fn),
                mcc=(tp*tn-fp*fn)/denom if denom else 0.,tp=tp,tn=tn,fp=fp,fn=fn)
