"""ISOLET M vs N. Reproduce the four training row blocks and the official test set."""
import os
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import subprocess

import numpy as np


DATA = Path(os.environ.get("ISOLET_DATA", "data")).expanduser().resolve()
SOURCE = "https://archive.ics.uci.edu/dataset/54/isolet"
ARCHIVE_HASH = "fe2e0d45f1057d112e051d309070992fc178e7f6922cc7b4e8b2bd310303a053"
SOURCES = (("isolet1+2+3+4.data", "aa935cc98ec22ee689aa5b2ddf1fdce074692f7016f0255f0982df133ccbab38"),
           ("isolet5.data", "d3409bb424f2bf9a68d0d07d4824b1d776b430d2e49c1207f00502a9e2f2a899"))


def _raw(name, expected):
    path = DATA/name
    if path.is_file():
        raw = path.read_bytes()
    else:
        archive = DATA/"isolet.zip"
        if not archive.is_file():
            raise FileNotFoundError(f"Put isolet.zip or the extracted .data files in {DATA} "
                                    f"or set ISOLET_DATA. Source {SOURCE}")
        if sha256(archive.read_bytes()).hexdigest() != ARCHIVE_HASH:
            raise ValueError("ISOLET archive differs from the UCI release")
        with ZipFile(archive) as z:
            raw = subprocess.run(["gzip", "-dc"], input=z.read(name+".Z"), capture_output=True, check=True).stdout
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"{name}: UCI source hash mismatch")
    return raw


def _read(name, expected):
    lines = _raw(name, expected).splitlines()
    labels = np.array([int(float(row.rsplit(b",",1)[1])) for row in lines])
    sel = np.flatnonzero((labels==13) | (labels==14))
    x = np.loadtxt((lines[i] for i in sel), delimiter=",", usecols=range(617))
    return x, labels[sel]-13, sel, labels


def load():
    x,y,idx,labels = _read(*SOURCES[0])
    xt,yt,_,test_labels = _read(*SOURCES[1])
    # Reproduce the original benchmark's four row blocks. The last two contain
    # different takes from the same 60 speakers (see isolet_cov_pairing.py).
    # The fourth row block lacks two F tokens. The official test file is independent.
    boundaries = [0,1560,3120,4680,6238]
    assert len(labels)==boundaries[-1] and len(test_labels)==1559
    for cohort,(a,b) in enumerate(zip(boundaries,boundaries[1:])):
        counts = np.full(26,60)
        if cohort==3:
            counts[5]=58
        assert np.array_equal(np.bincount(labels[a:b],minlength=27)[1:],counts)
        assert labels[a]==1 and labels[b-1]==26
    groups = np.searchsorted(boundaries[1:-1],idx,side="right")
    folds = [(np.flatnonzero(groups!=j),np.flatnonzero(groups==j)) for j in range(4)]
    for _,v in folds:
        assert np.bincount(y[v]).tolist()==[60,60]
    assert np.bincount(yt).tolist()==[59,60] and x.shape==(480,617) and xt.shape==(119,617)
    joined=np.concatenate((x,xt))
    assert np.isfinite(joined).all() and len(np.unique(joined,axis=0))==len(joined)
    return x, y, xt, yt, folds


if __name__ == "__main__":
    # Explicit extraction for the R normality analysis. The Python scripts can
    # read the original archive directly. Never overwrite supplied data.
    for name, digest in SOURCES:
        path = DATA / name
        if path.is_file():
            if sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"{path} differs from the UCI file")
            continue
        raw = _raw(name, digest)
        with path.open("xb") as handle:
            handle.write(raw)
        print(path)
