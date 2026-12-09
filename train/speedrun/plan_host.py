import ctypes
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import tempfile
import numpy as np


# These three plain reductions read a fixed int64 token tensor. No model state
# is involved. The library has no system calls or IO. Compile it before timing;
# the three entry points are called only during timed plan construction.
SOURCE = r'''
#include <stdint.h>
void counts(const int64_t *rows, const int n, const int width, const int stride, int32_t *out) {
    for(int i=0;i<n;i++) {
        const int64_t *r = rows + (long long)i*stride;
        for(int j=0;j<width;j++) out[r[j]]++;
    }
}
void score(const int64_t *rows, const int n, const int width, const int stride,
           const double *cost, double *out) {
    for(int i=0;i<n;i++) {
        const int64_t *r = rows + (long long)i*stride;
        double s[8]={0.0};
        int j=0;
        for(;j+7<width;j+=8){for(int k=0;k<8;k++)s[k]+=cost[r[j+k]];}
        for(;j<width;j++)s[0]+=cost[r[j]];
        out[i]=((s[0]+s[1]+s[2]+s[3])+(s[4]+s[5]+s[6]+s[7]))/width;
    }
}
void hists(const int64_t *rows, const int64_t *indices, const int n, const int batch,
           const int width, const int stride, const int vocab, int32_t *out) {
    for (int i=0;i<n;i++) {
        int32_t *h=out + (long long)i*vocab;
        for(int b=0;b<batch;b++) {
            const int64_t *r = rows + indices[i*batch+b]*stride;
            for(int j=0;j<width;j++) h[r[j]]++;
        }
    }
}
'''

lib = None
lib_dir = None

def compile_host():
    global lib_dir,lib
    lib_dir = tempfile.TemporaryDirectory(prefix='plan_host_')
    path = Path(lib_dir.name)
    c,so = path/'reductions.c',path/'reductions.so'
    c.write_text(SOURCE)
    subprocess.run(['cc','-O3','-march=native','-fPIC','-shared',str(c),'-o',str(so)], check=True)
    lib = ctypes.CDLL(str(so))
    p,i = ctypes.c_void_p,ctypes.c_int
    for name,args in [('counts',[p,i,i,i,p]),('score',[p,i,i,i,p,p]),('hists',[p,p,i,i,i,i,i,p])]:
        f=getattr(lib,name); f.argtypes = args; f.restype = None


def _layout(r):
    assert r.dtype == np.int64 and r.strides[1] == 8
    return r.shape[1],r.strides[0]//8


def _workers(n):
    nw = min(8,len(os.sched_getaffinity(0)),n)
    bounds = np.arange(nw+1)*n//nw
    return list(zip(range(nw),bounds[:-1].tolist(),bounds[1:].tolist()))


def score_rows(rows,vocab):
    n=len(rows);w,s=_layout(rows);ab = _workers(n)
    counts = np.zeros((len(ab),vocab),np.int32);d=np.empty(n,np.float64)
    def stage1(c):
        k,a,b=c
        lib.counts(rows[a:].ctypes.data,b-a,w,s,counts[k].ctypes.data)
    with ThreadPoolExecutor(max_workers=len(ab)) as ex:
        list(ex.map(stage1,ab))
        total = counts.sum(0);cost = -np.log((total.astype(np.float64)+1)/(total.sum()+vocab))
        def stage2(c):
            _,a,b=c
            lib.score(rows[a:].ctypes.data,b-a,w,s,cost.ctypes.data,d[a:].ctypes.data)
        list(ex.map(stage2,ab))
    return d


def batch_hists(rows,batches,vocab):
    batches=np.ascontiguousarray(batches,dtype=np.int64)
    ab=_workers(len(batches)); hist=np.zeros((len(batches),vocab),np.int32); w,s=_layout(rows)
    def worker(c):
        _,a,b=c
        lib.hists(rows.ctypes.data,batches[a:].ctypes.data,b-a,batches.shape[1],w,s,vocab,hist[a:].ctypes.data)
    with ThreadPoolExecutor(max_workers=len(ab)) as ex:list(ex.map(worker,ab))
    return hist
