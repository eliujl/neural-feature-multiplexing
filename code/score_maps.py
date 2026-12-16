"""Recover the primary stratified test and the two-dimensional error map.

Run after compiling pair_layer.cpp. No fitting or downloaded weights are needed.
The main renderer reads the checked-in binned contributions without a compiler.
"""
import argparse
import csv
import math
from itertools import combinations
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / 'data'
P = 0.05
SD = 0.01

import ctypes as ct
import sys
from functools import lru_cache


@lru_cache(None)
def compiled():
    lib=Path(__file__).with_name('pair_layer.dll' if sys.platform=='win32' else 'pair_layer.so')
    f=ct.CDLL(str(LIB or lib)).solve
    f.argtypes=[ct.c_int]*3+[ct.c_void_p]*2+[ct.c_double]*2+[ct.c_void_p]*2+[ct.c_int]+[ct.c_void_p]*4
    f.restype=ct.c_int
    return f


@lru_cache(None)
def quad(order):
    x,w=np.polynomial.legendre.leggauss(order)
    return (x+1)/2,w/2


def solve(W,H,sd,up=None,order=16,p=P):
    W,H=[np.ascontiguousarray(x,dtype=np.float64) for x in [W,H]]
    n,L=W.shape
    assert n==2 and 2<=L<=6 and H.shape==(len(H),n)
    Y=np.empty((len(H),L))
    a,b=quad(order)
    extra=[None]*3
    if up is not None:
        g=np.ascontiguousarray(up,dtype=np.float64)
        assert g.shape==Y.shape
        dh=np.zeros_like(H)
        dw=np.zeros_like(W)
        extra=[v.ctypes.data for v in [g,dh,dw]]
    status=compiled()(n,L,len(H),W.ctypes.data,H.ctypes.data,float(sd),p,a.ctypes.data,b.ctypes.data,
                      order,Y.ctypes.data,*extra)
    if status or not np.isfinite(Y).all():
        raise ArithmeticError(f'integration failed {status}')
    if up is None:
        return Y
    assert np.isfinite(dh).all() and np.isfinite(dw).all()
    return Y,dh,dw

class Sample:
    def __init__(self,L,counts,seed,p=P):
        rng=np.random.default_rng(seed+L)
        self.L=L
        self.n=np.array(counts)
        self.k=np.repeat(np.arange(L+1),self.n)
        self.x=np.zeros((len(self.k),L))
        self.z=np.random.default_rng(seed+L+1000).normal(size=(len(self.k),2))
        a=0
        for k,n in enumerate(counts):
            opts=np.array(list(combinations(range(L),k)),int)
            js=opts[rng.integers(len(opts),size=n)]
            self.x[a+np.arange(n)[:,None],js]=rng.random((n,k))
            a+=n
        self.weight=np.array([math.comb(L,k)*p**k*(1-p)**(L-k) for k in range(L+1)])/(L*p/3)
        self.coef=np.repeat(self.weight/self.n,self.n)

    def obs(self,W,sd):
        return self.x@W.T+self.z*sd

    def loss(self,y):
        return ((self.x-y)**2).sum(1)

    def score(self,e):
        return float(self.coef@e)

    def stats(self,e):
        mean=np.bincount(self.k,e)/self.n
        var=np.bincount(self.k,(e-mean[self.k])**2)/(self.n-1)
        d=self.score(e)
        se=math.sqrt((self.weight**2 @ (var/self.n)))
        return dict(D=d,se=se,lo=d-1.96*se,hi=d+1.96*se)


def test(L):
    return Sample(L,[4096,8192,16384,4096]+[1024]*(L-3),1271000)



def rows(name):
    with (DATA/name).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def main():
    frozen=rows('frozen_22ed2c2.csv')
    means=rows('neural_means_22ed2c2.csv')
    heads=rows('tms_tied_heads.csv')
    by_count=rows('counts_22ed2c2.csv')
    def belongs(row):
        return int(row['L'])==L and float(row['sd'])==SD and row['start']==design
    maps=[]
    for L in (4,5,6):
        S=test(L)
        np.testing.assert_allclose(S.coef.sum()*L*P/3,1)
        print(f'{L} features, {len(S.x):,} observations')
        for design in ('tms','equal','ratio2','main'):
            r,=[r for r in frozen if belongs(r)]
            W=np.array([[float(r[f'w{i}_{j}']) for j in range(1,L+1)] for i in [1,2]])
            H=S.obs(W,SD)
            err={'joint':S.loss(solve(W,H,SD,order=24))}
            if design=='tms':
                losses=[]
                for h in [h for h in heads if int(h['L'])==L]:
                    bias=np.array([float(h[f'b{j}']) for j in range(1,L+1)])
                    losses.append(S.loss(np.maximum((H@W)*float(h['gain'])+bias,0.)))
                assert len(losses)==5
                err['tied']=np.mean(losses,axis=0)
            for dec,e in err.items():
                ref,=[r for r in means if belongs(r) and r['mode']=='fixed' and r['decoder']==dec]
                for key,val in S.stats(e).items():
                    np.testing.assert_allclose(val,float(ref[key]),rtol=0,atol=2e-8)
                if dec=='joint':
                    for k in range(L+1):
                        item,=[r for r in by_count if belongs(r) and int(r['K'])==k]
                        np.testing.assert_allclose(S.score(e*(S.k==k)),float(item['weighted_D']),atol=2e-8,rtol=0)
                if L!=5 or design not in ('main','tms'):
                    continue
                # Retain only occupied cells. X and Y label the integer bins.
                assert np.max(np.abs(H))<11
                def grid(weight):
                    return np.histogram2d(*H.T,bins=80,range=[(-11,11)]*2,weights=weight)[0]
                mass=grid(S.coef*L*P/3)
                cost=grid(S.coef*e)
                n=grid(None)
                np.testing.assert_allclose([mass.sum(),cost.sum()],[1,S.score(e)],atol=1e-12,rtol=0)
                for i,j in zip(*np.nonzero(n)):
                    maps.append([design,dec,i,j,int(n[i,j]),format(mass[i,j],'.12g'),format(cost[i,j],'.12g')])
    path=DATA/'error_map_bins.csv'
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['design','decoder','x','y','draws','mass','contribution'])
        w.writerows(maps)
    print('Checked 12 joint scores, three tied scores, their intervals and all count contributions.')
    print('Saved',len(maps),'occupied cells to',path.name)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--library',type=Path,help='Compiled pair_layer library, default beside the script')
    LIB=parser.parse_args().library
    main()
