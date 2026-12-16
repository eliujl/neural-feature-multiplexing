"""A distributional lower bound on all shared positive gain tied heads, plus independent multistart fits."""
import csv
import sys
import numpy as np
from score_maps import SD, P, Sample
from score_refinement import sample
from verify_crossover import models, neural_error

G0 = .05176115997247969

from scipy.optimize import minimize
from scipy.special import ndtri
from scipy.stats import qmc
from itertools import combinations
def bound(w):
    # Give each output a freely adjustable intercept for every realization of all other features and noise.
    r=(w*w).sum(0)
    g=np.geomspace(1/r.max(),1/r.min(),100001)
    a=g[:,None]*r
    # Lower envelope on each interval by minimizing each monotone branch independently.
    low=(1-3*P/4)*np.maximum(0,1-a[1:])**2 + np.maximum(0,(a[:-1]-1)/(a[:-1]+1))**2
    least=low.mean(1).min()
    values=np.where(a<=1,(1-3*P/4)*(1-a)**2,((a-1)/(a+1))**2)
    return least,values.mean(1).min()
def quadrature(extra):
    parts=[]
    for k in range(6):
        for j,idx in enumerate(combinations(range(5),k)):
            q=qmc.Sobol(k+2,scramble=True,seed=62132000+100*k+j).random_base2([10,10,9,7,6,6][k]+extra)
            x=np.zeros((len(q),5))
            x[:,idx]=q[:,:k]
            parts.append((x,ndtri(q[:,k:]),np.full(len(q),P**k*(1-P)**(5-k)/(len(q)*5*P/3))))
    return [np.concatenate(a) for a in zip(*parts)]
def fun(w,s,which):
    x,z,c=s
    h=x@w.T+SD*z
    if which is None:
        z=(h@w)/60
        def f(v):
            t=v[0]*z+v[1:]
            err=t.clip(min=0)-x
            grad=2*c[:,None]*err*(t>0)
            return (err**2).sum(1)@c,np.r_[(grad*z).sum(),grad.sum(0)]
    else:
        y=x[:,which]
        z=np.c_[h,np.ones(len(x))]
        def f(v):
            t=z@v
            err=t.clip(min=0)-y
            return (err*err)@c,2*((err*c)*(t>0))@z
    return f
def fit(w,s,t,idx):
    def run(f,x):
        return minimize(f,x,jac=True,method='L-BFGS-B',bounds=[(1e-8,None)]+[(None,None)]*5 if idx is None else None,
                        options=dict(ftol=1e-14,gtol=1e-9,maxiter=400,maxls=55))
    if idx is None:
        initial=[np.r_[60*G0,np.zeros(5)]]
        initial.extend(np.r_[gain,np.full(5,v)] for gain in [.25,.6,1.,1.7,3,10,30] for v in [-.15,-.05,0,.025])
    else:
        v=w[:,idx]
        perp=np.array([-v[1],v[0]])
        initial=[np.r_[G0*v,0.],np.r_[G0*v,-.05],np.r_[0.,0.,P/2]]
        initial.extend(np.r_[(v+a*perp)/(v@v),-.01] for a in [-6,-2,-.5,0,.5,2,6])
        for k in range(5):
            if k==idx:continue
            if abs(perp@w[:,k]) < 1e-10:continue
            z=(v@w[:,k])/(perp@w[:,k])
            if abs(z)<40:initial.append(np.r_[(v-z*perp)/(v@v),-.01])
    f=fun(w,s,idx)
    opt=sorted([run(f,x) for x in initial],key=lambda a:a.fun)
    selected=[]
    for u in opt:
        if not any(np.linalg.norm(u.x-v)<1.e-4 for v in selected):selected.append(u.x)
        if len(selected)>=3:break
    f=fun(w,t,idx)
    r=min([run(f,x) for x in selected],key=lambda a:a.fun)
    return r,len(opt)
def main():
    # The two Sobol grids are nested. Neither uses the test draws.
    s, t = quadrature(0), quadrature(3)
    tests = dict(figure=sample(5), fresh=Sample(5,[12288,131072,393216,65536,8192,4096],63847000))
    names = ['tms','original','expanded','refined','untied_120k']
    matrices = models()
    out = None
    for j in [0,1,2,3,4,9,14,19,24]:
        w = matrices[j]
        lower, _ = bound(w)
        result = [fit(w,s,t,i) for i in [None,0,1,2,3,4]]
        tied = result[0][0].x
        free = np.stack([r.x for r,n in result[1:]]).T
        heads = {'tied':[np.log(tied[0]/60),tied[1:]], 'untied':[free[:2],free[2]]}
        for kind, head in heads.items():
            used = result[:1] if kind=='tied' else result[1:]
            scores = {label:draws.score(neural_error(draws,w,head,kind)) for label,draws in tests.items()}
            record = dict(model=names[j%5],rep=j//5,decoder=kind,
                          starts=sum(n for r,n in used),success=all(r.success for r,n in used),
                          points=len(t[0]),fit_D=sum(r.fun for r,n in used),
                          lower=lower if kind=='tied' else '',**scores)
            if out is None:
                out = csv.DictWriter(sys.stdout,record.keys(),lineterminator='\n')
                out.writeheader()
            out.writerow(record)
            sys.stdout.flush()


if __name__ == '__main__':
    main()
