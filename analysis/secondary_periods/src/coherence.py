"""Blockwise phase randomization with nuisance terms refitted in each trial."""
import numpy as np
from scipy.stats import beta as betadist
from analysis import wave as trig, ls, T0 as CUT
FLOOR=.015
def regress(X,y,e):
    c,b,_=ls(X,y,e);return c,b

def block_test(t,y,e,N,f,block_days,ntrial,coeff=None,seed=81231):
    t,y,e,N=[np.asarray(x,dtype=np.float64) for x in [t,y,e,N]]
    w=1/(e*e+FLOOR*FLOOR);nw=N*np.sqrt(w)[:,None];Q=np.linalg.qr(nw,mode='reduced')[0]
    yw=y*np.sqrt(w);res=yw-Q@(Q.T@yw);S=trig(t,f,1)*np.sqrt(w)[:,None]
    ix=np.unique(np.floor((t-t.min())/block_days),return_inverse=True)[1];nb=ix.max()+1;k=Q.shape[1]
    V=np.zeros((nb,2));D=np.zeros((nb,2,2));K=np.zeros((nb,k,2))
    for b in range(nb):
        m=ix==b;V[b]=S[m].T@res[m];D[b]=S[m].T@S[m];K[b]=Q[m].T@S[m]
    def score(phi):
        n=len(phi);c=np.cos(phi);s=np.sin(phi);R=np.empty((n,nb,2,2));R[:,:,0,0]=c;R[:,:,0,1]=-s;R[:,:,1,0]=s;R[:,:,1,1]=c
        q=np.einsum('sbij,bi->sj',R,V,optimize=True)
        A=np.einsum('sbij,bik,sbkl->sjl',R,D,R,optimize=True)
        KK=np.einsum('bki,sbij->skj',K,R,optimize=True);A-=np.einsum('ski,skj->sij',KK,KK,optimize=True)
        if coeff is not None:return 2*(q@coeff)-np.einsum('i,sij,j->s',coeff,A,coeff,optimize=True)
        det=A[:,0,0]*A[:,1,1]-A[:,0,1]**2
        return (q[:,0]**2*A[:,1,1]+q[:,1]**2*A[:,0,0]-2*q[:,0]*q[:,1]*A[:,0,1])/det
    observed=float(score(np.zeros((1,nb)))[0]);rng=np.random.default_rng(seed);exceed=0
    c0,_=regress(N,y,e)
    if coeff is None:c1,_=regress(np.column_stack([N,trig(t,f,1)]),y,e)
    else:c1,_=regress(N,y-trig(t,f,1)@coeff,e)
    assert abs(observed-(c0-c1))<1e-5,(observed,c0-c1)
    for start in range(0,ntrial,2000):
        a=score(rng.uniform(0,2*np.pi,(min(2000,ntrial-start),nb)));exceed+=int(np.sum(a>=observed))
    return dict(block_days=block_days,nblocks=int(nb),simulations=ntrial,exceedances=exceed,p=(exceed+1)/(ntrial+1),upper95=float(betadist.ppf(.95,exceed+1,ntrial-exceed)),observed_gain=observed,free_secondary_phase=coeff is None)

