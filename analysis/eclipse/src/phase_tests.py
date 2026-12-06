"""Fixed-shape eclipse tests with one common phase shift per time block."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import json,time
import numpy as np
from scipy.stats import beta
from analyze import ROOT,OUT,wave,T0,linear,integrated_wave

def block_test(path,days,ntrial,seed):
 a=np.load(path);t,y,w,N,f,c=[a[k] for k in ['t','y','weights','N','frequency','coeff']];f=float(f);h=len(c)//2;sw=np.sqrt(w);A=N*sw[:,None];U,s,_=np.linalg.svd(A,full_matrices=False);rank=int(np.sum(s>s[0]*1e-12));Q=U[:,:rank];yw=y*sw;res=yw-Q@(Q.T@yw);H=integrated_wave(t,f,h,float(a["exposure_days"]))*sw[:,None];labels=np.floor((t-t.min())/days);_,ix=np.unique(labels,return_inverse=True);nb=ix.max()+1
 V=np.zeros((nb,2*h));D=np.zeros((nb,2*h,2*h));K=np.zeros((nb,2*h,rank))
 for b in range(nb):
  m=ix==b;V[b]=H[m].T@res[m];D[b]=H[m].T@H[m];K[b]=H[m].T@Q[m]
 def score(phase):
  phi=phase[:,:,None]*np.arange(1,h+1)[None,None,:];co=np.cos(phi);si=np.sin(phi);rot=np.empty((len(phase),nb,2*h));rot[:,:,::2]=c[::2]*co-c[1::2]*si;rot[:,:,1::2]=c[::2]*si+c[1::2]*co
  v=np.einsum('sbi,bi->s',rot,V);norm=np.einsum('sbi,bij,sbj->s',rot,D,rot,optimize=True);qn=rot.reshape(len(phase),-1)@K.reshape(nb*2*h,rank);norm-=np.sum(qn*qn,axis=1)
  return np.maximum(v,0)**2/np.maximum(norm,1e-30)
 obs=float(score(np.zeros((1,nb)))[0]);temp=integrated_wave(t,f,h,float(a["exposure_days"]))@c;c0,_,_=linear(N,y,1/sw);c1,bb,_=linear(np.column_stack([N,temp]),y,1/sw);expected=c0-c1 if bb[-1]>0 else 0;assert abs(obs-expected)<1e-7*max(1,abs(expected)),(obs,expected)
 rng=np.random.default_rng(seed);exceed=0;starttime=time.time()
 for start in range(0,ntrial,1000):
  sims=score(rng.uniform(0,2*np.pi,(min(1000,ntrial-start),nb)));exceed+=int(np.sum(sims>=obs))
  if (start+1000)%200000==0:print(path.name,days,start+1000,'trials',exceed,'exceedances',round(time.time()-starttime,1),'seconds',flush=True)
 return {'input':path.name,'block_days':days,'blocks':int(nb),'trials':ntrial,'exceedances':exceed,'p_mc':(exceed+1)/(ntrial+1),'upper_95':float(beta.ppf(.95,exceed+1,ntrial-exceed)),'observed_delta_weighted_ss':obs,'template_scale':float(bb[-1]),'positive_scale_only':True}
def main():
 out=[]
 for sec in [74,14,40]:
  for days in [1,2]:
   out.append(block_test(OUT/f'tess_s{sec}_test_input.npz',days,1000000 if sec==74 else 200000,7100+sec+days));(OUT/'phase_tests.json').write_text(json.dumps(out,indent=2));print(out[-1],flush=True)
if __name__=='__main__':main()
