import sys
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.optimize import minimize
# drive: map sharpness & early/late, with lidar offset (lx,ly); odom-only poses, SHORT windows so heading drift hardly matters
exec(open(sys.argv[3]).read().split("def render")[0])
def P(k,lx,ly):
    t=fm[k,0];r=fR[k];ok=np.isfinite(r)&(r<3.5)&(r>.12)
    x,y,th=(np.interp(t,ot,q) for q in (ox,oy,yu))
    c,s=np.cos(th),np.sin(th);a=th+A[ok]
    return np.c_[x+c*lx-s*ly+r[ok]*np.cos(a),y+s*lx+c*ly+r[ok]*np.sin(a)]
ts=np.array([fm[k,0] for k in sel])
wins=[]
for w0 in np.arange(a,b,12):
    ks=[k for k,t in zip(sel,ts) if w0<=t-t0<w0+12]
    turn=np.interp(t0+w0+12,ot,np.r_[0,np.cumsum(abs(np.diff(yu)))])-np.interp(t0+w0,ot,np.r_[0,np.cumsum(abs(np.diff(yu)))])
    if turn>.5: wins.append(ks[::3])
print('turning windows',len(wins))
def occ(lx,ly): return sum(len(np.unique(np.floor(np.vstack([P(k,lx,ly) for k in w])/.01).astype(int),axis=0)) for w in wins)
g={}
for ly in np.arange(-.04,.0401,.01):
    print('ly %+.3f'%ly,[occ(lx,ly) for lx in (-.052,-.042,-.032,-.022,-.012)],flush=True)
print('per-window best ly (lx=-.032):')
for w in wins:
    v=[(len(np.unique(np.floor(np.vstack([P(k,-.032,ly) for k in w])/.01).astype(int),axis=0)),round(float(ly),3)) for ly in np.arange(-.04,.0401,.005)];print(min(v),end=' ')
print()
# spin: same parametrization, residual to still reference built with same offset
d=np.load('data/slam/20261201_drift/spin_rec.npz');npre=int(d['npre']);meta,R,NB,od=d['scan_meta'],d['ranges'],d['nbeams'],d['odom']
ot2,ox2,oy2,yw=od.T[:4];yu2=np.unwrap(yw)
def sp(k,lx,ly,still):
    st,am,inc,_,T=meta[k];nt=NB[k];n=min(nt,R.shape[1]);r=R[k,:n];an=am+np.arange(n)*inc
    t=st-(0 if still else 1)*np.arange(n)/max(nt-1,1)*T;ok=np.isfinite(r)&(r>.12)&(r<3.5)
    x,y,th=(np.interp(t[ok],ot2,q) for q in (ox2,oy2,yu2));c,s=np.cos(th),np.sin(th);aa=th+an[ok]
    return np.c_[x+c*lx-s*ly+r[ok]*np.cos(aa),y+s*lx+c*ly+r[ok]*np.sin(aa)]
W=np.interp(meta[:,0],ot2,np.gradient(yu2,ot2))
sk=[k for k in range(npre,len(meta)) if abs(W[k])>.25][::2]
def cost(v):
    ref=np.vstack([sp(k,v[0],v[1],True) for k in range(npre)]);res=.0025;lo=ref.min(0)-.5
    sh=((ref.max(0)+.5-lo)/res).astype(int)+1;o=np.ones(sh,bool);ij=((ref-lo)/res).astype(int);o[ij[:,0],ij[:,1]]=False;e=distance_transform_edt(o)*res
    tot=0
    for k in sk:
        q=sp(k,v[0],v[1],False);ij=np.clip(((q-lo)/res).astype(int),0,np.array(sh)-1);tot+=np.minimum(e[ij[:,0],ij[:,1]],.03).mean()
    return 1e3*tot/len(sk)
print('spin resid mm at nominal %.2f'%cost((-.032,0)))
print(min((cost((lx,ly)),round(float(lx),3),round(float(ly),3)) for lx in np.arange(-.052,-.011,.005) for ly in np.arange(-.03,.0301,.005)))
