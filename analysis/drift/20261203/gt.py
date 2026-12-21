import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.optimize import minimize
d=np.load('data/slam/20261203_drift/drive2.npz');o=d['odom'];t0=o[0,0];ot=o[:,0]-t0;yu=np.unwrap(o[:,3]);fm=d['fix_meta'];R=d['fix_R'];st=fm[:,0]-t0
A=fm[0,1]+np.arange(1440)*fm[0,2];L=-.032
def P(k):
    r=R[k];ok=np.isfinite(r)&(r>.15)&(r<4);return np.c_[r[ok]*np.cos(A[ok]),r[ok]*np.sin(A[ok])]
def lid(t):
    x,y,h=(np.interp(t,ot,q) for q in (o[:,1],o[:,2],yu));return np.array([x+L*np.cos(h),y+L*np.sin(h),h])
def tr(p,v):
    c,s=np.cos(v[2]),np.sin(v[2]);return np.c_[c*p[:,0]-s*p[:,1]+v[0],s*p[:,0]+c*p[:,1]+v[1]]
res=.005
class Ref:
    def __init__(s,pts):
        s.lo=pts.min(0)-.5;s.sh=((pts.max(0)+.5-s.lo)/res).astype(int)+1
        o_=np.ones(s.sh,bool);ij=((pts-s.lo)/res).astype(int);o_[ij[:,0],ij[:,1]]=False;s.e=distance_transform_edt(o_)*res
    def c(s,q,cap):
        ij=np.clip(((q-s.lo)/res).astype(int),0,s.sh-1);return np.minimum(s.e[ij[:,0],ij[:,1]],cap).mean()
still=[k for k in range(len(st)) if 2<st[k]<50]
ref=Ref(np.vstack([tr(P(k),lid(st[k])) for k in still[::4]]))
out=[];corr=np.zeros(3) # world correction applied to odom lidar pose
def apply(v,c):
    cs,sn=np.cos(c[2]),np.sin(c[2]);return np.array([cs*v[0]-sn*v[1]+c[0],sn*v[0]+cs*v[1]+c[1],v[2]+c[2]])
for k in range(0,len(st),3):
    p=P(k)[::2];v0=apply(lid(st[k]),corr);best=None
    for cap in (.15,.04):
        f=lambda v:ref.c(tr(p,v),cap)
        for dy in ((-.06,0,.06) if cap==.15 else (0,)):
            b=v0+[0,0,dy] if cap==.15 else best.x
            s=np.array([b,b+[.03,0,0],b+[0,.03,0],b+[0,0,.04]]) if cap==.15 else np.array([b,b+[.008,0,0],b+[0,.008,0],b+[0,0,.01]])
            r=minimize(f,b,method='Nelder-Mead',options=dict(initial_simplex=s,maxiter=80,xatol=1e-4,fatol=1e-6))
            if cap==.04: best=r
            elif best is None or r.fun<best.fun: best=r
        if cap==.15: pass
    v=best.x;fr=ref.c(tr(p,v),.04);od=lid(st[k])
    out.append([st[k],*v,fr*1e3])
    if fr<.012:
        h=v[2]-od[2];c,s=np.cos(h),np.sin(h);corr=np.array([v[0]-(c*od[0]-s*od[1]),v[1]-(s*od[0]+c*od[1]),h])
out=np.array(out);np.save('gt2.npy',out)
m=d['m2o'];mt=m[:,0]-t0;my=np.unwrap(m[:,3]);i=d['imu'];j=d['js'];wy=(j[:,2]-j[0,2]-j[:,1]+j[0,1])*.033/.16
g=lambda a,tt,y:np.degrees(np.interp(a,tt,y))
print('   t   resid  GTyaw  odom-GT  slam-GT  wheel-GT  imu-GT')
T=out[:,0];Y=np.degrees(out[:,3])
for lo in range(0,185,4):
    q=(T>=lo)&(T<lo+4)
    e=lambda z:np.median(z[q]-Y[q])
    od=g(T,ot,yu);print('%4d %6.1f %8.1f %+7.2f %+7.2f %+7.2f %+7.2f'%(lo,np.median(out[q,4]),np.median(Y[q]),e(od),e(od+g(T,mt,my)),e(g(T,j[:,0]-t0,wy)),e(g(T,i[:,0]-t0,np.unwrap(i[:,1]-i[0,1])))))
