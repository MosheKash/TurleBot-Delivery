import numpy as np
from scipy.ndimage import distance_transform_edt
d=np.load('data/slam/20261203_drift/drive2.npz');rm=d['raw_meta'];n=d['raw_n'];rR=d['raw_R']
print('raw meta (stamp,amin,inc,scan_time) first',rm[:3,1:],'n',np.unique(n,return_counts=True))
cov=np.degrees(rm[:,2]*n);cov1=np.degrees(rm[:,2]*(n-1));print('inc*n deg: min/med/max',cov.min(),np.median(cov),cov.max(),' inc*(n-1)',np.median(cov1));print('amin',np.degrees(rm[:,1]).min(),np.degrees(rm[:,1]).max())
o=d['odom'];t0=o[0,0];ot=o[:,0]-t0;yu=np.unwrap(o[:,3]);gt=np.load('data/slam/20261203_drift/gt2.npy');fm=d['fix_meta'];R=d['fix_R'];st=fm[:,0]-t0
A=np.arange(1440)*2*np.pi/1440
# STILL test of sensor-frame angular distortion using the spin: for every pair of scans near the same place, direct angle tracking of range profile
spin=[k for k in range(len(st)) if 58<st[k]<98]
def prof(k):
    r=R[k];ok=np.isfinite(r)&(r<4);return np.interp(A,A[ok],r[ok],period=2*np.pi)
still=[k for k in range(len(st)) if 2<st[k]<50];M=np.median([prof(k) for k in still],0)
# local yaw estimate per sector: lidar yaw offset estimated separately from beams in 8 sensor sectors
from scipy.optimize import minimize
L=-.032
h0=np.interp(0,ot,yu);ref=np.vstack([np.c_[R[k][m]*np.cos(A[m]+h0),R[k][m]*np.sin(A[m]+h0)] for k in still[::4] for m in [np.isfinite(R[k])&(R[k]<4)]])
res=.0025;lo=ref.min(0)-.5;sh=((ref.max(0)+.5-lo)/res).astype(int)+1;oc=np.ones(sh,bool);ij=((ref-lo)/res).astype(int);oc[ij[:,0],ij[:,1]]=False;E=distance_transform_edt(oc)*res
def c(q):
    ij=np.clip(((q-lo)/res).astype(int),0,np.array(sh)-1);return np.minimum(E[ij[:,0],ij[:,1]],.04)
h=np.interp(st,gt[:,0],gt[:,3]);gx=np.interp(st,gt[:,0],gt[:,1]);gy=np.interp(st,gt[:,0],gt[:,2])
x0=np.median(gx[still]);y0=np.median(gy[still])
for lo_,hi_,nm in ((58,80,'right spin'),(82,97,'left spin')):
    row=[]
    for s in range(8):
        est=[]
        for k in [k for k in range(len(st)) if lo_<st[k]<hi_][::3]:
            m=np.isfinite(R[k])&(R[k]<4)&(A>=s*np.pi/4)&(A<(s+1)*np.pi/4)
            if m.sum()<15: continue
            g=np.radians(np.arange(-6,6.1,.25));a=A[m]+h[k];r=R[k][m]
            cost=[c(np.c_[r*np.cos(a+q)+gx[k]-x0,r*np.sin(a+q)+gy[k]-y0]).mean() for q in g];est.append(np.degrees(g[int(np.argmin(cost))]))
        row.append((s*45,round(float(np.median(est)),2)))
    print(nm,'residual yaw (deg) by sensor sector:',row)
