"""Scan-to-growing-map localization of drive2; no SLAM. Closure is checked separately against a start-only reference."""
import numpy as np
from scipy.ndimage import distance_transform_edt,map_coordinates
from scipy.optimize import least_squares
d=np.load('data/slam/20261203_drift/drive2.npz');o=d['odom'];t0=o[0,0];ot=o[:,0]-t0;yu=np.unwrap(o[:,3]);fm=d['fix_meta'];R=d['fix_R'];st=fm[:,0]-t0
A=fm[0,1]+np.arange(1440)*fm[0,2];L=-.030;res=.01;LO=np.array([-3.5,-3.5]);N=700
def P(k):
    r=R[k];ok=np.isfinite(r)&(r>.15)&(r<3.5);return np.c_[r[ok]*np.cos(A[ok]),r[ok]*np.sin(A[ok])]
def tr(p,v):
    c,s=np.cos(v[2]),np.sin(v[2]);return np.c_[c*p[:,0]-s*p[:,1]+v[0],s*p[:,0]+c*p[:,1]+v[1]]
def lid(t):
    x,y,h=(np.interp(t,ot,q) for q in (o[:,1],o[:,2],yu));return np.array([x+L*np.cos(h),y+L*np.sin(h),h])
def field(pts):
    oc=np.ones((N,N),bool);ij=((pts-LO)/res).astype(int);ij=ij[((ij>=0)&(ij<N)).all(1)];oc[ij[:,0],ij[:,1]]=False;return distance_transform_edt(oc)*res
def look(E,q): return map_coordinates(E,((q-LO)/res-.5).T,order=1,mode='nearest')
def match(E,p,v0):
    r=least_squares(lambda v:look(E,tr(p,v)),v0,loss='cauchy',f_scale=.015,x_scale=[.02,.02,.03],max_nfev=40,diff_step=1e-4);return r.x
still=[k for k in range(len(st)) if 2<st[k]<50]
ref0=np.vstack([tr(P(k),lid(st[k])) for k in still[::4]])
def rel(a,b):  # b expressed in a
    c,s=np.cos(a[2]),np.sin(a[2]);dx=b[:2]-a[:2];return np.array([c*dx[0]+s*dx[1],-s*dx[0]+c*dx[1],b[2]-a[2]])
def comp(a,u):
    c,s=np.cos(a[2]),np.sin(a[2]);return np.array([a[0]+c*u[0]-s*u[1],a[1]+s*u[0]+c*u[1],a[2]+u[2]])
def run(grow):
    ref=[ref0];E=field(ref0);out=[];pv=None;po=None;last=None
    for k in range(0,len(st),2):
        ol=lid(st[k]);v0=ol if pv is None else comp(pv,rel(po,ol))
        p=P(k)[::2];v=match(E,p,v0);e=look(E,tr(p,v));inl=(e<.03).mean();med=np.median(e)*1e3
        if inl<.35: v=v0
        out.append((st[k],*v,inl,med,(e[e<.05]).mean()*1e3));pv,po=v,ol
        if grow and inl>.5 and (last is None or np.hypot(*(v[:2]-last[:2]))>.08 or abs(v[2]-last[2])>.35) and st[k]>105:
            ref.append(tr(P(k),v));E=field(np.vstack(ref));last=v.copy()
    return np.array(out),len(ref),E
G,nk,Eg=run(True);S,_,_=run(False);np.save('gt_grow.npy',G)
m=d['m2o'];mt=m[:,0]-t0;my=np.unwrap(m[:,3]);i=lambda t,a,b:np.degrees(np.interp(t,a,b))
print('keyframes',nk);print('   t  inl  med mm | odom-G slam-G | growing vs start-only yaw  (start-only inl med)')
for lo in list(range(56,104,16))+list(range(104,186,4)):
    q=(G[:,0]>=lo)&(G[:,0]<lo+4);t=G[q,0];y=np.degrees(G[q,3]);od=i(t,ot,yu)
    print('%4d %.2f %5.1f | %+6.2f %+6.2f | %+6.2f  (%.2f %.1f)'%(lo,np.median(G[q,4]),np.median(G[q,5]),np.median(od-y),np.median(od+i(t,mt,my)-y),np.median(np.degrees(S[q,3])-y),np.median(S[q,4]),np.median(S[q,5])))
print('--- closure: start-only reference, wide search ---')
E0=field(ref0)
for tq in (104,165,168,171,174,177,180,184):
    k=int(np.argmin(abs(st-tq)));p=P(k)[::2];g=G[np.argmin(abs(G[:,0]-tq)),1:4];c=[]
    for dy in np.radians(np.arange(-24,24.1,4)):
        for dx in (-.12,0,.12):
            for dz in (-.12,0,.12):
                v=match(E0,p,g+[dx,dz,dy]);e=look(E0,tr(p,v));c.append((np.minimum(e,.05).mean()*1e3,np.degrees(v[2]-g[2]),np.hypot(*(v[:2]-g[:2]))*100,(e<.03).mean()))
    c.sort();b=c[0];alt=[x for x in c if abs(x[1]-b[1])>2]
    print('t %3d best: yaw vs growing %+.2f deg, %.1f cm, cost %.1f mm inl %.2f | odom err %+.2f slam err %+.2f | next distinct: %s'%(tq,b[1],b[2],b[0],b[3],i(st[k],ot,yu)-np.degrees(g[2])-b[1],i(st[k],ot,yu)+i(st[k],mt,my)-np.degrees(g[2])-b[1],('%+.1f deg cost %.1f'%(alt[0][1],alt[0][0])) if alt else 'none'))
