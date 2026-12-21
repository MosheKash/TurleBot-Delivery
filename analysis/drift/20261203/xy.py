import sys
exec(open(sys.argv[2]).read().split("still_end =")[0]); ws=w_at
from scipy.optimize import minimize
def f3(p,c):
    def g(v):
        cs,sn=np.cos(v[0]),np.sin(v[0]);q=p-c
        return err(np.c_[cs*q[:,0]-sn*q[:,1],sn*q[:,0]+cs*q[:,1]]+c+v[1:3])
    best=None
    for y0 in np.radians((-2,0,2)):
        for dx in (-.02,0,.02):
            for dy in (-.02,0,.02):
                s=np.array([[y0,dx,dy],[y0+.02,dx,dy],[y0,dx+.008,dy],[y0,dx,dy+.008]])
                r=minimize(g,s[0],method='Nelder-Mead',options=dict(initial_simplex=s,maxiter=90,xatol=1e-4,fatol=1e-6))
                if best is None or r.fun<best.fun: best=r
    return best.x,best.fun
spin=[k for k in range(npre,len(meta)) if abs(ws[k])>.25][::3]
end=[k for k in range(npre,len(meta)) if stamps[k]>ot[-1]-8 and abs(ws[k])<.01][-10:]
pre=list(range(0,npre,max(1,npre//5)))
def run(ks,m):
    o=[f3(*pts(k,m,0 if m=='none' else .0)) for k in ks];return np.array([[np.degrees(v[0]),v[1]*1e3,v[2]*1e3,e*1e3] for v,e in o])
print('pre ',np.median(run(pre,'none'),0));print('end ',np.median(run(end,'none'),0),'odom yaw end',np.degrees(yu[-1]-yu[0]))
G=run(spin,'rev');Y=np.degrees(np.interp(stamps[spin],ot,yu)-yu[0]);w=ws[spin]
print('n',len(spin),'yaw median %.2f mad %.2f resid %.2f'%(np.median(G[:,0]),np.median(abs(G[:,0]-np.median(G[:,0]))),np.median(G[:,3])))
for lo_,hi_ in ((-2.5,-1),(-1,0),(0,1),(1,2.5)):
    q=(w>lo_)&(w<=hi_);print('w',lo_,hi_,'n',q.sum(),'yaw/dx/dy/resid',np.median(G[q],0).round(2))
th=np.radians(Y)
for n,X in (('const',np.c_[np.ones_like(th)]),('net',np.c_[Y,np.ones_like(th)]),('sincos',np.c_[np.sin(th),np.cos(th),np.ones_like(th)])):
    print(n,[('%.2f'%(1-((v-X@np.linalg.lstsq(X,v,rcond=None)[0]).var()/v.var())),np.linalg.lstsq(X,v,rcond=None)[0].round(3)) for v in (G[:,0],G[:,1],G[:,2])])
