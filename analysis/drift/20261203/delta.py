import sys,numpy as np
src=open(sys.argv[2]).read().split("ws = w_at[spin]")[0]
exec(src); ws=w_at[spin]
print('turning scans',len(spin),'still yaw bias ref')
for dl in np.arange(-.06,.061,.01):
    F=np.array([fit(*pts(k,'rev',dl)) for k in spin]);y=np.degrees(F[:,1])
    s,ic=np.linalg.lstsq(np.c_[ws,np.ones_like(ws)],y,rcond=None)[0]
    L=(ws>1);Rr=(ws<-1)
    print('delta %+4.0f ms resid %.2f mm slope %+.2f intercept %+.2f  fastL %+.2f (n%d) fastR %+.2f (n%d)'%(dl*1e3,1e3*F[:,0].mean(),s,ic,np.median(y[L]),L.sum(),np.median(y[Rr]),Rr.sum()),flush=True)
# residual bias vs elapsed time
F=np.array([fit(*pts(k,'rev')) for k in spin]);y=np.degrees(F[:,1]);t=stamps[spin]-ot[0]
for q in np.array_split(np.arange(len(t)),8): print('t %.1f-%.1f w %+.2f yaw %+.2f'%(t[q[0]],t[q[-1]],np.median(ws[q]),np.median(y[q])))
