import sys
exec(open(sys.argv[2]).read().split("ws = w_at[spin]")[0]); ws=w_at[spin]
F=np.array([fit(*pts(k,'rev',.005)) for k in spin]);y=np.degrees(F[:,1]);t=stamps[spin]
Y=np.degrees(np.interp(t,ot,yu)-yu[0]); ab=np.degrees(np.interp(t,ot,np.r_[0,np.cumsum(abs(np.diff(yu)))]))
print('yaw range',Y.min(),Y.max(),'net end',np.degrees(yu[-1]-yu[0]))
def fitm(n,cols):
    X=np.c_[tuple(cols)+(np.ones_like(t),)];c,*_=np.linalg.lstsq(X,y,rcond=None);r=y-X@c
    print(n,c,'rms',r.std(),'R2',1-r.var()/y.var(),'se',np.sqrt(np.diag(np.linalg.inv(X.T@X))*r.var()))
fitm('const',());fitm('net yaw',(Y,));fitm('w',(ws,));fitm('net+abs+w',(Y,ab,ws));fitm('net+abs+w+t',(Y,ab,ws,t-t[0]))
th=np.radians(Y);fitm('net+sin/cos+w',(Y,np.sin(th),np.cos(th),ws));fitm('sin/cos only',(np.sin(th),np.cos(th)))
print('pre',np.median([np.degrees(fit(*pts(k,'none'))[1]) for k in range(npre)]),'end',[round(float(np.degrees(fit(*pts(k,'none'))[1])),2) for k in still_end], 'resid',[round(float(fit(*pts(k,'none'))[0]*1e3),1) for k in still_end][:4])
