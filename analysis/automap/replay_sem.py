import sys,numpy as np,cv2;sys.path[:0]=['ros2_ws/src/slam_tools/test','ros2_ws/src/semantic_map']
import rebuild_maps as rm
rm.D='data/slam/20261203_drift'
from semantic_map import core
d=rm.load('drive4');o=d['odom'];t0=o[0,0];c=np.load(rm.D+'/cam4.npz');ht,hk,hc,hb=c['h_t'],c['h_i'],c['h_color'],c['h_box']
fm=d['fix_meta'];R=d['fix_R'];st=fm[:,0];P=rm.poses(d,'odom');yu=np.unwrap(o[:,3]);A=np.arange(1440)*np.pi/720
op=lambda t:np.array([np.interp(t,o[:,0],q) for q in(o[:,1],o[:,2],yu)])
B=rm.Builder();V=core.VoteGrid(8.0);cam=core.Camera();last=None;q=0;nextp=t0+100;stats=[0,0]
F=sorted([(t,k) for k,t in enumerate(ht)])
for t,k in F:
    while q<len(st) and st[q]<=t:
        p=P[q]
        if last is None or np.hypot(*(p[:2]-last[:2]))>=.05 or abs(p[2]-last[2])>=.1: B.add(p,R[q]);last=p
        q+=1
    s=int(np.argmin(abs(st-t)))
    if abs(st[s]-t)<=.12:
        a=op(t);b=op(t-.1)
        if abs(a[2]-b[2])/.1<=.2:
            r=R[s];ok=np.isfinite(r)&(r>.15)&(r<3.5);ps=P[s];pl=np.c_[-.032+r[ok]*np.cos(A[ok]),r[ok]*np.sin(A[ok])];pm=core.transform(pl,ps)
            cs,sn=np.cos(-a[2]),np.sin(-a[2]);dd=pm-a[:2];pb=np.c_[cs*dd[:,0]-sn*dd[:,1],sn*dd[:,0]+cs*dd[:,1]]
            V.add(pm,core.vote_points(pb,[(core.COLORS.index(x),w[0],w[2]) for x,w in zip(hc[hk==k],hb[hk==k])],cam));stats[0]+=1
        else: stats[1]+=1
    if t>=nextp:
        nextp+=(20 if t-t0<320 else 8);g=B.grid();seed=tuple(((a_:=op(t))[1::-1]-rm.ORG)//rm.RES for _ in[0])[0].astype(int);seed=(seed[0],seed[1])
        lab=core.classify(g,rm.RES,tuple(rm.ORG),V,seed);sv=V.sample(g.shape,rm.RES,tuple(rm.ORG));body=core.solid_bodies(g,rm.RES,seed)
        y,x=np.mgrid[:g.shape[0],:g.shape[1]];X=rm.ORG[0]+x*.01;Y=rm.ORG[1]+y*.01;m=(np.hypot(X-.31,Y+.30)<.17)&(g>=65);tv=sv[m].sum(0)
        tot=sv.sum(2);hv=(tot>=4)&(sv[:,:,1:].max(2)>.5*tot)&(g>=65)
        print('%5.0fs red-spot occ %d | voted-red cells %d | in closed body %d | final red %d | votes not/r/g/b/p %s || bodies %d; voted cells anywhere r/g/b/p %s; final %s'%(t-t0,m.sum(),(m&hv&(sv[:,:,1:].argmax(2)==0)).sum(),(m&(body>0)).sum(),(m&(lab==10)).sum(),np.round(tv),body.max(),[int((hv&(sv[:,:,1:].argmax(2)==i)).sum()) for i in range(4)],[int((lab==10+i).sum()) for i in range(4)]))
print('frames used/skipped turning',stats)
g=B.grid();im=np.full(g.shape+(3,),205,np.uint8);im[g==0]=255
for l,cc in((1,(0,0,0)),(2,(90,90,90)),(3,(43,90,139)),(10,(0,0,255)),(11,(0,160,0)),(12,(255,80,0)),(13,(200,0,160))): im[lab==l]=cc
cv2.imwrite("rep.png",cv2.resize(im[120:420,200:500][::-1],None,fx=3,fy=3,interpolation=0));sys.exit()
# detector coverage: brightness of near-black house faces
im=lambda k:cv2.imdecode(c['img'][c['off'][k]:c['off'][k+1]],1)
for tt,(x0,y0,x1,y1),n in((71,(150,120,600,420),'red'),(178,(300,60,460,300),'green'),(95,(260,40,420,300),'purple/dark'),(0,(480,60,600,280),'dark left face')):
    h=cv2.cvtColor(im(int(np.argmin(abs(c['img_t']-t0-tt))))[y0:y1,x0:x1],cv2.COLOR_BGR2HSV);print(n,tt,'HSV median',np.median(h.reshape(-1,3),0))
