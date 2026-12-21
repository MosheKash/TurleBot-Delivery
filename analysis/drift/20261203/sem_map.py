import sys,numpy as np,cv2,json
S=sys.argv[1];sys.path[:0]=['ros2_ws/src/house_vision','ros2_ws/src/semantic_map']
from house_vision.hsv_detector import HsvDetector; from house_vision.color_classifier import parse_color
from semantic_map import core; from collections import Counter
c=np.load('data/slam/20261203_drift/cam2.npz');d=np.load('data/slam/20261203_drift/drive2.npz');G=np.load('data/slam/20261203_drift/gt_grow.npy');o=d['odom'];t0=o[0,0];yu=np.unwrap(o[:,3]);it=c['img_t']-t0;fm=d['fix_meta'];R=d['fix_R'];st=fm[:,0]-t0;A=np.arange(1440)*np.pi/720
CUR=dict(red=dict(hue=[0,15,170,179],s_min=110,v_min=30,v_max=95),green=dict(hue=[42,76],s_min=55,v_min=25,v_max=100),blue=dict(hue=[77,124],s_min=40,v_min=20,v_max=90),purple=dict(hue=[125,179,0,4],s_min=35,s_max=105,v_min=20,v_max=80))
import copy
T1=copy.deepcopy(CUR);T1['red']=dict(hue=[0,11,170,179],s_min=150,v_min=25,v_max=95);T1['purple']=dict(hue=[125,179,0,9],s_min=35,s_max=145,v_min=20,v_max=80)
T2=copy.deepcopy(T1);T2['blue']=dict(hue=[66,124],s_min=40,v_min=8,v_max=24);T2['green']=dict(hue=[42,76],s_min=55,v_min=25,v_max=100)
imgs=[cv2.imdecode(c['img'][c['off'][k]:c['off'][k+1]],1) for k in range(len(it))]
w=np.interp(it,o[1:,0]-t0,np.gradient(yu[1:],o[1:,0]))
def run(tab,area=.003,name=''):
    det=HsvDetector([parse_color(n,**v) for n,v in tab.items()],min_area_frac=area,horizon_frac=.5)
    return [[(x.color,x.x,x.y,x.width,x.height) for x in det.detect(im)] for im in imgs]
def tf(v,pts): return core.transform(pts,v)
def sem(dets,cam,step=1,wmax=.2,use=lambda t:t>105):
    votes=core.VoteGrid(8.0);used=0
    lp=lambda t:np.array([np.interp(t,G[:,0],G[:,1]),np.interp(t,G[:,0],G[:,2]),np.interp(t,G[:,0],G[:,3])])
    for k in range(0,len(it),step):
        if not use(it[k]) or abs(w[k])>wmax: continue
        q=int(np.argmin(abs(st-it[k])))
        if abs(st[q]-it[k])>.12: continue
        r=R[q];ok=np.isfinite(r)&(r>.15)&(r<3.5);pl=np.c_[r[ok]*np.cos(A[ok]),r[ok]*np.sin(A[ok])]
        L=lp(st[q]);B=lp(it[k])   # lidar pose -> base (lidar 3 cm behind base)
        pm=tf(L,pl);base=np.array([B[0]+.03*np.cos(B[2]),B[1]+.03*np.sin(B[2]),B[2]])
        cs,sn=np.cos(-base[2]),np.sin(-base[2]);dd=pm-base[:2];pb=np.c_[cs*dd[:,0]-sn*dd[:,1],sn*dd[:,0]+cs*dd[:,1]]
        votes.add(pm,core.vote_points(pb,[(core.COLORS.index(b[0]),b[1],b[3]) for b in dets[k]],cam));used+=1
    return votes,used
# occupancy map from growing-truth poses
import itertools
def grid():
    res=.01;n=420;lo=-2.1;H=np.zeros((n,n));M=np.zeros((n,n))
    for q in range(0,len(st),4):
        if st[q]>50 and st[q]<105: continue
        L=np.array([np.interp(st[q],G[:,0],G[:,i]) for i in (1,2,3)]);r=R[q];ok=np.isfinite(r)&(r<3.5)&(r>.15);a=A[ok];pm=tf(L,np.c_[r[ok]*np.cos(a),r[ok]*np.sin(a)])
        ij=((pm-lo)/res).astype(int);m=(ij>=0).all(1)&(ij<n).all(1);H[ij[m,1],ij[m,0]]+=1
        for f in np.arange(0,1,.02):
            p=L[:2]+(pm-L[:2])*f;ij=((p-lo)/res).astype(int);m=(ij>=0).all(1)&(ij<n).all(1);M[ij[m,1],ij[m,0]]+=1
    g=np.full((n,n),-1,np.int8);g[M>0]=0;g[(H>=3)&(H>.1*(H+M*.1))]=100;return g,res,(lo,lo)
if __name__=='__main__':
    g,res,org=grid();seed=(int((0-org[1])/res),int((0-org[0])/res))
    cam=core.Camera()
    for nm,tab in (('current',CUR),('red/purple fix',T1),('+dark blue',T2)):
        D=run(tab);n=Counter(b[0] for x in D for b in x);tl={c_:[round(float(it[k]),0) for k,x in enumerate(D) if any(b[0]==c_ for b in x)] for c_ in core.COLORS}
        v,u=sem(D,cam);lab=core.classify(g,res,org,v,seed);hl=core.house_list(lab,res,org)
        print('==',nm,'boxes',dict(n),'frames used',u);print({k:(len(x),sorted(set(int(q) for q in x))[:25]) for k,x in tl.items()})
        for h in hl: print('   ',{k:(round(float(q),2) if not isinstance(q,str) else q) for k,q in h.items()})
        col=np.full(g.shape+(3,),(200,200,200),np.uint8);col[g==0]=255
        for l,cc in ((1,(120,120,120)),(2,(0,0,0)),(3,(0,200,255)),(10,(0,0,255)),(11,(0,160,0)),(12,(255,0,0)),(13,(200,0,160))): col[lab==l]=cc
        cv2.imwrite(S+'/sem_%s.png'%nm.split()[0].replace('/','_').replace('+',''),cv2.resize(col[::-1],(630,630),interpolation=0))
