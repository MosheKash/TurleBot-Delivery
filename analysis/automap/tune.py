import sys,copy,yaml,numpy as np,cv2,collections
sys.path.insert(0,'ros2_ws/src/house_vision')
from house_vision.hsv_detector import detector_from_params
Y=yaml.safe_load(open('ros2_ws/src/semantic_map/config/house_vision_tuned.yaml'))['house_detector']['ros__parameters']
def load(N):
    c=np.load(f'data/slam/20261203_drift/cam{N}.npz');o=np.load(f'data/slam/20261203_drift/drive{N}.npz')['odom'];t=c['img_t']-o[0,0];return t,[lambda i,c=c:cv2.imdecode(c['img'][c['off'][i]:c['off'][i+1]],1)][0]
t,get=load(7);at=lambda q:get(int(np.argmin(abs(t-q))))
R={'blue':[(13.2,(155,30,300,260)),(20.2,(265,20,420,290)),(42,(8,20,110,290)),(50,(125,20,350,330)),(119.5,(445,20,630,400)),(149,(135,20,310,300)),(253,(380,20,540,340)),(297,(330,20,630,460))],
   'green dark':[(127,(350,40,630,460)),(63,(525,30,635,340)),(20.2,(0,60,18,270))],'green lit':[(127,(20,60,130,440)),(63,(400,60,500,330)),(278,(10,20,120,300))]}
for bl in(5,15,25):
    for k,v in R.items():
        a=[]
        for q,(x0,y0,x1,y1) in v:
            g=cv2.resize(at(q),(320,240),interpolation=3);g=cv2.GaussianBlur(g,(bl,bl),0);a.append(cv2.cvtColor(g,cv2.COLOR_BGR2HSV)[y0//2:y1//2,x0//2:x1//2].reshape(-1,3))
        print('blur',bl,k,'2/25/50/75/98:',np.percentile(np.concatenate(a),[2,25,50,75,98],axis=0).astype(int).tolist())
V={}
for nm,bl,blue,green in(('now',5,None,None),('A',15,dict(hue=[70,124],s_min=30,v_min=18,v_max=70),dict(hue=[42,69],s_min=60,v_min=22,v_max=140)),('B',15,dict(hue=[73,124],s_min=30,v_min=18,v_max=70),dict(hue=[42,72],s_min=60,v_min=22,v_max=140)),('C',25,dict(hue=[73,124],s_min=30,v_min=18,v_max=70),dict(hue=[42,72],s_min=60,v_min=22,v_max=140))):
    y=copy.deepcopy(Y);y['blur']=bl
    if blue: y['blue'],y['green']=blue,green
    det=detector_from_params(y);out={}
    for N in(5,6,7):
        tt,gt=load(N);n=collections.Counter();ov=0;big=0
        for i in range(0,len(tt),2):
            D=det.detect(gt(i));n.update({x.color for x in D})
            for p in D:
                for q in D:
                    if p.color=='blue' and q.color=='green' and min(p.x+p.width,q.x+q.width)-max(p.x,q.x)>.4*min(p.width,q.width): ov+=1
        out[N]=(dict(n),'blue/green overlaps',ov)
    print(nm,out)
