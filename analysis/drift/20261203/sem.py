import sys,numpy as np,cv2
sys.path.insert(0,'ros2_ws/src/semantic_map');from semantic_map import core
from collections import Counter
S=sys.argv[1]
c=np.load('data/slam/20261203_drift/cam2.npz');d=np.load('data/slam/20261203_drift/drive2.npz');G=np.load('data/slam/20261203_drift/gt_grow.npy');o=d['odom'];t0=o[0,0];yu=np.unwrap(o[:,3]);ht=c['h_t']-t0;it=c['img_t']-t0
hc=c['h_color'];hi=c['h_i'];hb=c['h_box'];print(Counter(hc.tolist()))
w=np.interp(ht,o[1:,0]-t0,np.abs(np.gradient(yu[1:],o[1:,0])))
for i in sorted(set(hi)): 
    b=[(hc[k],hb[k].round().astype(int).tolist()) for k in np.where(hi==i)[0]]
    if i%4==0 or len(b)>1: print('t %.1f w %.2f'%(ht[i],w[i]),b)
print('slow(<.2) frames t>105:',((w<.2)&(ht>105)).sum(),'with boxes',len(set(hi)&set(np.where((w<.2)&(ht>105))[0])))
sel=[2,60,108,112,116,120,124,128,132,136,140,144,150,156,162,168,174,180];tiles=[]
for t in sel:
    k=int(np.argmin(abs(it-t)));im=cv2.imdecode(c['img'][c['off'][k]:c['off'][k+1]],1);j=int(np.argmin(abs(ht-it[k])))
    for q in np.where(hi==j)[0]:
        x,y,ww,hh=hb[q].astype(int);cv2.rectangle(im,(x,y),(x+ww,y+hh),(255,0,255),3);cv2.putText(im,hc[q],(x,y-4),0,.8,(255,0,255),2)
    cv2.putText(im,'%ds'%t,(8,30),0,1,(0,255,255),2);tiles.append(cv2.resize(im,(320,240)))
cv2.imwrite(S+'/mont.png',np.vstack([np.hstack(tiles[i:i+6]) for i in range(0,18,6)]))
