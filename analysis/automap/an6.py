import json,sys,yaml,numpy as np,cv2,collections
N=sys.argv[1];sys.path.insert(0,'ros2_ws/src/house_vision')
from house_vision.hsv_detector import detector_from_params
det=detector_from_params(yaml.safe_load(open('ros2_ws/src/semantic_map/config/house_vision_tuned.yaml'))['house_detector']['ros__parameters'])
j=json.load(open(f'data/slam/20261203_drift/j{N}.json'));c=np.load(f'data/slam/20261203_drift/cam{N}.npz');d=np.load(f'data/slam/20261203_drift/drive{N}.npz');o=d['odom'];t0=o[0,0]
p=lambda t:[round(float(np.interp(t,o[:,0],o[:,k])),2) for k in(1,2)]
print('dur %.0f path %.1f m'%(o[-1,0]-t0,np.hypot(*np.diff(o[:,1:3],axis=0).T).sum()));last={}
for t,n,v in j:
    if n=='/arena/status': a=json.loads(v);k=('A',a['poll'],a['why'],a['mode'] if a['view']['active'] or N=='x' else '',json.dumps([(round(q['x'],2),round(q['y'],2),q.get('sides'),q.get('why')) for q in a['view']['viewed']+a['view']['skipped']]))
    elif n=='/slam/map_status':
        a=json.loads(v);k=('M',a['state'],a['complete'],a['reason'],str(a['reasons'])[:80] if a['state']!='mapping' else [f"{r[:12]}" for r in a['reasons']][:2])
    elif n=='/semantic_map/houses': k=('H',[(h['color'],round(h['x'],1),round(h['y'],1)) for h in json.loads(v)])
    elif n in('/slam/frozen','/drive/manual','/arena/explore','/slam/map_reset'): k=(n,v)
    else: continue
    if last.get(k[0])!=k: last[k[0]]=k;print('%.1f'%(t-t0),str(k)[:420],p(t))
B=[]
for i in range(len(c['img_t'])):
    im=cv2.imdecode(c['img'][c['off'][i]:c['off'][i+1]],1)
    for x in det.detect(im): B.append((c['img_t'][i]-t0,x.color,x.x,x.y,x.width,x.height))
print(collections.Counter(b[1] for b in B));print('blue',[(round(b[0]),)+b[2:] for b in B if b[1]=='blue'][:20])
