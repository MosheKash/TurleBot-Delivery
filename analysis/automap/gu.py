import sys,json;sys.path.insert(0,'ros2_ws/src/slam_tools/slam_tools')
from map_complete import Supervisor
for N in(4,5,6,7):
    o=None;j=json.load(open(f'data/slam/20261203_drift/j{N}.json'));s=Supervisor(dict(timeout_s=1200,stale_s=45,edges_s=150));t0=j[0][0];done=None;first=None
    for t,n,v in j:
        if n=='/slam/map_status':
            r=json.loads(v)
            if r['state']!='mapping': break
            s.update(t-t0,dict(complete=r['complete'],reasons=r['reasons'],frontiers=r['frontiers']),False,1)
            if s.result['complete'] and done is None: done=t-t0
    print('run',N,'would complete at',done and round(done),'recording had',len(j) and round(j[-1][0]-t0))
