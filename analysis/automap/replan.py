import sys,json,numpy as np;sys.path.insert(0,'ros2_ws/src/arena_nav/arena_nav')
import planner;from explore import Explorer,patches
L=json.load(open(sys.argv[1]));d=np.array(L['d'],np.int8).reshape(L['h'],L['w']);o=L['o'];p=L['pose'];print('pose',p)
for hard in (planner.HARD,planner.TIGHT):
    g=planner.Grid(d,L['res'],o,hard=hard);c,par=planner.search(g,p[:2]);s=g.rc(*p[:2])
    print('hard',hard,'start cell unk',g.unk[s],'reachable cells',len(c),'ok',sum(bool(g.ok[k]) for k in c),'choose',Explorer().choose(g,c,par,d,L['res'],o,start_xy=p[:2],extra=[],big_only=hard==planner.HARD,only_extra=False))
print('patches',len(patches(d,L['res'],o)))
r,cc=g.rc(*p[:2])
for y in range(min(r+36,d.shape[0]-1),max(r-37,-1),-2): print(''.join('R' if abs(y-r)<2 and abs(x-cc)<2 else {-1:' ',0:'.'}.get(int(d[y,x]),'#') for x in range(max(0,cc-36),min(d.shape[1],cc+60))))
