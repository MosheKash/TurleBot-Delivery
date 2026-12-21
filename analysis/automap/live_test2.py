import sys,json,math,numpy as np;sys.path.insert(0,'ros2_ws/src/arena_nav/arena_nav')
from driver import Driver
L=json.load(open(sys.argv[1]));d0=np.array(L['d'],np.int8).reshape(L['h'],L['w']);cmd=[]
d=Driver(lambda a,b:cmd.append((a,b)),enabled=True,log=print);x,y,h=L['pose'];t=100.
r=np.array([np.nan if v is None else v for v in L['r']]);a=L['a0']+np.arange(r.size)*L['da'];k=np.isfinite(r);P=np.c_[-.032+r[k]*np.cos(a[k]),r[k]*np.sin(a[k])];h0=h
d.on_manual(t,False);d.step(t);d.explore();modes=[]
for i in range(400):
    t+=.1;d.on_manual(t,False);c,s=math.cos(h-h0),math.sin(h-h0);o=np.array([x-L["pose"][0],y-L["pose"][1]]);R0=np.array([[math.cos(h0),-math.sin(h0)],[math.sin(h0),math.cos(h0)]]);q=(P-o@R0)@np.array([[c,-s],[s,c]])
    d.on_map(d0,L['res'],L['o']);d.on_odom(t,x,y,h);d.on_pose(t,(x,y,h));d.on_scan(t,q);d.on_status(t,{'state':'mapping'});d.step(t)
    if not modes or modes[-1]!=d.mode: modes.append(d.mode)
    v,w=cmd[-1];h+=.1*w;x+=.1*v*math.cos(h);y+=.1*v*math.sin(h)
print("moved m",math.hypot(x-L["pose"][0],y-L["pose"][1]),"closest wall",np.hypot(q[:,0],q[:,1]).min());print(modes,'turned',math.degrees(h-h0),'max lin',max(abs(c[0]) for c in cmd),d.poll(),d.why)
