"""Rosbag2 sqlite3 -> npz/json without ROS: db3_local.py bag.db3 outdir N (same keys as bag2npz2/cam2npz)."""
import sys,sqlite3,struct,json,math,numpy as np
class C:
    def __init__(s,b): s.b=b;s.p=4
    def g(s,f,n):
        s.p=4+-(-(s.p-4)//n)*n;v=struct.unpack_from('<'+f,s.b,s.p)[0];s.p+=n;return v
    u=lambda s:s.g('I',4)
    d=lambda s:s.g('d',8)
    f=lambda s:s.g('f',4)
    def s(s_):
        n=s_.u();v=s_.b[s_.p:s_.p+n-1].decode();s_.p+=n;return v
    def arr(s,t,n):
        k=s.u()
        if k: s.p=4+-(-(s.p-4)//n)*n
        v=np.frombuffer(s.b,t,k,s.p).copy();s.p+=k*n;return v
    def hdr(s): a=s.g('i',4);b=s.u();return a+b*1e-9,s.s()
yaw=lambda x,y,z,w:math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
db=sqlite3.connect(sys.argv[1]);T=dict(db.execute('select id,name from topics'));odom=[];m2o=[];fx=[];it=[];ib=[];J=[]
for i,t,b in db.execute('select topic_id,timestamp,data from messages order by timestamp'):
    n=T[i];c=C(b)
    if n=='/odom':
        h,_=c.hdr();c.s();x,y,_z=c.d(),c.d(),c.d();q=[c.d() for _ in range(4)]
        for _ in range(36): c.d()
        v=[c.d() for _ in range(6)];odom.append((h,x,y,yaw(*q),v[0],v[5]))
    elif n=='/tf':
        for _ in range(c.u()):
            h,f=c.hdr();ch=c.s();tr=[c.d() for _ in range(7)]
            if f=='map' and ch=='odom': m2o.append((h,tr[0],tr[1],yaw(*tr[3:])))
    elif n=='/scan_fixed':
        h,_=c.hdr();v=[c.f() for _ in range(7)];fx.append(((h,v[0],v[2],v[4]),c.arr('<f4',4)))
    elif n=='/camera/image/compressed':
        h,_=c.hdr();c.s();it.append(h);ib.append(c.arr('u1',1))
    elif n in('/arena/status','/slam/map_status','/semantic_map/houses','/slam/localizer_status'): J.append((t/1e9,n,c.s()))
    elif n in('/slam/frozen','/drive/manual'): J.append((t/1e9,n,bool(b[4])))
    elif n=='/cmd_vel': v=[c.d() for _ in range(6)];J.append((t/1e9,n,[v[0],v[5]]))
    elif n in('/slam/map_reset','/arena/explore'): J.append((t/1e9,n,1))
o,N=sys.argv[2:4];R=np.full((len(fx),1440),np.inf,np.float32)
for k,(m,r) in enumerate(fx): R[k,:len(r)]=r[:1440]
np.savez_compressed(f'{o}/drive{N}.npz',odom=odom,m2o=m2o,fix_meta=[m for m,_ in fx],fix_R=R)
np.savez(f'{o}/cam{N}.npz',img_t=it,img=np.concatenate(ib),off=np.cumsum([0]+[len(x) for x in ib]));json.dump(J,open(f'{o}/j{N}.json','w'));print(len(odom),len(fx),len(it),len(J))
