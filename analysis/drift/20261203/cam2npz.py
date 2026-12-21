import sys,numpy as np,rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
r=rosbag2_py.SequentialReader();r.open(rosbag2_py.StorageOptions(uri=sys.argv[1],storage_id='sqlite3'),rosbag2_py.ConverterOptions('cdr','cdr'))
T={t.name:t.type for t in r.get_all_topics_and_types()};it=[];ib=[];ht=[];hb=[];hk=[]
ts=lambda h:h.stamp.sec+h.stamp.nanosec*1e-9
while r.has_next():
    n,d,_=r.read_next()
    if n=='/camera/image/compressed':
        m=deserialize_message(d,get_message(T[n]));it.append(ts(m.header));ib.append(np.frombuffer(bytes(m.data),np.uint8))
    elif n=='/vision/houses':
        m=deserialize_message(d,get_message(T[n]));k=len(ht);ht.append(ts(m.header))
        for h in m.houses: hk.append(k);hb.append((h.color,h.x,h.y,h.width,h.height))
print(m if n=='/vision/houses' else '')
off=np.cumsum([0]+[len(b) for b in ib])
np.savez(sys.argv[2],img_t=it,img=np.concatenate(ib),off=off,h_t=ht,h_i=hk,h_color=[b[0] for b in hb],h_box=[[float(v) for v in b[1:]] for b in hb]);print('images',len(it),'det msgs',len(ht),'boxes',len(hb))
