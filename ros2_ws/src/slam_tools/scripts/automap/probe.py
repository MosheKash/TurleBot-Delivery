import rclpy,time,json,sys
from rclpy.qos import *
from std_msgs.msg import Bool,String
from nav_msgs.msg import OccupancyGrid,Odometry
from geometry_msgs.msg import Twist
from sensor_msgs.msg import CompressedImage
import tf2_ros
rclpy.init();n=rclpy.create_node('probe');L=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL,reliability=ReliabilityPolicy.RELIABLE)
c={};last={};st=[]
def sub(T,t,q): n.create_subscription(T,t,lambda m:(c.__setitem__(t,c.get(t,0)+1),last.__setitem__(t,m),st.append((m.header.stamp.sec+m.header.stamp.nanosec*1e-9)) if t=='/map' else None),q)
sub(Bool,'/slam/frozen',L);sub(Bool,'/drive/manual',L);sub(String,'/slam/map_status',L);sub(String,'/slam/localizer_status',L);sub(String,'/arena/status',L);sub(String,'/semantic_map/houses',L);sub(OccupancyGrid,'/map',L);sub(Odometry,'/odom',10);sub(Twist,'/cmd_vel',10);sub(CompressedImage,'/camera/image/compressed',qos_profile_sensor_data)
b=tf2_ros.Buffer();tl=tf2_ros.TransformListener(b,n);e=time.time()+10
while time.time()<e: rclpy.spin_once(n,timeout_sec=.1)
print(c);print('map stamps advance',len(set(st)),'of',len(st),'lag',time.time()-st[-1] if st else None)
for t in ('/slam/frozen','/drive/manual'): print(t,last.get(t) and last[t].data)
for t in ('/slam/map_status','/slam/localizer_status','/arena/status','/semantic_map/houses'): print(t,(last.get(t) and last[t].data or '')[:330])
try:
    t=b.lookup_transform('map','base_footprint',rclpy.time.Time());print('TF ok',t.transform.translation.x,'age',time.time()-t.header.stamp.sec-t.header.stamp.nanosec*1e-9)
except Exception as x: print('TF FAIL',x)
