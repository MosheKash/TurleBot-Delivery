import rclpy,time,sys
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage
rclpy.init();n=rclpy.create_node('cap');L=[]
n.create_subscription(CompressedImage,'/camera/image/compressed',lambda m:L.append(bytes(m.data)),qos_profile_sensor_data)
e=time.time()+6
while time.time()<e: rclpy.spin_once(n,timeout_sec=.1)
import pickle;pickle.dump(L[-15:],open('/tmp/cap.pkl','wb'));print(len(L))
