import rclpy,time,math,numpy as np
from sensor_msgs.msg import Imu,JointState
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
rclpy.init();n=rclpy.create_node('gy');I=[];O=[];J=[];C=[];y=lambda q:math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
n.create_subscription(Imu,'/imu',lambda m:I.append((time.time(),y(m.orientation),m.angular_velocity.z,m.angular_velocity.x,m.angular_velocity.y,m.linear_acceleration.z)),20)
n.create_subscription(Odometry,'/odom',lambda m:O.append((time.time(),y(m.pose.pose.orientation))),20)
n.create_subscription(JointState,'/joint_states',lambda m:J.append(tuple(m.position)),20)
n.create_subscription(Twist,'/cmd_vel',lambda m:C.append((m.linear.x,m.angular.z)),20)
e=time.time()+8
while time.time()<e:rclpy.spin_once(n,timeout_sec=.1)
I=np.array(I);O=np.array(O);J=np.array(J);d=lambda a:np.degrees(np.unwrap(a[:,1])[-1]-np.unwrap(a[:,1])[0])/(a[-1,0]-a[0,0])
print('imu yaw rate deg/s',d(I),'odom yaw rate',d(O),'gyro z mean deg/s',np.degrees(I[:,2].mean()),'std',np.degrees(I[:,2].std()),'xy',np.degrees(I[:,3:5].mean(0)),'acc z',I[:,5].mean());print('wheels moved rad',np.ptp(J,axis=0)[:2],'cmd_vel msgs',len(C),C[-2:])
