import rclpy,time,subprocess,numpy as np,cv2
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage
rclpy.init();n=rclpy.create_node('sweep');L=[]
n.create_subscription(CompressedImage,'/camera/image/compressed',L.append,qos_profile_sensor_data)
def grab(k=3):
    e=time.time()+1.0
    while time.time()<e: rclpy.spin_once(n,timeout_sec=.1)
    L.clear();e=time.time()+3
    while len(L)<k and time.time()<e: rclpy.spin_once(n,timeout_sec=.1)
    return [cv2.imdecode(np.frombuffer(bytes(m.data),np.uint8),1) for m in L]
def cfg(**kw): subprocess.run(['sh','-c','nsenter -t 1 -m v4l2-ctl -d /dev/video0 -c '+','.join('%s=%d'%x for x in kw.items())],check=False,capture_output=True)
out=[]
for wb,ga in [(1500,160),(2000,160),(2400,160),(2800,160),(2400,200),(2800,200)]:
    ex,co,br=171,32,128
    cfg(white_balance_temperature_auto=0);cfg(white_balance_temperature=wb);cfg(exposure_absolute=ex);cfg(gain=ga);cfg(contrast=co);cfg(brightness=br);t=time.time();F=grab()
    if not F: print('none');continue
    im=F[-1];v=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)[...,2];noise=np.std(np.stack(F).astype(float),axis=0).mean()
    print('WB %d '%wb+'exp %d gain %d contrast %d bright %d: V mean %.0f p5 %.0f p50 %.0f p95 %.0f clipped %.1f%% noise %.1f'%(ex,ga,co,br,v.mean(),*np.percentile(v,[5,50,95]),100*(v>=254).mean(),noise))
    H=cv2.cvtColor(cv2.GaussianBlur(im,(17,17),0),cv2.COLOR_BGR2HSV).astype(int);H[...,0]=(H[...,0]+90)%180-90
    for nm,(x0,y0,x1,y1) in dict(purple=(30,40,190,300),red=(480,60,630,400),wall=(230,40,430,260),floor=(60,380,400,470)).items(): print('   ',nm,'H p5/50/95',np.percentile(H[y0:y1,x0:x1,0],[5,50,95]),'S',np.percentile(H[y0:y1,x0:x1,1],[5,50,95]),'V',np.percentile(H[y0:y1,x0:x1,2],[5,50,95]))
    np.save("/tmp/sw_%d_%d.npy"%(wb,ga),np.stack(F))
    q=cv2.resize(im,(427,320));cv2.putText(q,'wb%d g%d'%(wb,ga),(5,20),0,.6,(0,255,255),2);out.append(q)
cfg(gain=160);cfg(white_balance_temperature=4400)
cv2.imwrite('/tmp/sweep.jpg',np.vstack([np.hstack(out[i:i+3]) for i in (0,3)]))
