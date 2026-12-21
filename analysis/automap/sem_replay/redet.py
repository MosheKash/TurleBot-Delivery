import sys, sqlite3, struct, numpy as np, cv2, yaml
sys.path.insert(0, 'ros2_ws/src/house_vision')
from house_vision.hsv_detector import detector_from_params
npz, db3, out = sys.argv[1:4]
det = detector_from_params(yaml.safe_load(open('ros2_ws/src/semantic_map/config/house_vision_tuned.yaml'))['house_detector']['ros__parameters'])
d = dict(np.load(npz, allow_pickle=True)); db = sqlite3.connect(db3)
tid = [i for i, n in db.execute('select id,name from topics') if n == '/camera/image/compressed'][0]
D = []
for (b,) in db.execute('select data from messages where topic_id=?', (tid,)):
    s, ns = struct.unpack_from('<iI', b, 4); t = s + ns * 1e-9
    for x in det.detect(cv2.imdecode(np.frombuffer(b[b.find(b'\xff\xd8'):], np.uint8), 1)):
        D.append((t, x.color, x.x, x.y, x.width, x.height, x.confidence))
    D.append((t, '', -1, -1, -1, -1, 0.0))
d['dets'] = np.array(D, dtype=object); np.savez_compressed(out, **d)
