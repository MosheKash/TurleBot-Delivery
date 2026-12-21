import sqlite3, struct, math, numpy as np, cv2, collections, yaml, copy, sys
sys.path.insert(0, 'ros2_ws/src/house_vision')
from house_vision.hsv_detector import detector_from_params
from concurrent.futures import ProcessPoolExecutor
B = 'data/slam/'
Y = yaml.safe_load(open('ros2_ws/src/semantic_map/config/house_vision_tuned.yaml'))['house_detector']['ros__parameters']
d = np.load(B + '20261208_run3/run3.npz', allow_pickle=True); O = d['odom']; yu = np.unwrap(O[:, 3])
op = lambda t: np.array([np.interp(t, O[:, 0], O[:, 1]), np.interp(t, O[:, 0], O[:, 2]), np.interp(t, O[:, 0], yu)])
OBJ = {'red': (1.04, -1.12), 'purple': (0.27, -1.14), 'blue': (0.46, -0.32), 'green': (1.09, -0.34)}
f = 320 / math.tan(math.radians(24))
def obj_of(t, x, w):
    p = op(t); u = x + w / 2; bearing = p[2] + math.radians(6) + math.atan((320 - u) / f)
    cx, cy = p[0] + .12 * math.cos(p[2]), p[1] + .12 * math.sin(p[2]); best, bd = None, 9
    for n, (ox, oy) in OBJ.items():
        dx, dy = ox - cx, oy - cy; r = math.hypot(dx, dy); ang = abs(math.remainder(math.atan2(dy, dx) - bearing, 2 * math.pi))
        if ang < math.pi / 2 and r * math.sin(ang) < .2 and r < bd: best, bd = n, r
    return best
db = sqlite3.connect(B + '20261208_run3/drive_20261208_202750/drive_20261208_202750_0.db3')
tid = [i for i, n in db.execute('select id,name from topics') if n == '/camera/image/compressed'][0]
IM = []
for (b,) in db.execute('select data from messages where topic_id=?', (tid,)):
    s, ns = struct.unpack_from('<iI', b, 4); IM.append((s + ns * 1e-9, b[b.find(b'\xff\xd8'):]))
def nest(D):
    """drop a box that is mostly (>=70%) inside a bigger box of another color"""
    keep = []
    for a in D:
        inside = False
        for b in D:
            if b is a or b.color == a.color or b.width * b.height <= a.width * a.height: continue
            ix = max(0, min(a.x + a.width, b.x + b.width) - max(a.x, b.x)); iy = max(0, min(a.y + a.height, b.y + b.height) - max(a.y, b.y))
            if ix * iy >= 0.7 * a.width * a.height: inside = True
        if not inside: keep.append(a)
    return keep
def run(args):
    tag, y, use_nest = args
    det = detector_from_params(y); C = collections.Counter()
    for t, j in IM:
        D = det.detect(cv2.imdecode(np.frombuffer(j, np.uint8), 1))
        if use_nest: D = nest(D)
        for x in D: C[(obj_of(t, x.x, x.width), x.color)] += 1
    return tag, C
if __name__ == '__main__':
    def var(blo=None, rs=None):
        y = copy.deepcopy(Y)
        if blo: y['blue'] = dict(Y['blue'], hue=[blo, 124]); y['green'] = dict(Y['green'], hue=[42, blo - 1])
        if rs: y['red'] = dict(Y['red'], s_min=rs); y['purple'] = dict(Y['purple'], s_max=rs - 1)
        return y
    V = [('current', var(), False), ('current + drop nested', var(), True), ('red110', var(rs=110), True),
         ('red110 blue76', var(76, 110), True), ('red110 blue78', var(78, 110), True), ('red110 blue74', var(74, 110), True)]
    with ProcessPoolExecutor(6) as ex:
        for tag, C in ex.map(run, V):
            print('%-24s' % tag, '  '.join('%s: %s' % (o, ' '.join('%s %d' % (c[:3], C[(o, c)]) for c in ('red', 'green', 'blue', 'purple') if C[(o, c)])) for o in ('red', 'purple', 'green', 'blue')), '| none-obj', sum(v for (o, c), v in C.items() if o is None))
