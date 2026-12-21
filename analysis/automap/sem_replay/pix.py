# Collect HSV pixel samples per true house color: run 3 (bright room, leveled camera) and run 7 (dark room)
import sqlite3, struct, math, numpy as np, cv2, collections, pickle
B = 'data/slam/'
def prep(im):
    return cv2.cvtColor(cv2.GaussianBlur(cv2.resize(im, (320, 240), interpolation=cv2.INTER_AREA), (15, 15), 0), cv2.COLOR_BGR2HSV)
S = collections.defaultdict(list)
# run 3
d = np.load(B + '20261208_run3/run3.npz', allow_pickle=True); O = d['odom']; yu = np.unwrap(O[:, 3])
op = lambda t: np.array([np.interp(t, O[:, 0], O[:, 1]), np.interp(t, O[:, 0], O[:, 2]), np.interp(t, O[:, 0], yu)])
OBJ = {'red': (1.04, -1.12), 'purple': (0.27, -1.14), 'blue': (0.46, -0.32), 'green': (1.09, -0.34)}
f = 320 / math.tan(math.radians(24))
def obj_of(t, x, w):
    p = op(t); u = x + w / 2; bearing = p[2] + math.radians(6) + math.atan((320 - u) / f)
    cx, cy = p[0] + .12 * math.cos(p[2]), p[1] + .12 * math.sin(p[2]); best, bd = None, 9
    for n, (ox, oy) in OBJ.items():
        dx, dy = ox - cx, oy - cy; r = math.hypot(dx, dy); ang = abs(math.remainder(math.atan2(dy, dx) - bearing, 2 * math.pi))
        if ang < math.pi / 2 and r * math.sin(ang) < .15 and r < bd: best, bd = n, r
    return best
db = sqlite3.connect(B + '20261208_run3/drive_20261208_202750/drive_20261208_202750_0.db3')
tid = [i for i, n in db.execute('select id,name from topics') if n == '/camera/image/compressed'][0]
imgs = {}
for (b,) in db.execute('select data from messages where topic_id=?', (tid,)):
    s, ns = struct.unpack_from('<iI', b, 4); imgs[s + ns * 1e-9] = b[b.find(b'\xff\xd8'):]
IT = np.array(sorted(imgs))
OK = dict(green=('green', 'blue'), blue=('blue', 'green'), red=('red', 'purple'), purple=('purple', 'red'))
for t, col, x, y, w, h, c in d['dets']:
    if not col: continue
    o = obj_of(t, x, w)
    if o is None or col not in OK[o] or w < 60: continue
    k = IT[np.argmin(abs(IT - t))]; hsv = prep(cv2.imdecode(np.frombuffer(imgs[k], np.uint8), 1))
    x0, y0, x1, y1 = x // 2 + 6, y // 2 + 6, (x + w) // 2 - 6, (y + h) // 2 - 6
    if x1 - x0 > 4 and y1 - y0 > 4: S[('bright', o)].append(hsv[y0:y1, x0:x1].reshape(-1, 3)[::5])
# run 7 hand-marked regions (tune2.py)
c = np.load(B + '20261203_drift/cam7.npz'); o7 = np.load(B + '20261203_drift/drive7.npz')['odom']; t7 = c['img_t'] - o7[0, 0]
get = lambda q: cv2.imdecode(c['img'][c['off'][int(np.argmin(abs(t7 - q)))]:c['off'][int(np.argmin(abs(t7 - q))) + 1]], 1)
R = {'blue': [(13.2, (155, 30, 300, 260)), (20.2, (265, 20, 420, 290)), (42, (8, 20, 110, 290)), (50, (125, 20, 350, 330)), (119.5, (445, 20, 630, 400)), (149, (135, 20, 310, 300)), (253, (380, 20, 540, 340)), (297, (330, 20, 630, 460))],
     'green': [(127, (350, 40, 630, 460)), (63, (525, 30, 635, 340)), (127, (20, 60, 130, 440)), (63, (400, 60, 500, 330)), (278, (10, 20, 120, 300))]}
for col, L in R.items():
    for q, (x0, y0, x1, y1) in L:
        S[('dark', col)].append(prep(get(q))[y0 // 2:y1 // 2, x0 // 2:x1 // 2].reshape(-1, 3)[::3])
out = {k: np.concatenate(v) for k, v in S.items()}
for k, v in out.items(): print(k, len(v))
pickle.dump(out, open('/tmp/pix.pkl', 'wb'))
