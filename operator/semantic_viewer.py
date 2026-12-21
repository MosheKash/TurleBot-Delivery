#!/usr/bin/python3
"""Live view of the labeled map (read-only, stdlib only): semantic_viewer.py [pi-ip[:port]]"""
import base64, json, socket, sys, threading, time, zlib

RGB = {-1: (105, 105, 105), 0: (245, 245, 245), 1: (150, 150, 150), 2: (0, 0, 0), 3: (255, 140, 0),
       10: (220, 30, 30), 11: (20, 160, 50), 12: (30, 90, 230), 13: (150, 40, 190)}
HOSTS = ['192.168.137.13', '172.20.10.13', '10.40.8.13']


def receive(targets, box):
    i = 0
    while True:
        host, _, port = targets[i % len(targets)].partition(':')
        i += 1
        try:
            with socket.create_connection((host, int(port or 8766)), timeout=3) as s:
                s.settimeout(None)
                box['status'] = 'connected to ' + host
                for line in s.makefile('rb'):
                    box['msg'] = json.loads(line)
        except OSError:
            pass
        box['status'] = 'not connected'
        time.sleep(.5)


def ppm(m):
    raw = zlib.decompress(base64.b64decode(m['data']))
    lut = [bytes(RGB.get(v if v < 128 else v - 256, (255, 0, 255))) for v in range(256)]
    w, h = m['w'], m['h']
    rows = (raw[y * w:(y + 1) * w] for y in range(h - 1, -1, -1))     # row 0 is the bottom
    return b'P6 %d %d 255\n' % (w, h) + b''.join(lut[b] for r in rows for b in r)


def main():
    import tkinter as tk
    box = {'status': 'connecting'}
    threading.Thread(target=receive, args=(sys.argv[1:] or HOSTS, box), daemon=True).start()
    root = tk.Tk()
    root.title('Semantic map')
    cv = tk.Canvas(root, width=720, height=720, bg='#696969', highlightthickness=0)
    cv.pack(fill='both', expand=True)
    tk.Label(root, text='red/green/blue/purple: houses   orange: obstacle   '
                        'black: border   gray: unknown').pack()
    status = tk.Label(root)
    status.pack()
    keep = {}

    def tick():
        m = box.pop('msg', None)
        if m:
            z = max(1, int(min(cv.winfo_width() / m['w'], cv.winfo_height() / m['h'])))
            img = keep['img'] = tk.PhotoImage(data=ppm(m), format='PPM').zoom(z)
            cv.delete('all')
            cv.create_image(0, 0, image=img, anchor='nw')

            def px(x, y):
                return ((x - m['origin'][0]) / m['res'] * z,
                        (m['h'] - (y - m['origin'][1]) / m['res']) * z)
            x, y = px(*m['robot'][:2])
            cv.create_oval(x - 5, y - 5, x + 5, y + 5, fill='cyan')
            for h in m['houses']:
                cv.create_text(*px(h['x'], h['y']), text=h['color'], font=('TkDefaultFont', 11, 'bold'))
            keep['s'] = ' '.join(f'{k}={v}' for k, v in m['stats'].items())
        status['text'] = box['status'] + '   ' + keep.get('s', '')
        root.after(200, tick)
    tick()
    root.mainloop()


if __name__ == '__main__':
    main()
