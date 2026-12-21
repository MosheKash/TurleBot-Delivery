"""Push newline-JSON snapshots to any number of read-only TCP viewers (no ROS)."""
import json
import socket
import threading


class Server:
    def __init__(self, port):
        self.last, self.cond, self.seq = b'', threading.Condition(), 0
        self.s = socket.create_server(('', port))
        self.port = self.s.getsockname()[1]
        threading.Thread(target=self._accept, daemon=True).start()

    def send(self, msg):
        with self.cond:
            self.last, self.seq = json.dumps(msg).encode() + b'\n', self.seq + 1
            self.cond.notify_all()

    def _accept(self):
        while True:
            c, _ = self.s.accept()
            c.settimeout(5)                     # a stalled viewer is dropped
            threading.Thread(target=self._serve, args=(c,), daemon=True).start()

    def _serve(self, c):
        seen = 0
        try:
            while True:
                with self.cond:
                    self.cond.wait_for(lambda: self.seq > seen)
                    data, seen = self.last, self.seq
                c.sendall(data)
        except OSError:
            c.close()
