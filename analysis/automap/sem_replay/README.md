One-off semantic-map replay tools (2026-12-08). They read the recordings in [`data/slam/`](../../../data).
Run from the repo root, e.g. `python analysis/automap/sem_replay/calib.py` (numpy, scipy, OpenCV, PyYAML).
To export another bag first: `python analysis/automap/bag_sem.py <bag.db3> runN.npz`.
- replay.py run.npz map.pgm ox,oy '{"hfov_deg":48,"yaw_deg":6,"x":0.12,"y":0}' out.png: mapper on the frozen map; votes per object
- timeline2.py: map rebuilt as it grew + labels every 2 s (when each house turned colored)
- redet.py run.npz bag.db3 out.npz: rerun the detector (current tuned yaml) over a bag's frames
- calib.py: grid-search mapper camera hfov/yaw/x/lag against known house positions
- detrun.py / pix.py: detector threshold variants, boxes per house; HSV pixel samples per house (both rooms)
