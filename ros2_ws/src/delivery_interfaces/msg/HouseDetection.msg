# One colored house seen by the camera. Part of HouseDetectionArray on /vision/houses.

string color              # one of the detector's colors, or "unknown"
float32 confidence        # 0-1 (HSV: share of the box filled with the color)

# Bounding box in pixels of the full camera image (640x480)
int32 x
int32 y
int32 width
int32 height
float32 mask_fraction     # share of the box that has the house color

# Camera + LiDAR fusion (house_vision/fusion.py). NaN when unknown.
float32 bearing_rad       # direction of the house face from base_link, left positive (REP 103)
float32 range_m           # horizontal distance from base_link to the house face
geometry_msgs/Point position   # house face center in the array's header.frame_id (base_link)
string range_source       # lidar (accurate) | camera (rough, from the box bottom) | none
