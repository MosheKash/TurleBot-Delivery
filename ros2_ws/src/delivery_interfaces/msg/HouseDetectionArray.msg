# Houses in one camera frame. Published by house_detector on /vision/houses for every
# processed frame, also when empty (an empty list means "no house in view").

std_msgs/Header header    # stamp = camera capture time; frame_id = frame of `position`
HouseDetection[] houses   # biggest box first
string backend            # hsv (later maybe clipseg)
float32 latency_s         # capture to publish
