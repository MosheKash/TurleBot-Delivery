# A confirmed delivery order from order_manager (voice_command).
# Published on /delivery_order (reliable, transient local, depth 1) only after the user says "confirm".
std_msgs/Header header
DeliveryStop[] stops   # houses to visit, in order
string transcript      # what the recognizer heard, for logging
