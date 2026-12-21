# One command parsed from speech. Published by the voice parser on /voice/command.
# The mission side on the Pi decides what to do with it (and asks for confirmation).
std_msgs/Header header

string intent
string INTENT_NEW_ORDER="new_order"        # replace the order with `stops`
string INTENT_ADD_STOPS="add_stops"        # insert `stops` at `position`
string INTENT_REMOVE_STOP="remove_stop"    # remove the houses in `stops`
string INTENT_CANCEL_ORDER="cancel_order"  # drop the whole order
string INTENT_STOP="stop"                  # halt now (no confirmation)
string INTENT_RESUME="resume"
string INTENT_RETURN_HOME="return_home"
string INTENT_CONFIRM="confirm"
string INTENT_DENY="deny"
string INTENT_STATUS="status"              # "where are you?", "what's left?"

DeliveryStop[] stops
int32 position          # add_stops: index to insert at, POSITION_END = append
int32 POSITION_END=-1

string transcript       # what Whisper heard
string source           # keyword | rules | llm
float32 parse_time_s    # time spent parsing (not including speech recognition)
