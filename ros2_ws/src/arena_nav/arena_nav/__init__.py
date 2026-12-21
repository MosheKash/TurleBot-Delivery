import os
import sys

# the modules import each other by bare name so the simulator can run them without ROS
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
