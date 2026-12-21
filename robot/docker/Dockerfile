FROM ros:humble-ros-base

ENV DEBIAN_FRONTEND=noninteractive
RUN echo "Acquire::Retries \"10\";" > /etc/apt/apt.conf.d/80retries \
 && apt-get update && apt-get install -y --no-install-recommends \
      ros-humble-turtlebot3-bringup \
      ros-humble-turtlebot3-teleop \
      ros-humble-turtlebot3-msgs \
      ros-humble-dynamixel-sdk \
      ros-humble-hls-lfcd-lds-driver \
      ros-humble-ld08-driver \
      python3-colcon-common-extensions \
      python3-rosdep \
      usbutils nano \
    && rm -rf /var/lib/apt/lists/*

# Audio: ALSA tools (arecord) and ROS audio messages for the USB mic node
RUN apt-get update && apt-get install -y --no-install-recommends \
      alsa-utils \
      espeak-ng \
      ros-humble-audio-common-msgs \
    && rm -rf /var/lib/apt/lists/*

# GUI tools: rviz2 + rqt (rqt_graph, rqt_plot, rqt_console, ...) over X11.
# The Pi is headless, so windows are shown on the dev machine via `ssh -X`;
# Mesa software rendering (llvmpipe) is used because remote X has no GPU access.
RUN apt-get update && apt-get install -y --no-install-recommends \
      ros-humble-rviz2 \
      ros-humble-rviz-default-plugins \
      ros-humble-rqt \
      ros-humble-rqt-common-plugins \
      ros-humble-rqt-robot-steering \
      ros-humble-rqt-tf-tree \
      libgl1-mesa-dri libglx-mesa0 mesa-utils x11-apps xauth \
    && rm -rf /var/lib/apt/lists/*

# SLAM: slam_toolbox (online async mapping), nav2_map_server (map_saver_cli),
# python3-tk + numpy for the WASD drive / live map window (ros2_ws slam_tools)
RUN apt-get update && apt-get install -y --no-install-recommends \
      ros-humble-slam-toolbox \
      ros-humble-nav2-map-server \
      python3-tk python3-numpy \
    && rm -rf /var/lib/apt/lists/*

# Source ROS and the workspace overlay (if built) in every shell
RUN echo "source /opt/ros/humble/setup.bash" >> /root/.bashrc \
 && echo "[ -f /root/ros2_ws/install/setup.bash ] && source /root/ros2_ws/install/setup.bash" >> /root/.bashrc

WORKDIR /root/ros2_ws
CMD ["sleep", "infinity"]
