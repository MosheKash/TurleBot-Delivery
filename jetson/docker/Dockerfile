FROM ros:humble-ros-base
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      ros-humble-desktop \
      python3-colcon-common-extensions python3-rosdep python3-pip \
      mesa-utils libgl1-mesa-dri x11-apps \
      nano less iputils-ping \
    && rm -rf /var/lib/apt/lists/*
RUN echo "source /opt/ros/humble/setup.bash" >> /root/.bashrc && \
    echo "[ -f /ros2_ws/install/setup.bash ] && source /ros2_ws/install/setup.bash" >> /root/.bashrc
WORKDIR /ros2_ws
# Jetson GPU: the nvidia runtime mounts L4T libs (GL/EGL/CUDA) only when these are set
ENV NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=all ROS_DOMAIN_ID=30
RUN printf "/usr/lib/aarch64-linux-gnu/tegra\n/usr/lib/aarch64-linux-gnu/tegra-egl\n" > /etc/ld.so.conf.d/nvidia-tegra.conf
# TurtleBot3 meshes (robot_description from the Pi references package://turtlebot3_description)
RUN apt-get update && apt-get install -y --no-install-recommends ros-humble-turtlebot3-description \
    && rm -rf /var/lib/apt/lists/*
COPY tb3.rviz /root/tb3.rviz
RUN echo "alias tb3_rviz=\"rviz2 -d /root/tb3.rviz\"" >> /root/.bashrc
# Voice node on the Jetson subscribes to /audio (audio_common_msgs/AudioDataStamped) from the Pi
RUN apt-get update && apt-get install -y --no-install-recommends ros-humble-audio-common-msgs \
    && rm -rf /var/lib/apt/lists/*
