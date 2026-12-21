#!/bin/bash
# Start (or attach to) the ROS 2 Humble container on the Jetson, with GUI + GPU.
#   ~/ros2_humble/ros2.sh            -> interactive shell (reuses a running container)
#   ~/ros2_humble/ros2.sh <cmd...>   -> run a command inside it, e.g. rviz2, rqt_graph
# GUI goes to $DISPLAY if set (e.g. ssh -Y from the dev machine), otherwise to the
# Jetson's own desktop (:1). Image: ros2-humble:desktop (built from ./Dockerfile).
NAME=ros2_humble
IMAGE=ros2-humble:desktop

if [ -z "$DISPLAY" ]; then
  export DISPLAY=:1
  export XAUTHORITY=/run/user/$(id -u)/gdm/Xauthority
fi
# Copy the X cookie for $DISPLAY into a dir the container mounts (a dir, not a
# file, so updates are visible to an already-running container).
XDIR=/tmp/.docker-xauth-$(id -u)
mkdir -p "$XDIR"
xauth nlist "$DISPLAY" 2>/dev/null | sed -e 's/^..../ffff/' | xauth -f "$XDIR/xauth.new" nmerge - 2>/dev/null
[ -f "$XDIR/xauth.new" ] && mv -f "$XDIR/xauth.new" "$XDIR/xauth"
touch "$XDIR/xauth"; chmod 644 "$XDIR/xauth"

TT=-i; [ -t 0 ] && TT=-it
if [ $# -eq 0 ]; then CMD=bash; else CMD="$*"; fi

if [ -n "$(docker ps -q -f name=^${NAME}$)" ]; then
  exec docker exec $TT -e DISPLAY="$DISPLAY" $NAME bash -ic "$CMD"
fi
docker rm -f $NAME >/dev/null 2>&1

exec docker run $TT --rm --name $NAME \
  --runtime nvidia --net=host --ipc=host --pid=host --privileged \
  -e DISPLAY="$DISPLAY" -e XAUTHORITY=/xauth/xauth -e QT_X11_NO_MITSHM=1 \
  -e ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-30}" \
  -v /tmp/.X11-unix:/tmp/.X11-unix:rw -v "$XDIR:/xauth" \
  -v "$HOME/ros2_ws:/ros2_ws" -v /dev:/dev \
  -v "$HOME/.config/enee408i:/root/.config/enee408i:ro" \
  $IMAGE bash -ic "$CMD"
