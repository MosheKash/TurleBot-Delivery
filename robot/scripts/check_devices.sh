#!/bin/bash
# What is plugged into the robot's Pi right now, and where. Run before every test:
#     ~/check_devices.sh            (on the Pi; installed there by scripts/deploy_pi.sh)
# USB devices get unplugged and move between ports, so device paths (/dev/ttyACM0,
# /dev/video0, ALSA card numbers) can change. Exit code = number of expected devices missing.

missing=0
ok()   { printf '  %-14s OK       %s\n' "$1" "$2"; }
miss() { printf '  %-14s MISSING  %s\n' "$1" "$2"; missing=$((missing + 1)); }

# USB port path (e.g. 1-1.2) of every device with a given vendor:product id
ports_of() {
    for d in /sys/bus/usb/devices/*; do
        [ -f "$d/idVendor" ] || continue
        [ "$(cat "$d/idVendor"):$(cat "$d/idProduct")" = "$1" ] && basename "$d"
    done | tr '\n' ' '
}

# /dev nodes that belong to a USB port path (tty / video)
dev_nodes() {
    local port=$1 kind=$2
    for n in /sys/class/$kind/*; do
        [ -e "$n/device" ] || continue
        readlink -f "$n/device" | grep -q "/$port[:/]" && echo -n "/dev/$(basename "$n") "
    done
}

# ALSA card id + number for a USB port path, with whether it can capture/play
alsa_of() {
    local port=$1
    for c in /proc/asound/card[0-9]*; do
        [ -e "$c/usbbus" ] || [ -e "$c/stream0" ] || continue
        local sys
        sys=$(readlink -f "/sys/class/sound/$(basename "$c")/device" 2>/dev/null)
        echo "$sys" | grep -q "/$port[:/]" || continue
        local id caps=""
        id=$(cat "$c/id")
        grep -q '^Playback' "$c/stream0" 2>/dev/null && caps="${caps}play "
        grep -q '^Capture' "$c/stream0" 2>/dev/null && caps="${caps}capture"
        echo -n "card $(basename "$c" | tr -dc 0-9) '$id' ($caps) "
    done
}

echo "== Devices on the Pi ($(date '+%F %T'))"

p=$(ports_of 0483:5740)
[ -n "$p" ] && ok "OpenCR" "USB $p-> $(dev_nodes ${p%% *} tty)" || miss "OpenCR" "(0483:5740, motors/IMU)"

p=$(ports_of 10c4:ea60)
[ -n "$p" ] && ok "LiDAR" "USB $p-> $(dev_nodes ${p%% *} tty)" || miss "LiDAR" "(10c4:ea60, LDS-02)"

p=$(ports_of 046d:0819)
if [ -n "$p" ]; then
    vids=$(dev_nodes ${p%% *} video4linux)
    ok "Camera" "USB $p-> ${vids}(capture node is the first; camera_node uses /dev/video0)"
    echo "$vids" | grep -q '/dev/video0 ' || echo "                 WARNING: camera is not /dev/video0: set camera.device in house_vision.yaml"
else
    miss "Camera" "(046d:0819, Logitech C210)"
fi

# Mic receiver and speaker have the same USB id (Jieli 4c4a:4155); tell them apart by ALSA.
mic=""; spk=""
for port in $(ports_of 4c4a:4155); do
    info=$(alsa_of "$port")
    case "$info" in
        *capture*) mic="USB $port -> $info" ;;
        *play*)    spk="USB $port -> $info" ;;
        *)         echo "  ?              Jieli device on USB $port with no ALSA card yet" ;;
    esac
done
[ -n "$mic" ] && ok "Mic receiver" "$mic" || miss "Mic receiver" "(Jieli 4c4a:4155, ALSA card 'Device', capture)"
echo "$mic" | grep -q "'Device'" || { [ -n "$mic" ] && echo "                 WARNING: mic card is not named 'Device': set mic_capture device"; }
[ -n "$spk" ] && ok "Speaker" "$spk" || miss "Speaker" "(Jieli UACDemoV1.0, ALSA card 'UACDemoV10', playback)"
[ -n "$spk" ] && ! echo "$spk" | grep -q "'UACDemoV10'" && \
    echo "                 WARNING: speaker card is not 'UACDemoV10': set speech.device in voice_command.yaml"

echo "== Other USB devices"
for d in /sys/bus/usb/devices/*; do
    [ -f "$d/idVendor" ] || continue
    id="$(cat "$d/idVendor"):$(cat "$d/idProduct")"
    case "$id" in 1d6b:*|2109:3431|0483:5740|10c4:ea60|046d:0819|4c4a:4155) continue ;; esac
    echo "  USB $(basename "$d") $id $(cat "$d/manufacturer" 2>/dev/null) $(cat "$d/product" 2>/dev/null)"
done

echo "== USB plug/unplug events in the last 15 minutes"
now=$(cut -d' ' -f1 /proc/uptime | cut -d. -f1)
dmesg 2>/dev/null | grep -E "USB disconnect|New USB device found|under-voltage" | while read -r line; do
    t=$(echo "$line" | sed -n 's/^\[ *\([0-9]*\)\..*/\1/p')
    [ -n "$t" ] && [ $((now - t)) -le 900 ] && echo "  $((now - t)) s ago: ${line#*] }"
done

echo "== Free disk: $(df -h / | awk 'NR==2 {print $4 " (" $5 " used)"}')"
echo "== $missing expected device(s) missing"
exit $missing
