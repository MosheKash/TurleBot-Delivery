#!/usr/bin/env python3
"""Read the TurtleBot3 battery voltage straight from the OpenCR (no ROS needed).

    python3 opencr_voltage.py [/dev/ttyACM0]

Speaks Dynamixel Protocol 2.0 to the OpenCR (ID 200, 1 Mbaud) and reads the
control-table battery_voltage register (addr 42, int32, 0.01 V units), the same
one turtlebot3_node publishes as /battery_state. Prints e.g. "11.84" or
"NO_RESPONSE". Do not run while turtlebot3_ros holds the port.
"""
import os, select, struct, sys, termios, time

DEV = sys.argv[1] if len(sys.argv) > 1 else '/dev/ttyACM0'
ID, ADDR, SIZE = 200, 42, 4


def crc16(data):
    crc = 0
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x8005) if crc & 0x8000 else (crc << 1)
            crc &= 0xFFFF
    return crc


def read_reg(fd, addr, size):
    body = bytes([ID]) + struct.pack('<HB', 7, 0x02) + struct.pack('<HH', addr, size)
    pkt = b'\xff\xff\xfd\x00' + body
    pkt += struct.pack('<H', crc16(pkt))
    termios.tcflush(fd, termios.TCIOFLUSH)
    os.write(fd, pkt)
    buf, t_end = b'', time.time() + 0.3
    while time.time() < t_end:
        r, _, _ = select.select([fd], [], [], 0.05)
        if r:
            buf += os.read(fd, 256)
            i = buf.find(b'\xff\xff\xfd\x00')
            if i >= 0 and len(buf) >= i + 7:
                ln = struct.unpack('<H', buf[i + 5:i + 7])[0]
                if len(buf) >= i + 7 + ln:
                    p = buf[i:i + 7 + ln]
                    if crc16(p[:-2]) != struct.unpack('<H', p[-2:])[0] or p[7] != 0x55 or p[8] != 0:
                        return None
                    return p[9:9 + size]
    return None


def main():
    fd = os.open(DEV, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    a = termios.tcgetattr(fd)
    a[0] = a[1] = a[3] = 0
    a[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
    a[4] = a[5] = termios.B1000000
    termios.tcsetattr(fd, termios.TCSANOW, a)
    time.sleep(0.05)
    for _ in range(3):
        d = read_reg(fd, ADDR, SIZE)
        if d:
            print('%.2f' % (struct.unpack('<i', d)[0] * 0.01))
            break
    else:
        print('NO_RESPONSE')
    os.close(fd)


if __name__ == '__main__':
    main()
