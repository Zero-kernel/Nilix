#!/bin/sh
export DISPLAY=:0
export HOME=/root
export XDG_CONFIG_HOME=/etc/xdg
export XDG_RUNTIME_DIR=/run/user/0
mkdir -p "$XDG_RUNTIME_DIR"
chmod 0700 "$XDG_RUNTIME_DIR"
xrdb -merge /root/.Xresources 2>/dev/null || true
xsetroot -solid '#0d1117' 2>/dev/null || true
openbox >/var/log/openbox.log 2>&1 &
OB_PID=$!
sleep 0.3
tint2 -c /etc/xdg/tint2/tint2rc >/var/log/tint2.log 2>&1 &
xterm -geometry 96x28+80+64 -title 'Nilix GNU/glibc Terminal' -e /bin/bash -l >/var/log/xterm.log 2>&1 &
wait "$OB_PID"
