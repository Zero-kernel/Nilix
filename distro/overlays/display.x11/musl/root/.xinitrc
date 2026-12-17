#!/bin/sh
export HOME=/root
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export DISPLAY=:0
[ -f /root/.Xresources ] && xrdb -merge /root/.Xresources
xsetroot -solid "#0d1117" -cursor_name left_ptr
if [ -f /root/.config/openbox/rc.xml ]; then
    openbox --config-file /root/.config/openbox/rc.xml >/var/log/openbox.log 2>&1 &
else
    openbox >/var/log/openbox.log 2>&1 &
fi
OBPID=$!
sleep 0.4
tint2 -c /root/.config/tint2/tint2rc >/var/log/tint2.log 2>&1 &
xterm -title "Nilix OS — Terminal" -geometry 96x28+140+80 -e /bin/sh -l >/var/log/xterm.log 2>&1 &
wait "$OBPID"
