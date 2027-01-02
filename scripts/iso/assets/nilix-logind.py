#!/usr/bin/env python3
"""Lightweight Nilix OS org.freedesktop.login1 seat/session D-Bus service.

Provides the systemd-logind / elogind D-Bus interfaces required by upstream
Wayland compositors (GNOME Shell / Mutter, KDE Plasma 6 / KWin, Weston/libseat)
and desktop sessions without requiring systemd PID 1:
  - org.freedesktop.login1.Manager  (/org/freedesktop/login1)
  - org.freedesktop.login1.Seat     (/org/freedesktop/login1/seat/seat0)
  - org.freedesktop.login1.Session  (/org/freedesktop/login1/session/_31)
  - org.freedesktop.login1.User     (/org/freedesktop/login1/user/_30)

Also populates /run/systemd/{seats,sessions,users} and cgroup v2 session scope
/sys/fs/cgroup/user.slice/user-0.slice/session-1.scope so libsystemd/libelogind
sd_pid_get_session(), sd_session_get_seat(), and sd_seat_can_graphical() work.
"""

import errno
import fcntl
import glob
import os
import signal
import stat
import sys
import time

import gi

gi.require_version("Gio", "2.0")
gi.require_version("GLib", "2.0")
from gi.repository import Gio, GLib  # noqa: E402

SESSION_ID = "1"
SESSION_PATH = "/org/freedesktop/login1/session/_31"
SEAT_ID = "seat0"
SEAT_PATH = "/org/freedesktop/login1/seat/seat0"
USER_UID = 0
USER_NAME = "root"
MAX_INHIBITORS_TOTAL = 64
MAX_INHIBITORS_PER_UID = 16
MAX_INHIBIT_TEXT_LEN = 256
VALID_INHIBIT_MODES = frozenset(("block", "delay"))
VALID_INHIBIT_WHATS = frozenset((
    "shutdown",
    "sleep",
    "idle",
    "handle-power-key",
    "handle-suspend-key",
    "handle-hibernate-key",
    "handle-lid-switch",
))


class _InhibitLimitError(Exception):
    pass
USER_PATH = "/org/freedesktop/login1/user/_30"
VT_NR = 1
CONTROLLER_METHODS = {"TakeDevice", "ReleaseDevice", "PauseDeviceComplete", "SetBrightness", "SetType"}

DRM_IOCTL_SET_MASTER = 0x0000641E
DRM_IOCTL_DROP_MASTER = 0x0000641F

INTROSPECTION_XML = """
<node>
  <interface name="org.freedesktop.login1.Manager">
    <method name="GetSession">
      <arg type="s" name="session_id" direction="in"/>
      <arg type="o" name="object_path" direction="out"/>
    </method>
    <method name="GetSessionByPID">
      <arg type="u" name="pid" direction="in"/>
      <arg type="o" name="object_path" direction="out"/>
    </method>
    <method name="GetUser">
      <arg type="u" name="uid" direction="in"/>
      <arg type="o" name="object_path" direction="out"/>
    </method>
    <method name="GetUserByPID">
      <arg type="u" name="pid" direction="in"/>
      <arg type="o" name="object_path" direction="out"/>
    </method>
    <method name="GetSeat">
      <arg type="s" name="seat_id" direction="in"/>
      <arg type="o" name="object_path" direction="out"/>
    </method>
    <method name="ListSessions">
      <arg type="a(susso)" name="sessions" direction="out"/>
    </method>
    <method name="ListUsers">
      <arg type="a(uso)" name="users" direction="out"/>
    </method>
    <method name="ListSeats">
      <arg type="a(so)" name="seats" direction="out"/>
    </method>
    <method name="Inhibit">
      <arg type="s" name="what" direction="in"/>
      <arg type="s" name="who" direction="in"/>
      <arg type="s" name="why" direction="in"/>
      <arg type="s" name="mode" direction="in"/>
      <arg type="h" name="pipe_fd" direction="out"/>
    </method>
    <method name="ListInhibitors">
      <arg type="a(ssssuu)" name="inhibitors" direction="out"/>
    </method>
    <method name="CanPowerOff">
      <arg type="s" name="result" direction="out"/>
    </method>
    <method name="CanReboot">
      <arg type="s" name="result" direction="out"/>
    </method>
    <method name="CanSuspend">
      <arg type="s" name="result" direction="out"/>
    </method>
    <method name="CanHibernate">
      <arg type="s" name="result" direction="out"/>
    </method>
    <method name="CanHybridSleep">
      <arg type="s" name="result" direction="out"/>
    </method>
    <method name="CanSuspendThenHibernate">
      <arg type="s" name="result" direction="out"/>
    </method>
    <method name="PowerOff">
      <arg type="b" name="interactive" direction="in"/>
    </method>
    <method name="Reboot">
      <arg type="b" name="interactive" direction="in"/>
    </method>
    <method name="ActivateSession">
      <arg type="s" name="session_id" direction="in"/>
    </method>
    <method name="LockSessions"/>
    <method name="UnlockSessions"/>
    <property name="Docked" type="b" access="read"/>
    <property name="LidClosed" type="b" access="read"/>
    <property name="OnExternalPower" type="b" access="read"/>
    <property name="PreparingForShutdown" type="b" access="read"/>
    <property name="PreparingForSleep" type="b" access="read"/>
    <property name="BlockInhibited" type="s" access="read"/>
    <property name="DelayInhibited" type="s" access="read"/>
    <property name="NAutoVTs" type="u" access="read"/>
    <property name="KillUserProcesses" type="b" access="read"/>
    <property name="IdleHint" type="b" access="read"/>
    <property name="IdleSinceHint" type="t" access="read"/>
    <property name="IdleSinceHintMonotonic" type="t" access="read"/>
    <signal name="SessionNew">
      <arg type="s" name="session_id"/>
      <arg type="o" name="object_path"/>
    </signal>
    <signal name="SessionRemoved">
      <arg type="s" name="session_id"/>
      <arg type="o" name="object_path"/>
    </signal>
    <signal name="SeatNew">
      <arg type="s" name="seat_id"/>
      <arg type="o" name="object_path"/>
    </signal>
    <signal name="PrepareForSleep">
      <arg type="b" name="start"/>
    </signal>
    <signal name="PrepareForShutdown">
      <arg type="b" name="start"/>
    </signal>
  </interface>
</node>
"""

SEAT_XML = """
<node>
  <interface name="org.freedesktop.login1.Seat">
    <method name="SwitchTo">
      <arg type="u" name="vtnr" direction="in"/>
    </method>
    <method name="SwitchToNext"/>
    <method name="SwitchToPrevious"/>
    <method name="ActivateSession">
      <arg type="s" name="session_id" direction="in"/>
    </method>
    <property name="Id" type="s" access="read"/>
    <property name="ActiveSession" type="(so)" access="read"/>
    <property name="CanTTY" type="b" access="read"/>
    <property name="CanGraphical" type="b" access="read"/>
    <property name="Sessions" type="a(so)" access="read"/>
    <property name="IdleHint" type="b" access="read"/>
    <property name="IdleSinceHint" type="t" access="read"/>
    <property name="IdleSinceHintMonotonic" type="t" access="read"/>
  </interface>
</node>
"""

SESSION_XML = """
<node>
  <interface name="org.freedesktop.login1.Session">
    <method name="Activate"/>
    <method name="Lock"/>
    <method name="Unlock"/>
    <method name="SetIdleHint">
      <arg type="b" name="idle" direction="in"/>
    </method>
    <method name="SetLockedHint">
      <arg type="b" name="locked" direction="in"/>
    </method>
    <method name="SetType">
      <arg type="s" name="type" direction="in"/>
    </method>
    <method name="SetBrightness">
      <arg type="s" name="subsystem" direction="in"/>
      <arg type="s" name="name" direction="in"/>
      <arg type="u" name="brightness" direction="in"/>
    </method>
    <method name="TakeControl">
      <arg type="b" name="force" direction="in"/>
    </method>
    <method name="ReleaseControl"/>
    <method name="TakeDevice">
      <arg type="u" name="major" direction="in"/>
      <arg type="u" name="minor" direction="in"/>
      <arg type="h" name="fd" direction="out"/>
      <arg type="b" name="inactive" direction="out"/>
    </method>
    <method name="ReleaseDevice">
      <arg type="u" name="major" direction="in"/>
      <arg type="u" name="minor" direction="in"/>
    </method>
    <method name="PauseDeviceComplete">
      <arg type="u" name="major" direction="in"/>
      <arg type="u" name="minor" direction="in"/>
    </method>
    <property name="Id" type="s" access="read"/>
    <property name="User" type="(uo)" access="read"/>
    <property name="Name" type="s" access="read"/>
    <property name="Timestamp" type="t" access="read"/>
    <property name="TimestampMonotonic" type="t" access="read"/>
    <property name="VTNr" type="u" access="read"/>
    <property name="Seat" type="(so)" access="read"/>
    <property name="TTY" type="s" access="read"/>
    <property name="Display" type="s" access="read"/>
    <property name="Remote" type="b" access="read"/>
    <property name="RemoteHost" type="s" access="read"/>
    <property name="RemoteUser" type="s" access="read"/>
    <property name="Service" type="s" access="read"/>
    <property name="Desktop" type="s" access="read"/>
    <property name="Scope" type="s" access="read"/>
    <property name="Leader" type="u" access="read"/>
    <property name="Audit" type="u" access="read"/>
    <property name="Type" type="s" access="read"/>
    <property name="Class" type="s" access="read"/>
    <property name="Active" type="b" access="read"/>
    <property name="State" type="s" access="read"/>
    <property name="IdleHint" type="b" access="read"/>
    <property name="IdleSinceHint" type="t" access="read"/>
    <property name="IdleSinceHintMonotonic" type="t" access="read"/>
    <property name="LockedHint" type="b" access="read"/>
    <signal name="PauseDevice">
      <arg type="u" name="major"/>
      <arg type="u" name="minor"/>
      <arg type="s" name="type"/>
    </signal>
    <signal name="ResumeDevice">
      <arg type="u" name="major"/>
      <arg type="u" name="minor"/>
      <arg type="h" name="fd"/>
    </signal>
    <signal name="Lock"/>
    <signal name="Unlock"/>
  </interface>
</node>
"""

USER_XML = """
<node>
  <interface name="org.freedesktop.login1.User">
    <property name="UID" type="u" access="read"/>
    <property name="GID" type="u" access="read"/>
    <property name="Name" type="s" access="read"/>
    <property name="Timestamp" type="t" access="read"/>
    <property name="TimestampMonotonic" type="t" access="read"/>
    <property name="RuntimePath" type="s" access="read"/>
    <property name="Service" type="s" access="read"/>
    <property name="Slice" type="s" access="read"/>
    <property name="Display" type="(so)" access="read"/>
    <property name="State" type="s" access="read"/>
    <property name="Sessions" type="a(so)" access="read"/>
    <property name="IdleHint" type="b" access="read"/>
    <property name="IdleSinceHint" type="t" access="read"/>
    <property name="IdleSinceHintMonotonic" type="t" access="read"/>
    <property name="Linger" type="b" access="read"/>
  </interface>
</node>
"""


def find_device_path(major: int, minor: int):
    """Map Linux (major, minor) char device numbers to a /dev node path."""
    if major == 226:
        if minor == 0 and os.path.exists("/dev/dri/card0"):
            return "/dev/dri/card0"
        if minor >= 128:
            p = f"/dev/dri/renderD{minor}"
            if os.path.exists(p):
                return p
        p = f"/dev/dri/card{minor}"
        if os.path.exists(p):
            return p
    if major == 13 and minor >= 64:
        p = f"/dev/input/event{minor - 64}"
        if os.path.exists(p):
            return p
    for pattern in ("/dev/dri/*", "/dev/input/*", "/dev/fb*", "/dev/tty*"):
        for path in sorted(glob.glob(pattern)):
            try:
                st = os.stat(path)
                if stat.S_ISCHR(st.st_mode) and os.major(st.st_rdev) == major and os.minor(st.st_rdev) == minor:
                    return path
            except OSError:
                continue
    return None


def write_systemd_runtime_state(leader_pid: int):
    """Populate /run/systemd/{seats,sessions,users} and cgroup v2 session scope."""
    now_us = int(time.time() * 1_000_000)
    mono_us = int(time.monotonic() * 1_000_000)
    for d in ("/run/systemd/seats", "/run/systemd/sessions", "/run/systemd/users"):
        os.makedirs(d, mode=0o755, exist_ok=True)
    os.makedirs("/run/user/0", mode=0o700, exist_ok=True)

    with open(f"/run/systemd/seats/{SEAT_ID}", "w", encoding="utf-8") as f:
        f.write(
            f"IS_SEAT0=1\n"
            f"CAN_MULTI_SESSION=1\n"
            f"CAN_TTY=1\n"
            f"CAN_GRAPHICAL=1\n"
            f"ACTIVE={SESSION_ID}\n"
            f"ACTIVE_UID={USER_UID}\n"
            f"SESSIONS={SESSION_ID}\n"
            f"UIDS={USER_UID}\n"
        )

    with open(f"/run/systemd/sessions/{SESSION_ID}", "w", encoding="utf-8") as f:
        f.write(
            f"UID={USER_UID}\n"
            f"USER={USER_NAME}\n"
            f"ACTIVE=1\n"
            f"STATE=active\n"
            f"REMOTE=0\n"
            f"TYPE=wayland\n"
            f"CLASS=user\n"
            f"SCOPE=session-{SESSION_ID}.scope\n"
            f"SEAT={SEAT_ID}\n"
            f"VTNR={VT_NR}\n"
            f"TTY=tty{VT_NR}\n"
            f"LEADER={leader_pid}\n"
            f"REALTIME={now_us}\n"
            f"MONOTONIC={mono_us}\n"
        )

    with open(f"/run/systemd/users/{USER_UID}", "w", encoding="utf-8") as f:
        f.write(
            f"NAME={USER_NAME}\n"
            f"STATE=active\n"
            f"RUNTIME=/run/user/{USER_UID}\n"
            f"DISPLAY={SESSION_ID}\n"
            f"REAL_SESSIONS={SESSION_ID}\n"
            f"SESSIONS={SESSION_ID}\n"
            f"SEATS={SEAT_ID}\n"
            f"ACTIVE_SESSIONS={SESSION_ID}\n"
            f"ACTIVE_SEATS={SEAT_ID}\n"
        )

    # Create cgroup v2 session scope so processes moved into it are resolved by
    # libsystemd's sd_pid_get_session() -> "1" and sd_pid_get_owner_uid() -> 0.
    try:
        os.makedirs(
            f"/sys/fs/cgroup/user.slice/user-{USER_UID}.slice/session-{SESSION_ID}.scope",
            exist_ok=True,
        )
    except OSError:
        pass


class NilixLogind:
    def __init__(self, conn: Gio.DBusConnection):
        self.conn = conn
        self.start_realtime_us = int(time.time() * 1_000_000)
        self.start_mono_us = int(time.monotonic() * 1_000_000)
        self.leader_pid = os.getpid()
        self.session_type = "wayland"
        self.idle_hint = False
        self.locked_hint = False
        self.controller = None
        self.controller_watch = None
        # (major, minor) -> open master fd held by logind (dup'd on TakeDevice)
        self.taken_devices = {}
        # Write fd -> (GLib source id, (what, who, why, mode, uid, pid)).
        self.inhibitors = {}

        write_systemd_runtime_state(self.leader_pid)
        self._register_objects()

    def _register_objects(self):
        mgr_info = Gio.DBusNodeInfo.new_for_xml(INTROSPECTION_XML)
        self.conn.register_object(
            "/org/freedesktop/login1",
            mgr_info.interfaces[0],
            self._on_manager_call,
            self._on_manager_get_prop,
            None,
        )
        seat_info = Gio.DBusNodeInfo.new_for_xml(SEAT_XML)
        self.conn.register_object(
            SEAT_PATH,
            seat_info.interfaces[0],
            self._on_seat_call,
            self._on_seat_get_prop,
            None,
        )
        sess_info = Gio.DBusNodeInfo.new_for_xml(SESSION_XML)
        self.conn.register_object(
            SESSION_PATH,
            sess_info.interfaces[0],
            self._on_session_call,
            self._on_session_get_prop,
            None,
        )
        user_info = Gio.DBusNodeInfo.new_for_xml(USER_XML)
        self.conn.register_object(
            USER_PATH,
            user_info.interfaces[0],
            self._on_user_call,
            self._on_user_get_prop,
            None,
        )

    def _release_all_devices(self):
        for (major, _minor), fd in list(self.taken_devices.items()):
            if major == 226:
                try:
                    fcntl.ioctl(fd, DRM_IOCTL_DROP_MASTER)
                except OSError:
                    pass
            try:
                os.close(fd)
            except OSError:
                pass
        self.taken_devices.clear()

    def _unwatch_controller(self):
        if self.controller_watch is not None:
            Gio.bus_unwatch_name(self.controller_watch)
            self.controller_watch = None

    def _release_controller(self):
        self.controller = None
        self._unwatch_controller()
        self._release_all_devices()

    def _on_controller_vanished(self, _conn, name):
        if name == self.controller:
            self._release_controller()

    def _connection_credential(self, sender, method):
        if not sender:
            raise ValueError("missing D-Bus sender")
        reply = self.conn.call_sync(
            "org.freedesktop.DBus", "/org/freedesktop/DBus", "org.freedesktop.DBus",
            method, GLib.Variant("(s)", (sender,)), GLib.VariantType.new("(u)"),
            Gio.DBusCallFlags.NONE, 5000, None,
        )
        return reply.unpack()[0]

    def _on_inhibitor_closed(self, w_fd, _condition, _data=None):
        if self.inhibitors.pop(w_fd, None) is not None:
            os.close(w_fd)
        return GLib.SOURCE_REMOVE

    def _inhibit(self, sender, params, inv):
        uid = self._connection_credential(sender, "GetConnectionUnixUser")
        pid = self._connection_credential(sender, "GetConnectionUnixProcessID")
        what, who, why, mode = params.unpack()
        if mode not in VALID_INHIBIT_MODES:
            raise ValueError(f"invalid inhibit mode {mode!r}")
        tokens = what.split(":") if what else []
        if not tokens or any(tok not in VALID_INHIBIT_WHATS for tok in tokens):
            raise ValueError(f"invalid inhibit what {what!r}")
        if len(who) > MAX_INHIBIT_TEXT_LEN or len(why) > MAX_INHIBIT_TEXT_LEN:
            raise ValueError("inhibit metadata exceeds maximum length")
        if len(self.inhibitors) >= MAX_INHIBITORS_TOTAL:
            raise _InhibitLimitError("global inhibitor limit reached")
        uid_count = sum(1 for _, rec in self.inhibitors.values() if rec[4] == uid)
        if uid_count >= MAX_INHIBITORS_PER_UID:
            raise _InhibitLimitError("per-user inhibitor limit reached")
        normalized_what = ":".join(dict.fromkeys(tokens))
        record = (normalized_what, who, why, mode, uid, pid)
        r_fd, w_fd = os.pipe2(os.O_CLOEXEC)
        source = None
        try:
            fd_list = Gio.UnixFDList.new()
            idx = fd_list.append(r_fd)
            if idx < 0:
                raise OSError("could not duplicate inhibitor fd")
            source = GLib.unix_fd_add_full(
                GLib.PRIORITY_DEFAULT, w_fd, GLib.IOCondition.ERR | GLib.IOCondition.HUP,
                self._on_inhibitor_closed,
            )
            if not source:
                raise OSError("could not watch inhibitor pipe")
            inv.return_value_with_unix_fd_list(GLib.Variant("(h)", (idx,)), fd_list)
            self.inhibitors[w_fd] = (source, record)
        finally:
            # UnixFDList duplicates the read fd. A failed watch or D-Bus
            # reply must not leave either end (or the event source) behind.
            os.close(r_fd)
            if w_fd not in self.inhibitors:
                if source:
                    GLib.source_remove(source)
                os.close(w_fd)

    def close(self):
        self._release_controller()
        for w_fd, (source, _) in self.inhibitors.items():
            GLib.source_remove(source)
            os.close(w_fd)
        self.inhibitors.clear()

    # ---------------- Manager ----------------
    def _on_manager_call(self, _conn, sender, _path, _iface, method, params, inv):
        if method == "GetSession":
            sid = params.unpack()[0]
            if sid in ("", "auto", SESSION_ID):
                inv.return_value(GLib.Variant("(o)", (SESSION_PATH,)))
            else:
                inv.return_dbus_error("org.freedesktop.login1.NoSuchSession", f"No session {sid}")
        elif method == "GetSessionByPID":
            inv.return_value(GLib.Variant("(o)", (SESSION_PATH,)))
        elif method == "GetUser":
            uid = params.unpack()[0]
            if uid == USER_UID:
                inv.return_value(GLib.Variant("(o)", (USER_PATH,)))
            else:
                inv.return_dbus_error("org.freedesktop.login1.NoSuchUser", f"No user {uid}")
        elif method == "GetUserByPID":
            inv.return_value(GLib.Variant("(o)", (USER_PATH,)))
        elif method == "GetSeat":
            seat = params.unpack()[0]
            if seat in ("", "auto", SEAT_ID):
                inv.return_value(GLib.Variant("(o)", (SEAT_PATH,)))
            else:
                inv.return_dbus_error("org.freedesktop.login1.NoSuchSeat", f"No seat {seat}")
        elif method == "ListSessions":
            inv.return_value(
                GLib.Variant("(a(susso))", ([(SESSION_ID, USER_UID, USER_NAME, SEAT_ID, SESSION_PATH)],))
            )
        elif method == "ListUsers":
            inv.return_value(GLib.Variant("(a(uso))", ([(USER_UID, USER_NAME, USER_PATH)],)))
        elif method == "ListSeats":
            inv.return_value(GLib.Variant("(a(so))", ([(SEAT_ID, SEAT_PATH)],)))
        elif method == "Inhibit":
            try:
                self._inhibit(sender, params, inv)
            except _InhibitLimitError as exc:
                inv.return_dbus_error("org.freedesktop.DBus.Error.LimitsExceeded", f"Cannot inhibit: {exc}")
            except ValueError as exc:
                inv.return_dbus_error("org.freedesktop.DBus.Error.InvalidArgs", f"Cannot inhibit: {exc}")
            except (GLib.Error, OSError) as exc:
                inv.return_dbus_error("org.freedesktop.DBus.Error.Failed", f"Cannot inhibit: {exc}")
        elif method == "ListInhibitors":
            records = [record for _, record in self.inhibitors.values()]
            inv.return_value(GLib.Variant("(a(ssssuu))", (records,)))
        elif method in ("CanPowerOff", "CanReboot"):
            inv.return_value(GLib.Variant("(s)", ("yes",)))
        elif method in ("CanSuspend", "CanHibernate", "CanHybridSleep", "CanSuspendThenHibernate"):
            inv.return_value(GLib.Variant("(s)", ("no",)))
        elif method in ("ActivateSession", "LockSessions", "UnlockSessions", "PowerOff", "Reboot"):
            inv.return_value(None)
        else:
            inv.return_dbus_error("org.freedesktop.DBus.Error.UnknownMethod", f"Unknown method {method}")

    def _on_manager_get_prop(self, _conn, _sender, _path, _iface, prop):
        if prop in ("BlockInhibited", "DelayInhibited"):
            mode = "block" if prop == "BlockInhibited" else "delay"
            inhibited = set()
            for _, (what, _, _, kind, _, _) in self.inhibitors.values():
                if kind == mode:
                    inhibited.update(what.split(":"))
            return GLib.Variant("s", ":".join(sorted(inhibited)))
        props = {
            "Docked": GLib.Variant("b", False),
            "LidClosed": GLib.Variant("b", False),
            "OnExternalPower": GLib.Variant("b", True),
            "PreparingForShutdown": GLib.Variant("b", False),
            "PreparingForSleep": GLib.Variant("b", False),
            "NAutoVTs": GLib.Variant("u", 6),
            "KillUserProcesses": GLib.Variant("b", False),
            "IdleHint": GLib.Variant("b", self.idle_hint),
            "IdleSinceHint": GLib.Variant("t", 0),
            "IdleSinceHintMonotonic": GLib.Variant("t", 0),
        }
        return props.get(prop)

    # ---------------- Seat ----------------
    def _on_seat_call(self, _conn, _sender, _path, _iface, method, _params, inv):
        if method in ("SwitchTo", "SwitchToNext", "SwitchToPrevious", "ActivateSession"):
            inv.return_value(None)
        else:
            inv.return_dbus_error("org.freedesktop.DBus.Error.UnknownMethod", f"Unknown method {method}")

    def _on_seat_get_prop(self, _conn, _sender, _path, _iface, prop):
        props = {
            "Id": GLib.Variant("s", SEAT_ID),
            "ActiveSession": GLib.Variant("(so)", (SESSION_ID, SESSION_PATH)),
            "CanTTY": GLib.Variant("b", True),
            "CanGraphical": GLib.Variant("b", True),
            "Sessions": GLib.Variant("a(so)", [(SESSION_ID, SESSION_PATH)]),
            "IdleHint": GLib.Variant("b", self.idle_hint),
            "IdleSinceHint": GLib.Variant("t", 0),
            "IdleSinceHintMonotonic": GLib.Variant("t", 0),
        }
        return props.get(prop)

    # ---------------- Session ----------------
    def _on_session_call(self, _conn, sender, _path, _iface, method, params, inv):
        if method in CONTROLLER_METHODS and (self.controller is None or sender != self.controller):
            inv.return_dbus_error("org.freedesktop.login1.NotInControl", "Not the session controller")
            return
        if method == "TakeControl":
            try:
                uid = self._connection_credential(sender, "GetConnectionUnixUser")
            except (GLib.Error, OSError, ValueError):
                uid = None
            if uid not in (0, USER_UID):
                inv.return_dbus_error("org.freedesktop.DBus.Error.AccessDenied", "Not the session user")
                return
            force = params.unpack()[0]
            if self.controller is not None and self.controller != sender and not force:
                inv.return_dbus_error("org.freedesktop.login1.DeviceIsTaken", "Session already controlled")
                return
            if self.controller is not None and self.controller != sender:
                self._release_all_devices()
            self._unwatch_controller()
            try:
                watch = Gio.bus_watch_name_on_connection(
                    self.conn, sender, Gio.BusNameWatcherFlags.NONE, None, self._on_controller_vanished,
                )
            except GLib.Error:
                watch = None
            if not watch:
                self._release_controller()
                inv.return_dbus_error("org.freedesktop.DBus.Error.Failed", "Cannot watch controller")
                return
            self.controller = sender
            self.controller_watch = watch
            inv.return_value(None)
        elif method == "ReleaseControl":
            if self.controller == sender:
                self._release_controller()
            inv.return_value(None)
        elif method == "TakeDevice":
            major, minor = params.unpack()
            key = (major, minor)
            dev_path = find_device_path(major, minor)
            if dev_path is None:
                inv.return_dbus_error(
                    "org.freedesktop.DBus.Error.FileNotFound",
                    f"Device {major}:{minor} not found",
                )
                return
            flags = os.O_RDWR | os.O_CLOEXEC | (os.O_NONBLOCK if major == 13 else 0)
            try:
                fd = self.taken_devices.get(key)
                if fd is None:
                    fd = os.open(dev_path, flags)
                    if major == 226 and minor < 128:
                        try:
                            fcntl.ioctl(fd, DRM_IOCTL_SET_MASTER)
                        except OSError:
                            pass
                    self.taken_devices[key] = fd
                fd_list = Gio.UnixFDList.new()
                idx = fd_list.append(fd)
                inv.return_value_with_unix_fd_list(GLib.Variant("(hb)", (idx, False)), fd_list)
            except OSError as exc:
                inv.return_dbus_error(
                    "org.freedesktop.DBus.Error.Failed",
                    f"Failed to open {dev_path}: {os.strerror(exc.errno or errno.EIO)}",
                )
        elif method == "ReleaseDevice":
            major, minor = params.unpack()
            fd = self.taken_devices.pop((major, minor), None)
            if fd is not None:
                if major == 226 and minor < 128:
                    try:
                        fcntl.ioctl(fd, DRM_IOCTL_DROP_MASTER)
                    except OSError:
                        pass
                try:
                    os.close(fd)
                except OSError:
                    pass
            inv.return_value(None)
        elif method == "PauseDeviceComplete":
            inv.return_value(None)
        elif method in ("SetIdleHint", "SetLockedHint"):
            try:
                uid = self._connection_credential(sender, "GetConnectionUnixUser")
            except (GLib.Error, OSError, ValueError):
                uid = None
            if uid not in (0, USER_UID):
                inv.return_dbus_error("org.freedesktop.DBus.Error.AccessDenied", "Not the session user")
                return
            if method == "SetIdleHint":
                self.idle_hint = bool(params.unpack()[0])
            else:
                self.locked_hint = bool(params.unpack()[0])
            inv.return_value(None)
        elif method == "SetType":
            self.session_type = str(params.unpack()[0])
            inv.return_value(None)
        elif method in ("Activate", "Lock", "Unlock", "SetBrightness"):
            inv.return_value(None)
        else:
            inv.return_dbus_error("org.freedesktop.DBus.Error.UnknownMethod", f"Unknown method {method}")

    def _on_session_get_prop(self, _conn, _sender, _path, _iface, prop):
        props = {
            "Id": GLib.Variant("s", SESSION_ID),
            "User": GLib.Variant("(uo)", (USER_UID, USER_PATH)),
            "Name": GLib.Variant("s", USER_NAME),
            "Timestamp": GLib.Variant("t", self.start_realtime_us),
            "TimestampMonotonic": GLib.Variant("t", self.start_mono_us),
            "VTNr": GLib.Variant("u", VT_NR),
            "Seat": GLib.Variant("(so)", (SEAT_ID, SEAT_PATH)),
            "TTY": GLib.Variant("s", f"tty{VT_NR}"),
            "Display": GLib.Variant("s", ""),
            "Remote": GLib.Variant("b", False),
            "RemoteHost": GLib.Variant("s", ""),
            "RemoteUser": GLib.Variant("s", ""),
            "Service": GLib.Variant("s", "login"),
            "Desktop": GLib.Variant("s", "nilix"),
            "Scope": GLib.Variant("s", f"session-{SESSION_ID}.scope"),
            "Leader": GLib.Variant("u", self.leader_pid),
            "Audit": GLib.Variant("u", 1),
            "Type": GLib.Variant("s", self.session_type),
            "Class": GLib.Variant("s", "user"),
            "Active": GLib.Variant("b", True),
            "State": GLib.Variant("s", "active"),
            "IdleHint": GLib.Variant("b", self.idle_hint),
            "IdleSinceHint": GLib.Variant("t", 0),
            "IdleSinceHintMonotonic": GLib.Variant("t", 0),
            "LockedHint": GLib.Variant("b", self.locked_hint),
        }
        return props.get(prop)

    # ---------------- User ----------------
    def _on_user_call(self, _conn, _sender, _path, _iface, method, _params, inv):
        inv.return_dbus_error("org.freedesktop.DBus.Error.UnknownMethod", f"Unknown method {method}")

    def _on_user_get_prop(self, _conn, _sender, _path, _iface, prop):
        props = {
            "UID": GLib.Variant("u", USER_UID),
            "GID": GLib.Variant("u", USER_UID),
            "Name": GLib.Variant("s", USER_NAME),
            "Timestamp": GLib.Variant("t", self.start_realtime_us),
            "TimestampMonotonic": GLib.Variant("t", self.start_mono_us),
            "RuntimePath": GLib.Variant("s", f"/run/user/{USER_UID}"),
            "Service": GLib.Variant("s", "user@0.service"),
            "Slice": GLib.Variant("s", f"user-{USER_UID}.slice"),
            "Display": GLib.Variant("(so)", (SESSION_ID, SESSION_PATH)),
            "State": GLib.Variant("s", "active"),
            "Sessions": GLib.Variant("a(so)", [(SESSION_ID, SESSION_PATH)]),
            "IdleHint": GLib.Variant("b", self.idle_hint),
            "IdleSinceHint": GLib.Variant("t", 0),
            "IdleSinceHintMonotonic": GLib.Variant("t", 0),
            "Linger": GLib.Variant("b", True),
        }
        return props.get(prop)


def main():
    loop = GLib.MainLoop()
    service = [None]

    def on_bus_acquired(conn, _name):
        service[0] = NilixLogind(conn)

    def on_name_acquired(_conn, name):
        print(f"[nilix-logind] acquired {name} (seat={SEAT_ID}, session={SESSION_ID})", flush=True)

    def on_name_lost(_conn, name):
        print(f"[nilix-logind] lost {name}", file=sys.stderr, flush=True)
        loop.quit()

    def handle_term(_sig, _frame):
        loop.quit()

    signal.signal(signal.SIGTERM, handle_term)
    signal.signal(signal.SIGINT, handle_term)

    owner = Gio.bus_own_name(
        Gio.BusType.SYSTEM,
        "org.freedesktop.login1",
        Gio.BusNameOwnerFlags.REPLACE | Gio.BusNameOwnerFlags.ALLOW_REPLACEMENT,
        on_bus_acquired,
        on_name_acquired,
        on_name_lost,
    )
    try:
        loop.run()
    finally:
        if service[0] is not None:
            service[0].close()
        Gio.bus_unown_name(owner)


if __name__ == "__main__":
    main()
