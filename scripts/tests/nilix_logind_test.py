"""login1 method dispatch with a fake bus, real pipes, and poll events."""

import importlib.util
import os
import select
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ASSET = Path(__file__).resolve().parents[1] / "iso/assets/nilix-logind.py"


class Variant:
    def __init__(self, signature, value):
        self.signature = signature
        self.value = value

    def unpack(self):
        return self.value


class FDList:
    def append(self, fd):
        self.fd = fd
        return 0


class BusError(Exception):
    pass


class LogindTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.sources = {}
        self.uid = 1000
        self.pid = 123
        self.bus = mock.Mock()
        self.bus.call_sync.side_effect = self.credential
        self.gio = SimpleNamespace(
            DBusConnection=object,
            DBusCallFlags=SimpleNamespace(NONE=0),
            BusNameWatcherFlags=SimpleNamespace(NONE=0),
            UnixFDList=SimpleNamespace(new=FDList),
            bus_watch_name_on_connection=mock.Mock(side_effect=self.watch),
            bus_unwatch_name=mock.Mock(side_effect=lambda n: self.events.append(("unwatch", n))),
        )
        self.glib = SimpleNamespace(
            Variant=Variant,
            VariantType=SimpleNamespace(new=str),
            Error=BusError,
            IOCondition=SimpleNamespace(ERR=select.POLLERR, HUP=select.POLLHUP),
            PRIORITY_DEFAULT=0,
            SOURCE_REMOVE=False,
            unix_fd_add_full=mock.Mock(side_effect=self.add_source),
            source_remove=mock.Mock(side_effect=self.sources.pop),
        )
        spec = importlib.util.spec_from_file_location("nilix_logind", ASSET)
        self.module = importlib.util.module_from_spec(spec)
        with mock.patch.dict(
            sys.modules,
            {
                "gi": mock.Mock(),
                "gi.repository": SimpleNamespace(Gio=self.gio, GLib=self.glib),
            },
        ):
            spec.loader.exec_module(self.module)
        self.module.USER_UID = 1000
        with (
            mock.patch.object(self.module, "write_systemd_runtime_state"),
            mock.patch.object(self.module.NilixLogind, "_register_objects"),
        ):
            self.service = self.module.NilixLogind(self.bus)
        self.addCleanup(self.service.close)

    def credential(self, dest, path, iface, method, args, reply_type, flags, timeout, cancel):
        self.assertEqual(
            (dest, path, iface),
            (
                "org.freedesktop.DBus",
                "/org/freedesktop/DBus",
                "org.freedesktop.DBus",
            ),
        )
        self.assertEqual(args.signature, "(s)")
        self.assertEqual(reply_type, "(u)")
        value = {"GetConnectionUnixUser": self.uid, "GetConnectionUnixProcessID": self.pid}[method]
        return Variant("(u)", (value,))

    def watch(self, conn, name, flags, appeared, vanished):
        self.events.append(("watch", name))
        return len(self.events)

    def add_source(self, priority, fd, conditions, callback):
        self.assertEqual(priority, self.glib.PRIORITY_DEFAULT)
        self.assertEqual(conditions, select.POLLERR | select.POLLHUP)
        source = self.glib.unix_fd_add_full.call_count
        self.sources[source] = (fd, callback)
        return source

    def call(self, method, *args, sender=":1.1", manager=False, inv=None):
        if inv is None:
            inv = mock.Mock()
        handler = self.service._on_manager_call if manager else self.service._on_session_call
        handler(self.bus, sender, None, None, method, Variant("", args), inv)
        return inv

    def assert_denied(self, inv, error):
        inv.return_dbus_error.assert_called_once_with(error, mock.ANY)
        inv.return_value.assert_not_called()
        inv.return_value_with_unix_fd_list.assert_not_called()

    def assert_closed(self, fd):
        with self.assertRaises(OSError):
            os.fstat(fd)

    def test_controller_required_before_any_device_or_property_change(self):
        methods = {
            "TakeDevice": (13, 64),
            "ReleaseDevice": (13, 64),
            "PauseDeviceComplete": (13, 64),
            "SetBrightness": ("backlight", "panel", 90),
            "SetType": ("x11",),
        }
        r_fd, w_fd = os.pipe()
        self.addCleanup(os.close, r_fd)
        self.service.taken_devices[(13, 64)] = w_fd
        with mock.patch.object(self.module, "find_device_path") as lookup:
            for controller, sender in ((None, None), (None, ":1.1"), (":1.2", ":1.1")):
                self.service.controller = controller
                for method, args in methods.items():
                    with self.subTest(method=method, controller=controller, sender=sender):
                        inv = self.call(method, *args, sender=sender)
                        self.assert_denied(inv, "org.freedesktop.login1.NotInControl")
            lookup.assert_not_called()
        self.assertEqual(self.service.session_type, "wayland")
        self.assertEqual(self.service.taken_devices, {(13, 64): w_fd})
        os.fstat(w_fd)

    def test_active_controller_can_use_all_five_methods(self):
        self.call("TakeControl", False).return_value.assert_called_once_with(None)
        with (
            tempfile.NamedTemporaryFile() as device,
            mock.patch.object(self.module, "find_device_path", return_value=device.name),
        ):
            inv = self.call("TakeDevice", 13, 64)
            reply, fds = inv.return_value_with_unix_fd_list.call_args.args
            self.assertEqual(reply.unpack(), (0, False))
            fd = self.service.taken_devices[(13, 64)]
            self.assertEqual(fd, fds.fd)
            self.call("SetType", "x11").return_value.assert_called_once_with(None)
            self.assertEqual(self.service.session_type, "x11")
            self.call("SetBrightness", "backlight", "panel", 90).return_value.assert_called_once_with(None)
            self.call("PauseDeviceComplete", 13, 64).return_value.assert_called_once_with(None)
            self.call("ReleaseDevice", 13, 64).return_value.assert_called_once_with(None)
            self.assert_closed(fd)

    def test_take_control_uses_bus_uid_and_fails_closed_even_with_force(self):
        self.uid = 0
        self.call("TakeControl", False)
        self.assertEqual(self.service.controller, ":1.1")
        self.uid = 2000
        for force in (True, False):
            inv = self.call("TakeControl", force, sender=":1.2")
            self.assert_denied(inv, "org.freedesktop.DBus.Error.AccessDenied")
            args = self.bus.call_sync.call_args.args
            self.assertEqual(args[3], "GetConnectionUnixUser")
            self.assertEqual(args[4].unpack(), (":1.2",))
        self.bus.call_sync.side_effect = BusError("no owner")
        inv = self.call("TakeControl", True, sender=":1.2")
        self.assert_denied(inv, "org.freedesktop.DBus.Error.AccessDenied")
        self.assertEqual(self.service.controller, ":1.1")
        self.assertEqual(self.events, [("watch", ":1.1")])

    def test_repeat_handoff_stale_vanish_and_release(self):
        self.call("TakeControl", False)
        r_fd, w_fd = os.pipe()
        self.addCleanup(os.close, r_fd)
        self.service.taken_devices[(13, 64)] = w_fd
        self.call("TakeControl", False)
        self.assertEqual(self.events, [("watch", ":1.1"), ("unwatch", 1), ("watch", ":1.1")])
        os.fstat(w_fd)
        self.assert_denied(
            self.call("TakeControl", False, sender=":1.2"),
            "org.freedesktop.login1.DeviceIsTaken",
        )
        self.call("TakeControl", True, sender=":1.2")
        self.assert_closed(w_fd)
        self.assertEqual(self.events[-2:], [("unwatch", 3), ("watch", ":1.2")])
        self.service._on_controller_vanished(self.bus, ":1.1")
        self.assertEqual(self.service.controller, ":1.2")
        self.call("ReleaseControl", sender=":1.2")
        self.assertEqual(self.events[-1], ("unwatch", 5))
        self.assertIsNone(self.service.controller)
        self.assertIsNone(self.service.controller_watch)

    def test_failed_watch_does_not_leave_controller(self):
        self.gio.bus_watch_name_on_connection.side_effect = BusError("watch failed")
        inv = self.call("TakeControl", False)
        self.assert_denied(inv, "org.freedesktop.DBus.Error.Failed")
        self.assertIsNone(self.service.controller)

    def test_current_controller_disappearing_releases_watch_and_devices(self):
        self.call("TakeControl", False)
        r_fd, w_fd = os.pipe()
        self.addCleanup(os.close, r_fd)
        self.service.taken_devices[(13, 64)] = w_fd
        vanished = self.gio.bus_watch_name_on_connection.call_args.args[-1]
        vanished(self.bus, ":1.1")
        self.assert_closed(w_fd)
        self.assertFalse(self.service.taken_devices)
        self.gio.bus_unwatch_name.assert_called_once_with(1)
        self.assertIsNone(self.service.controller_watch)
        self.assertIsNone(self.service.controller)
        self.assert_denied(self.call("SetType", "x11"), "org.freedesktop.login1.NotInControl")

    def inhibit(self, what="sleep", mode="block"):
        inv = mock.Mock()

        # Duplicate the client's read end while the server's fd is still valid.
        def receive(reply, fds):
            self.assertEqual(reply.unpack(), (0,))
            inv.client_fd = os.dup(fds.fd)

        inv.return_value_with_unix_fd_list.side_effect = receive
        self.call("Inhibit", what, "test", "busy", mode, manager=True, inv=inv)
        inv.return_dbus_error.assert_not_called()
        return inv.client_fd

    def records(self):
        reply = self.call("ListInhibitors", manager=True).return_value.call_args.args[0]
        self.assertEqual(reply.signature, "(a(ssssuu))")
        return reply.unpack()[0]

    def test_inhibitors_live_until_last_read_end_closes(self):
        self.assertEqual(self.records(), [])
        first = self.inhibit("sleep:idle")
        dup = os.dup(first)
        second = self.inhibit("shutdown", "delay")
        self.addCleanup(os.close, second)
        self.assertEqual(
            self.records(),
            [
                ("sleep:idle", "test", "busy", "block", self.uid, self.pid),
                ("shutdown", "test", "busy", "delay", self.uid, self.pid),
            ],
        )
        prop = self.service._on_manager_get_prop
        self.assertEqual(prop(None, None, None, None, "BlockInhibited").unpack(), "idle:sleep")
        self.assertEqual(prop(None, None, None, None, "DelayInhibited").unpack(), "shutdown")
        writer, callback = self.sources[1]
        poller = select.poll()
        poller.register(writer, select.POLLERR | select.POLLHUP)
        os.close(first)
        self.assertEqual(poller.poll(0), [])
        os.close(dup)
        self.assertTrue(poller.poll(100))
        self.assertFalse(callback(writer, select.POLLERR))
        self.sources.pop(1)  # GLib removes the source when the callback returns False.
        self.assert_closed(writer)
        self.assertEqual(self.records(), [("shutdown", "test", "busy", "delay", self.uid, self.pid)])
        self.assertEqual(prop(None, None, None, None, "BlockInhibited").unpack(), "")

    def test_teardown_removes_sources_and_closes_all_writers_once(self):
        self.call("TakeControl", False)
        for _ in range(4):
            self.addCleanup(os.close, self.inhibit())
        writers = list(self.service.inhibitors)
        self.service.close()
        self.service.close()
        self.assertFalse(self.sources)
        self.assertEqual(self.records(), [])
        self.assertEqual(self.glib.source_remove.call_count, 4)
        self.gio.bus_unwatch_name.assert_called_once_with(1)
        for fd in writers:
            self.assert_closed(fd)

    def test_inhibitor_setup_failure_closes_both_fds(self):
        original = os.pipe2
        for fail_watch in (True, False):
            r_fd, w_fd = original(os.O_CLOEXEC)
            inv = mock.Mock()
            inv.return_value_with_unix_fd_list.side_effect = BusError("cannot reply")
            self.glib.unix_fd_add_full.side_effect = (
                BusError("cannot watch") if fail_watch else self.add_source
            )
            with mock.patch.object(os, "pipe2", return_value=(r_fd, w_fd)):
                self.call("Inhibit", "sleep", "test", "busy", "block", inv=inv, manager=True)
            inv.return_dbus_error.assert_called_once_with("org.freedesktop.DBus.Error.Failed", mock.ANY)
            self.assert_closed(r_fd)
            self.assert_closed(w_fd)
            self.assertFalse(self.sources)
            self.assertEqual(self.records(), [])

    def test_inhibit_validates_fields_and_enforces_per_uid_limit(self):
        for bad in (
            ("", "test", "busy", "block"),
            ("sleep:unknown", "test", "busy", "block"),
            ("sleep", "test", "busy", "invalid"),
            ("sleep", "x" * 300, "busy", "block"),
        ):
            inv = mock.Mock()
            self.call("Inhibit", *bad, inv=inv, manager=True)
            inv.return_dbus_error.assert_called_once_with(
                "org.freedesktop.DBus.Error.InvalidArgs", mock.ANY
            )

        self.uid = 2000
        for _ in range(self.module.MAX_INHIBITORS_PER_UID):
            self.addCleanup(os.close, self.inhibit())
        inv = mock.Mock()
        self.call("Inhibit", "sleep", "test", "busy", "block", inv=inv, manager=True)
        inv.return_dbus_error.assert_called_once_with(
            "org.freedesktop.DBus.Error.LimitsExceeded", mock.ANY
        )

    def test_set_idle_and_locked_hint_require_session_user(self):
        self.uid = 2000
        for method in ("SetIdleHint", "SetLockedHint"):
            inv = mock.Mock()
            self.call(method, True, inv=inv)
            inv.return_dbus_error.assert_called_once_with(
                "org.freedesktop.DBus.Error.AccessDenied", mock.ANY
            )
        self.assertFalse(self.service.idle_hint)
        self.assertFalse(self.service.locked_hint)

        self.uid = 1000
        self.call("SetIdleHint", True)
        self.call("SetLockedHint", True)
        self.assertTrue(self.service.idle_hint)
        self.assertTrue(self.service.locked_hint)


if __name__ == "__main__":
    unittest.main()
