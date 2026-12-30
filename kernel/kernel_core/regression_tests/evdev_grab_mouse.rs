// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 Zero-kernel Contributors

//! Regression tests for evdev grab isolation, EVIOCREVOKE serialization,
//! pre-grab unread event preservation, and contended multi-pointer mouse
//! button draining.

extern crate std;

use super::*;

const TEST_EVIOCGRAB: u64 = (1u64 << 30) | (4u64 << 16) | ((b'E' as u64) << 8) | 0x90;
const TEST_EVIOCREVOKE: u64 = TEST_EVIOCGRAB + 1;

fn drain_legacy_mice() -> usize {
    let mut count = 0;
    while drivers::keyboard::pop_mouse_packet().is_some() {
        count += 1;
    }
    count
}

fn reset_mouse_state() {
    drain_pending_mouse_disconnects();
    {
        let _guard = MOUSE_EVDEV_LOCK.lock();
        let mut table = MOUSE_SOURCE_BUTTONS.lock();
        table.buttons = [None; MAX_MOUSE_SOURCES];
        table.drain_batch = [None; PENDING_POINTER_DRAIN_BATCH];
        table.drain_overflow_buttons = [None; MAX_MOUSE_SOURCES];
        table.drain_overflow_disconnect_owners = [None; MAX_MOUSE_SOURCES];
        table.drain_pre_table = [None; MAX_MOUSE_SOURCES];
        MOUSE_PREV_BUTTONS.store(0, Ordering::Release);
        LEGACY_MICE_BUTTONS.store(0, Ordering::Release);
        PENDING_LEGACY_MICE_MASK.store(NO_PENDING_LEGACY_SYNC, Ordering::Release);
        with_pending_pointer_lock(|state| {
            state.queue = [None; PENDING_POINTER_QUEUE_CAP];
            state.head = 0;
            state.len = 0;
            state.overflow_active = false;
            state.overflow_seq = 0;
            state.overflow_tablet_pos = None;
            state.overflow_disconnect_owners = [None; MAX_MOUSE_SOURCES];
            state.overflow_buttons = [None; MAX_MOUSE_SOURCES];
            PENDING_POINTER_EVENTS.store(false, Ordering::Release);
        });
        for word in &PENDING_MOUSE_DISCONNECT_SLOTS {
            word.store(0, Ordering::Release);
        }
    }
    set_abs_tablet_attached(false);
    let _ = drain_legacy_mice();
}

#[test]
fn grab_release_preserves_unread_pre_grab_and_efault_retry_events() {
    let _lock = tests::EVDEV_TEST_LOCK.lock();
    for mouse in [false, true] {
        let owner = EvdevEndpoint::open_with_kind(mouse).unwrap();
        let peer = EvdevEndpoint::open_with_kind(mouse).unwrap();

        let pre_ev = InputEvent {
            tv_sec: 100,
            tv_usec: 1,
            type_: EV_KEY,
            code: if mouse { BTN_LEFT } else { 30 },
            value: 1,
        };
        let priv_ev = InputEvent {
            tv_sec: 100,
            tv_usec: 2,
            type_: EV_KEY,
            code: if mouse { BTN_RIGHT } else { 31 },
            value: 1,
        };
        let post_ev = InputEvent {
            tv_sec: 100,
            tv_usec: 3,
            type_: EV_KEY,
            code: if mouse { BTN_MIDDLE } else { 32 },
            value: 1,
        };

        assert_eq!(peer.write(&pre_ev.to_le_bytes()), Ok(INPUT_EVENT_SIZE));

        // Simulate a failed copyout (EFAULT) before owner acquires the grab so
        // `pre_ev` remains unread at `peer`'s cursor.
        let mut buf = [0u8; INPUT_EVENT_SIZE * 4];
        assert_eq!(
            peer.read_with_commit(&mut buf, true, &mut |_| Err(SyscallError::EFAULT)),
            Err(SyscallError::EFAULT)
        );

        assert_eq!(
            handle_evdev_ioctl(owner.client_id(), TEST_EVIOCGRAB, 1),
            Ok(0)
        );
        assert_eq!(owner.write(&priv_ev.to_le_bytes()), Ok(INPUT_EVENT_SIZE));
        assert!(!poll_evdev_client(peer.client_id()).readable);
        assert_eq!(peer.read(&mut buf, true), Err(SyscallError::EAGAIN));

        // Release grab: peer must still observe `pre_ev` and skip `priv_ev`.
        assert_eq!(
            handle_evdev_ioctl(owner.client_id(), TEST_EVIOCGRAB, 0),
            Ok(0)
        );
        assert!(poll_evdev_client(peer.client_id()).readable);
        assert_eq!(peer.write(&post_ev.to_le_bytes()), Ok(INPUT_EVENT_SIZE));

        let n = peer.read(&mut buf, true).expect("peer reads pre + post");
        assert_eq!(n, INPUT_EVENT_SIZE * 2);
        let first = InputEvent::from_le_bytes(buf[..INPUT_EVENT_SIZE].try_into().unwrap());
        let second = InputEvent::from_le_bytes(
            buf[INPUT_EVENT_SIZE..INPUT_EVENT_SIZE * 2]
                .try_into()
                .unwrap(),
        );
        assert_eq!(first, pre_ev);
        assert_eq!(second, post_ev);
        assert!(!poll_evdev_client(peer.client_id()).readable);
        assert_eq!(peer.read(&mut buf, true), Err(SyscallError::EAGAIN));
    }
}

#[test]
fn readable_head_rejects_revoked_client_under_grab_lock() {
    let _lock = tests::EVDEV_TEST_LOCK.lock();
    let client = EvdevEndpoint::open_new().unwrap();
    let ev = InputEvent {
        tv_sec: 1,
        tv_usec: 1,
        type_: EV_KEY,
        code: 30,
        value: 1,
    };
    assert_eq!(client.write(&ev.to_le_bytes()), Ok(INPUT_EVENT_SIZE));
    assert_eq!(
        handle_evdev_ioctl(client.client_id(), TEST_EVIOCREVOKE, 0),
        Ok(0)
    );
    assert_eq!(client.inner.readable_head(), Err(SyscallError::ENODEV));
    let status = poll_evdev_client(client.client_id());
    assert!(!status.readable && status.hup && status.err);
    let mut buf = [0u8; INPUT_EVENT_SIZE];
    assert_eq!(client.read(&mut buf, true), Err(SyscallError::ENODEV));
}

#[test]
fn stashed_mouse_buttons_during_grab_do_not_leak_after_ungrab() {
    let _lock = tests::EVDEV_TEST_LOCK.lock();
    let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    reset_mouse_state();

    let owner = EvdevEndpoint::open_new_mouse().unwrap();
    let peer = EvdevEndpoint::open_new_mouse().unwrap();

    assert_eq!(
        handle_evdev_ioctl(owner.client_id(), TEST_EVIOCGRAB, 1),
        Ok(0)
    );

    // Stash a mouse button press while `MOUSE_EVDEV_LOCK` is contended under grab.
    {
        let _guard = MOUSE_EVDEV_LOCK.lock();
        push_mouse_packet_irq(1, 0, 0, 0);
    }

    // Release grab BEFORE the deferred drain runs.
    assert_eq!(
        handle_evdev_ioctl(owner.client_id(), TEST_EVIOCGRAB, 0),
        Ok(0)
    );

    // Even a subsequent contended packet with unchanged buttons after ungrab
    // must not rewrite the grabbed transition's owner to 0.
    {
        let _guard = MOUSE_EVDEV_LOCK.lock();
        push_mouse_packet_irq(1, 5, 0, 0);
    }

    drain_pending_mouse_disconnects();

    let mut buf = [0u8; INPUT_EVENT_SIZE * 4];
    // Peer must NOT receive the grabbed press event after ungrab.
    assert!(!poll_evdev_client(peer.client_id()).readable);
    assert_eq!(peer.read(&mut buf, true), Err(SyscallError::EAGAIN));

    // Owner still receives its own grabbed press + SYN_REPORT.
    let n = owner
        .read(&mut buf, true)
        .expect("owner reads grabbed press");
    assert_eq!(n, INPUT_EVENT_SIZE * 2);
    let key = InputEvent::from_le_bytes(buf[..INPUT_EVENT_SIZE].try_into().unwrap());
    let syn = InputEvent::from_le_bytes(
        buf[INPUT_EVENT_SIZE..INPUT_EVENT_SIZE * 2]
            .try_into()
            .unwrap(),
    );
    assert_eq!((key.type_, key.code, key.value), (EV_KEY, BTN_LEFT, 1));
    assert_eq!((syn.type_, syn.code, syn.value), (EV_SYN, SYN_REPORT, 0));

    // Also test a mixed-owner batch on the same pointer: release BTN_LEFT during
    // grab, then after ungrab press BTN_RIGHT while still contended. Peer must
    // see only BTN_RIGHT press (not the grabbed BTN_LEFT release).
    assert_eq!(
        handle_evdev_ioctl(owner.client_id(), TEST_EVIOCGRAB, 1),
        Ok(0)
    );
    {
        let _guard = MOUSE_EVDEV_LOCK.lock();
        push_mouse_packet_irq(0, 0, 0, 0);
    }
    assert_eq!(
        handle_evdev_ioctl(owner.client_id(), TEST_EVIOCGRAB, 0),
        Ok(0)
    );
    {
        let _guard = MOUSE_EVDEV_LOCK.lock();
        push_mouse_packet_irq(0x02, 0, 0, 0);
    }
    drain_pending_mouse_disconnects();

    let peer_n = peer.read(&mut buf, true).expect("peer sees only BTN_RIGHT");
    assert_eq!(peer_n, INPUT_EVENT_SIZE * 2);
    let pkey = InputEvent::from_le_bytes(buf[..INPUT_EVENT_SIZE].try_into().unwrap());
    let psyn = InputEvent::from_le_bytes(
        buf[INPUT_EVENT_SIZE..INPUT_EVENT_SIZE * 2]
            .try_into()
            .unwrap(),
    );
    assert_eq!((pkey.type_, pkey.code, pkey.value), (EV_KEY, BTN_RIGHT, 1));
    assert_eq!((psyn.type_, psyn.code, psyn.value), (EV_SYN, SYN_REPORT, 0));

    let owner_n = owner
        .read(&mut buf, true)
        .expect("owner sees BTN_LEFT release and BTN_RIGHT press");
    assert_eq!(owner_n, INPUT_EVENT_SIZE * 4);
    let o0 = InputEvent::from_le_bytes(buf[..INPUT_EVENT_SIZE].try_into().unwrap());
    let o1 = InputEvent::from_le_bytes(
        buf[INPUT_EVENT_SIZE..INPUT_EVENT_SIZE * 2]
            .try_into()
            .unwrap(),
    );
    let o2 = InputEvent::from_le_bytes(
        buf[INPUT_EVENT_SIZE * 2..INPUT_EVENT_SIZE * 3]
            .try_into()
            .unwrap(),
    );
    let o3 = InputEvent::from_le_bytes(
        buf[INPUT_EVENT_SIZE * 3..INPUT_EVENT_SIZE * 4]
            .try_into()
            .unwrap(),
    );
    assert_eq!((o0.type_, o0.code, o0.value), (EV_KEY, BTN_LEFT, 0));
    assert_eq!((o1.type_, o1.code, o1.value), (EV_SYN, SYN_REPORT, 0));
    assert_eq!((o2.type_, o2.code, o2.value), (EV_KEY, BTN_RIGHT, 1));
    assert_eq!((o3.type_, o3.code, o3.value), (EV_SYN, SYN_REPORT, 0));

    reset_mouse_state();
}

#[test]
fn contended_multi_pointer_handoff_emits_no_phantom_release_or_repress() {
    let _lock = tests::EVDEV_TEST_LOCK.lock();
    let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    reset_mouse_state();

    let mouse = EvdevEndpoint::open_new_mouse().unwrap();
    let mut buf = [0u8; INPUT_EVENT_SIZE * 4];

    // Pointer A (PS/2, source_key = 0) holds BTN_LEFT.
    push_mouse_packet_for_source_irq(0, 1, 0, 0, 0);
    assert_eq!(mouse.read(&mut buf, true), Ok(INPUT_EVENT_SIZE * 2));
    let _ = drain_legacy_mice();

    // Under contention, pointer B (USB 0x103) presses BTN_LEFT before
    // pointer A (PS/2, source_key = 0) releases BTN_LEFT. Replaying in
    // chronological order keeps aggregate BTN_LEFT continuously held.
    {
        let _guard = MOUSE_EVDEV_LOCK.lock();
        push_mouse_packet_for_source_irq(0x103, 1, 0, 0, 0);
        push_mouse_packet_for_source_irq(0, 0, 0, 0, 0);
    }

    drain_pending_mouse_disconnects();

    // Aggregate BTN_LEFT remained held across the handoff: neither evdev nor
    // legacy `/dev/input/mice` should emit a phantom release or re-press.
    assert!(!poll_evdev_client(mouse.client_id()).readable);
    assert_eq!(mouse.read(&mut buf, true), Err(SyscallError::EAGAIN));
    assert_eq!(drain_legacy_mice(), 0);

    // Releasing pointer B must now emit exactly one BTN_LEFT release.
    push_mouse_packet_for_source_irq(0x103, 0, 0, 0, 0);
    let n = mouse.read(&mut buf, true).expect("release from pointer B");
    assert_eq!(n, INPUT_EVENT_SIZE * 2);
    let key = InputEvent::from_le_bytes(buf[..INPUT_EVENT_SIZE].try_into().unwrap());
    assert_eq!((key.type_, key.code, key.value), (EV_KEY, BTN_LEFT, 0));

    disconnect_mouse_slot_irq(1);
    reset_mouse_state();
}

#[test]
fn stashed_tablet_events_during_grab_do_not_leak_after_ungrab() {
    let _lock = tests::EVDEV_TEST_LOCK.lock();
    let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    reset_mouse_state();
    set_abs_tablet_attached(true);

    let owner = EvdevEndpoint::open_new_mouse().unwrap();
    let peer = EvdevEndpoint::open_new_mouse().unwrap();

    assert_eq!(
        handle_evdev_ioctl(owner.client_id(), TEST_EVIOCGRAB, 1),
        Ok(0)
    );

    {
        let _guard = MOUSE_EVDEV_LOCK.lock();
        push_tablet_packet_for_source_irq(0x201, 1, 12_345, 23_456, 2);
    }

    // Release grab before draining the stashed tablet packet.
    assert_eq!(
        handle_evdev_ioctl(owner.client_id(), TEST_EVIOCGRAB, 0),
        Ok(0)
    );

    drain_pending_mouse_disconnects();

    let mut buf = [0u8; INPUT_EVENT_SIZE * 8];
    assert!(!poll_evdev_client(peer.client_id()).readable);
    assert_eq!(peer.read(&mut buf, true), Err(SyscallError::EAGAIN));

    let owner_n = owner
        .read(&mut buf, true)
        .expect("owner receives grabbed tablet button, coords, and wheel");
    assert_eq!(owner_n, INPUT_EVENT_SIZE * 5);
    let expected = [
        (EV_KEY, BTN_LEFT, 1),
        (EV_ABS, ABS_X, 12_345),
        (EV_ABS, ABS_Y, 23_456),
        (EV_REL, REL_WHEEL, 2),
        (EV_SYN, SYN_REPORT, 0),
    ];
    for (idx, exp) in expected.iter().enumerate() {
        let off = idx * INPUT_EVENT_SIZE;
        let ev = InputEvent::from_le_bytes(buf[off..off + INPUT_EVENT_SIZE].try_into().unwrap());
        assert_eq!((ev.type_, ev.code, ev.value), *exp);
    }

    disconnect_mouse_slot_irq(2);
    reset_mouse_state();
}

#[test]
fn batched_press_then_release_under_grab_preserves_final_release_owner() {
    let _lock = tests::EVDEV_TEST_LOCK.lock();
    let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    reset_mouse_state();

    let owner = EvdevEndpoint::open_new_mouse().unwrap();
    let peer = EvdevEndpoint::open_new_mouse().unwrap();
    let mut buf = [0u8; INPUT_EVENT_SIZE * 4];

    // Pointer A holds BTN_LEFT before contention.
    push_mouse_packet_for_source_irq(0, 1, 0, 0, 0);
    assert_eq!(owner.read(&mut buf, true), Ok(INPUT_EVENT_SIZE * 2));
    assert_eq!(peer.read(&mut buf, true), Ok(INPUT_EVENT_SIZE * 2));

    {
        let _guard = MOUSE_EVDEV_LOCK.lock();
        // B presses BTN_LEFT (ungrabbed), A releases BTN_LEFT (ungrabbed),
        // then owner grabs and B releases BTN_LEFT (under grab).
        push_mouse_packet_for_source_irq(0x103, 1, 0, 0, 0);
        push_mouse_packet_for_source_irq(0, 0, 0, 0, 0);
        assert_eq!(
            handle_evdev_ioctl(owner.client_id(), TEST_EVIOCGRAB, 1),
            Ok(0)
        );
        push_mouse_packet_for_source_irq(0x103, 0, 0, 0, 0);
    }

    assert_eq!(
        handle_evdev_ioctl(owner.client_id(), TEST_EVIOCGRAB, 0),
        Ok(0)
    );
    drain_pending_mouse_disconnects();

    // Final release happened under owner's grab; peer must not observe it.
    assert!(!poll_evdev_client(peer.client_id()).readable);
    assert_eq!(peer.read(&mut buf, true), Err(SyscallError::EAGAIN));

    let owner_n = owner
        .read(&mut buf, true)
        .expect("owner observes private release");
    assert_eq!(owner_n, INPUT_EVENT_SIZE * 2);
    let key = InputEvent::from_le_bytes(buf[..INPUT_EVENT_SIZE].try_into().unwrap());
    assert_eq!((key.type_, key.code, key.value), (EV_KEY, BTN_LEFT, 0));

    disconnect_mouse_slot_irq(1);
    reset_mouse_state();
}

#[test]
fn contended_mouse_to_tablet_handoff_emits_no_phantom_button_transition() {
    let _lock = tests::EVDEV_TEST_LOCK.lock();
    let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    reset_mouse_state();
    set_abs_tablet_attached(true);

    let mouse = EvdevEndpoint::open_new_mouse().unwrap();
    let mut buf = [0u8; INPUT_EVENT_SIZE * 8];

    // Mouse holds BTN_LEFT.
    push_mouse_packet_for_source_irq(0, 1, 0, 0, 0);
    assert_eq!(mouse.read(&mut buf, true), Ok(INPUT_EVENT_SIZE * 2));
    let _ = drain_legacy_mice();

    // Under contention, tablet presses BTN_LEFT (at current coords) while
    // mouse releases BTN_LEFT before draining.
    let cur_x = MOUSE_LAST_ABS_X.load(Ordering::Acquire) as u16;
    let cur_y = MOUSE_LAST_ABS_Y.load(Ordering::Acquire) as u16;
    {
        let _guard = MOUSE_EVDEV_LOCK.lock();
        push_tablet_packet_for_source_irq(0x201, 1, cur_x, cur_y, 0);
        push_mouse_packet_for_source_irq(0, 0, 0, 0, 0);
    }

    drain_pending_mouse_disconnects();

    // Continuous aggregate BTN_LEFT: no evdev button transition and no legacy
    // `/dev/input/mice` packet.
    assert!(!poll_evdev_client(mouse.client_id()).readable);
    assert_eq!(mouse.read(&mut buf, true), Err(SyscallError::EAGAIN));
    assert_eq!(drain_legacy_mice(), 0);

    disconnect_mouse_slot_irq(2);
    reset_mouse_state();
}

#[test]
fn ungrab_after_revoke_returns_enodev_not_einval() {
    let _lock = tests::EVDEV_TEST_LOCK.lock();
    let client = EvdevEndpoint::open_new().unwrap();
    assert_eq!(
        handle_evdev_ioctl(client.client_id(), TEST_EVIOCGRAB, 1),
        Ok(0)
    );
    assert_eq!(
        handle_evdev_ioctl(client.client_id(), TEST_EVIOCREVOKE, 0),
        Ok(0)
    );
    assert_eq!(
        handle_evdev_ioctl(client.client_id(), TEST_EVIOCGRAB, 0),
        Err(SyscallError::ENODEV)
    );
}

#[test]
fn stashed_tablet_axes_track_grab_ownership_independently() {
    let _lock = tests::EVDEV_TEST_LOCK.lock();
    let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    reset_mouse_state();
    set_abs_tablet_attached(true);

    let owner = EvdevEndpoint::open_new_mouse().unwrap();
    let peer = EvdevEndpoint::open_new_mouse().unwrap();
    let mut buf = [0u8; INPUT_EVENT_SIZE * 8];

    // Establish baseline coordinates (100, 200).
    push_tablet_packet_for_source_irq(0x201, 0, 100, 200, 0);
    let _ = owner.read(&mut buf, true);
    let _ = peer.read(&mut buf, true);

    assert_eq!(
        handle_evdev_ioctl(owner.client_id(), TEST_EVIOCGRAB, 1),
        Ok(0)
    );
    {
        let _guard = MOUSE_EVDEV_LOCK.lock();
        // Move X under grab, ungrab, then move only Y before draining.
        push_tablet_packet_for_source_irq(0x201, 0, 500, 200, 0);
        assert_eq!(
            handle_evdev_ioctl(owner.client_id(), TEST_EVIOCGRAB, 0),
            Ok(0)
        );
        push_tablet_packet_for_source_irq(0x201, 0, 500, 600, 0);
    }

    drain_pending_mouse_disconnects();

    // Peer must see only Y=600 + SYN_REPORT, never the grabbed X=500.
    let peer_n = peer.read(&mut buf, true).expect("peer reads public Y");
    assert_eq!(peer_n, INPUT_EVENT_SIZE * 2);
    let y_ev = InputEvent::from_le_bytes(buf[..INPUT_EVENT_SIZE].try_into().unwrap());
    assert_eq!((y_ev.type_, y_ev.code, y_ev.value), (EV_ABS, ABS_Y, 600));

    // Owner sees both grabbed X=500 and public Y=600.
    let owner_n = owner.read(&mut buf, true).expect("owner reads X and Y");
    assert_eq!(owner_n, INPUT_EVENT_SIZE * 4);
    let expected = [
        (EV_ABS, ABS_X, 500),
        (EV_SYN, SYN_REPORT, 0),
        (EV_ABS, ABS_Y, 600),
        (EV_SYN, SYN_REPORT, 0),
    ];
    for (idx, exp) in expected.iter().enumerate() {
        let off = idx * INPUT_EVENT_SIZE;
        let ev = InputEvent::from_le_bytes(buf[off..off + INPUT_EVENT_SIZE].try_into().unwrap());
        assert_eq!((ev.type_, ev.code, ev.value), *exp);
    }

    disconnect_mouse_slot_irq(2);
    reset_mouse_state();
}

#[test]
fn disconnect_after_ungrab_preserves_pending_grabbed_button_release_owner() {
    let _lock = tests::EVDEV_TEST_LOCK.lock();
    let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    reset_mouse_state();

    for contended_disconnect in [false, true] {
        let owner = EvdevEndpoint::open_new_mouse().unwrap();
        let peer = EvdevEndpoint::open_new_mouse().unwrap();
        let mut buf = [0u8; INPUT_EVENT_SIZE * 4];

        // USB mouse (slot 1, source 0x103) holds BTN_LEFT.
        push_mouse_packet_for_source_irq(0x103, 1, 0, 0, 0);
        assert_eq!(owner.read(&mut buf, true), Ok(INPUT_EVENT_SIZE * 2));
        assert_eq!(peer.read(&mut buf, true), Ok(INPUT_EVENT_SIZE * 2));

        assert_eq!(
            handle_evdev_ioctl(owner.client_id(), TEST_EVIOCGRAB, 1),
            Ok(0)
        );
        {
            let _guard = MOUSE_EVDEV_LOCK.lock();
            // Release BTN_LEFT during grab while contended.
            push_mouse_packet_for_source_irq(0x103, 0, 0, 0, 0);
            // Ungrab before disconnect.
            assert_eq!(
                handle_evdev_ioctl(owner.client_id(), TEST_EVIOCGRAB, 0),
                Ok(0)
            );
            if contended_disconnect {
                disconnect_mouse_slot_irq(1);
            }
        }
        if !contended_disconnect {
            disconnect_mouse_slot_irq(1);
        }
        drain_pending_mouse_disconnects();

        // Peer must NOT see the release that occurred while owner held the grab.
        assert!(!poll_evdev_client(peer.client_id()).readable);
        assert_eq!(peer.read(&mut buf, true), Err(SyscallError::EAGAIN));

        // Owner receives its private BTN_LEFT release.
        let owner_n = owner
            .read(&mut buf, true)
            .expect("owner observes private release");
        assert_eq!(owner_n, INPUT_EVENT_SIZE * 2);
        let key = InputEvent::from_le_bytes(buf[..INPUT_EVENT_SIZE].try_into().unwrap());
        assert_eq!((key.type_, key.code, key.value), (EV_KEY, BTN_LEFT, 0));

        reset_mouse_state();
    }
}

#[test]
fn batched_multi_pointer_press_retains_earliest_grabbed_owner() {
    let _lock = tests::EVDEV_TEST_LOCK.lock();
    let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    reset_mouse_state();

    let owner = EvdevEndpoint::open_new_mouse().unwrap();
    let peer = EvdevEndpoint::open_new_mouse().unwrap();
    let mut buf = [0u8; INPUT_EVENT_SIZE * 4];

    assert_eq!(
        handle_evdev_ioctl(owner.client_id(), TEST_EVIOCGRAB, 1),
        Ok(0)
    );
    {
        let _guard = MOUSE_EVDEV_LOCK.lock();
        // Pointer A presses BTN_LEFT under grab, then owner ungrabs and
        // pointer B also presses BTN_LEFT before draining.
        push_mouse_packet_for_source_irq(0, 1, 0, 0, 0);
        assert_eq!(
            handle_evdev_ioctl(owner.client_id(), TEST_EVIOCGRAB, 0),
            Ok(0)
        );
        push_mouse_packet_for_source_irq(0x103, 1, 0, 0, 0);
    }

    drain_pending_mouse_disconnects();

    // The 0->1 aggregate transition occurred during owner's grab; peer must not see it.
    assert!(!poll_evdev_client(peer.client_id()).readable);
    assert_eq!(peer.read(&mut buf, true), Err(SyscallError::EAGAIN));

    let owner_n = owner
        .read(&mut buf, true)
        .expect("owner observes grabbed press");
    assert_eq!(owner_n, INPUT_EVENT_SIZE * 2);
    let key = InputEvent::from_le_bytes(buf[..INPUT_EVENT_SIZE].try_into().unwrap());
    assert_eq!((key.type_, key.code, key.value), (EV_KEY, BTN_LEFT, 1));

    disconnect_mouse_slot_irq(1);
    reset_mouse_state();
}

#[test]
fn successive_grab_owners_preserve_distinct_tablet_wheel_deltas() {
    let _lock = tests::EVDEV_TEST_LOCK.lock();
    let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    reset_mouse_state();
    set_abs_tablet_attached(true);

    let owner_a = EvdevEndpoint::open_new_mouse().unwrap();
    let owner_b = EvdevEndpoint::open_new_mouse().unwrap();
    let peer = EvdevEndpoint::open_new_mouse().unwrap();
    let mut buf = [0u8; INPUT_EVENT_SIZE * 8];
    let cur_x = MOUSE_LAST_ABS_X.load(Ordering::Acquire) as u16;
    let cur_y = MOUSE_LAST_ABS_Y.load(Ordering::Acquire) as u16;

    {
        let _guard = MOUSE_EVDEV_LOCK.lock();
        assert_eq!(
            handle_evdev_ioctl(owner_a.client_id(), TEST_EVIOCGRAB, 1),
            Ok(0)
        );
        push_tablet_packet_for_source_irq(0x201, 0, cur_x, cur_y, 3);
        assert_eq!(
            handle_evdev_ioctl(owner_a.client_id(), TEST_EVIOCGRAB, 0),
            Ok(0)
        );
        assert_eq!(
            handle_evdev_ioctl(owner_b.client_id(), TEST_EVIOCGRAB, 1),
            Ok(0)
        );
        push_tablet_packet_for_source_irq(0x201, 0, cur_x, cur_y, -2);
        assert_eq!(
            handle_evdev_ioctl(owner_b.client_id(), TEST_EVIOCGRAB, 0),
            Ok(0)
        );
    }

    drain_pending_mouse_disconnects();

    // Peer must see neither grabbed scroll delta.
    assert!(!poll_evdev_client(peer.client_id()).readable);
    assert_eq!(peer.read(&mut buf, true), Err(SyscallError::EAGAIN));

    // Owner A receives its +3 wheel delta; Owner B receives its -2 wheel delta.
    let na = owner_a.read(&mut buf, true).expect("owner A wheel");
    assert_eq!(na, INPUT_EVENT_SIZE * 2);
    let eva = InputEvent::from_le_bytes(buf[..INPUT_EVENT_SIZE].try_into().unwrap());
    assert_eq!((eva.type_, eva.code, eva.value), (EV_REL, REL_WHEEL, 3));

    let nb = owner_b.read(&mut buf, true).expect("owner B wheel");
    assert_eq!(nb, INPUT_EVENT_SIZE * 2);
    let evb = InputEvent::from_le_bytes(buf[..INPUT_EVENT_SIZE].try_into().unwrap());
    assert_eq!((evb.type_, evb.code, evb.value), (EV_REL, REL_WHEEL, -2));

    disconnect_mouse_slot_irq(2);
    reset_mouse_state();
}

#[test]
fn grabbed_press_then_public_press_and_first_release_keeps_press_private() {
    let _lock = tests::EVDEV_TEST_LOCK.lock();
    let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    reset_mouse_state();

    let owner = EvdevEndpoint::open_new_mouse().unwrap();
    let peer = EvdevEndpoint::open_new_mouse().unwrap();
    let mut buf = [0u8; INPUT_EVENT_SIZE * 4];

    assert_eq!(
        handle_evdev_ioctl(owner.client_id(), TEST_EVIOCGRAB, 1),
        Ok(0)
    );
    {
        let _guard = MOUSE_EVDEV_LOCK.lock();
        // A presses under grab, owner ungrabs, B presses publicly, then A releases.
        push_mouse_packet_for_source_irq(0, 1, 0, 0, 0);
        assert_eq!(
            handle_evdev_ioctl(owner.client_id(), TEST_EVIOCGRAB, 0),
            Ok(0)
        );
        push_mouse_packet_for_source_irq(0x103, 1, 0, 0, 0);
        push_mouse_packet_for_source_irq(0, 0, 0, 0, 0);
    }

    drain_pending_mouse_disconnects();

    // The 0->1 transition happened under owner's grab and remained pressed
    // through A's release; peer must not observe the grabbed press.
    assert!(!poll_evdev_client(peer.client_id()).readable);
    assert_eq!(peer.read(&mut buf, true), Err(SyscallError::EAGAIN));

    let owner_n = owner.read(&mut buf, true).expect("owner observes press");
    assert_eq!(owner_n, INPUT_EVENT_SIZE * 2);
    let key = InputEvent::from_le_bytes(buf[..INPUT_EVENT_SIZE].try_into().unwrap());
    assert_eq!((key.type_, key.code, key.value), (EV_KEY, BTN_LEFT, 1));

    disconnect_mouse_slot_irq(1);
    reset_mouse_state();
}

#[test]
fn relative_mode_tablet_motion_does_not_leak_grabbed_displacement() {
    let _lock = tests::EVDEV_TEST_LOCK.lock();
    let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    reset_mouse_state();
    // Open clients BEFORE attaching tablet so `/dev/input/event1` latches relative mode.
    let owner = EvdevEndpoint::open_new_mouse().unwrap();
    let peer = EvdevEndpoint::open_new_mouse().unwrap();
    let mut buf = [0u8; INPUT_EVENT_SIZE * 8];

    push_tablet_packet_for_source_irq(0x201, 0, 100, 200, 0);
    let _ = owner.read(&mut buf, true);
    let _ = peer.read(&mut buf, true);

    assert_eq!(
        handle_evdev_ioctl(owner.client_id(), TEST_EVIOCGRAB, 1),
        Ok(0)
    );
    {
        let _guard = MOUSE_EVDEV_LOCK.lock();
        // Move X 100 -> 420 (+320 => REL_X=10) under grab, then ungrab and
        // move X 420 -> 452 (+32 => REL_X=1) publicly.
        push_tablet_packet_for_source_irq(0x201, 0, 420, 200, 0);
        assert_eq!(
            handle_evdev_ioctl(owner.client_id(), TEST_EVIOCGRAB, 0),
            Ok(0)
        );
        push_tablet_packet_for_source_irq(0x201, 0, 452, 200, 0);
    }

    drain_pending_mouse_disconnects();

    // Peer must see ONLY the public REL_X=1 displacement, not REL_X=11.
    let peer_n = peer.read(&mut buf, true).expect("peer reads public REL_X");
    assert_eq!(peer_n, INPUT_EVENT_SIZE * 2);
    let rel = InputEvent::from_le_bytes(buf[..INPUT_EVENT_SIZE].try_into().unwrap());
    assert_eq!((rel.type_, rel.code, rel.value), (EV_REL, REL_X, 1));

    // Owner sees both REL_X=10 and REL_X=1 frames.
    let owner_n = owner.read(&mut buf, true).expect("owner reads both frames");
    assert_eq!(owner_n, INPUT_EVENT_SIZE * 4);
    let rel1 = InputEvent::from_le_bytes(buf[..INPUT_EVENT_SIZE].try_into().unwrap());
    let rel2 = InputEvent::from_le_bytes(
        buf[INPUT_EVENT_SIZE * 2..INPUT_EVENT_SIZE * 3]
            .try_into()
            .unwrap(),
    );
    assert_eq!((rel1.type_, rel1.code, rel1.value), (EV_REL, REL_X, 10));
    assert_eq!((rel2.type_, rel2.code, rel2.value), (EV_REL, REL_X, 1));

    disconnect_mouse_slot_irq(2);
    reset_mouse_state();
}

#[test]
fn transient_pointer_disconnect_under_grab_keeps_final_release_private() {
    let _lock = tests::EVDEV_TEST_LOCK.lock();
    let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    reset_mouse_state();

    let owner = EvdevEndpoint::open_new_mouse().unwrap();
    let peer = EvdevEndpoint::open_new_mouse().unwrap();
    let mut buf = [0u8; INPUT_EVENT_SIZE * 4];

    // Pointer A holds BTN_LEFT; USB pointer B (slot 1, 0x103) is previously untracked.
    push_mouse_packet_for_source_irq(0, 1, 0, 0, 0);
    assert_eq!(owner.read(&mut buf, true), Ok(INPUT_EVENT_SIZE * 2));
    assert_eq!(peer.read(&mut buf, true), Ok(INPUT_EVENT_SIZE * 2));

    {
        let _guard = MOUSE_EVDEV_LOCK.lock();
        // B presses publicly, A releases publicly, then owner grabs and B disconnects.
        push_mouse_packet_for_source_irq(0x103, 1, 0, 0, 0);
        push_mouse_packet_for_source_irq(0, 0, 0, 0, 0);
        assert_eq!(
            handle_evdev_ioctl(owner.client_id(), TEST_EVIOCGRAB, 1),
            Ok(0)
        );
        disconnect_mouse_slot_irq(1);
        assert_eq!(
            handle_evdev_ioctl(owner.client_id(), TEST_EVIOCGRAB, 0),
            Ok(0)
        );
    }

    drain_pending_mouse_disconnects();

    // Final release happened when B disconnected under owner's grab; peer sees nothing.
    assert!(!poll_evdev_client(peer.client_id()).readable);
    assert_eq!(peer.read(&mut buf, true), Err(SyscallError::EAGAIN));

    let owner_n = owner.read(&mut buf, true).expect("owner observes release");
    assert_eq!(owner_n, INPUT_EVENT_SIZE * 2);
    let key = InputEvent::from_le_bytes(buf[..INPUT_EVENT_SIZE].try_into().unwrap());
    assert_eq!((key.type_, key.code, key.value), (EV_KEY, BTN_LEFT, 0));

    reset_mouse_state();
}

#[test]
fn ten_successive_grab_owners_and_public_scroll_all_preserve_tablet_wheel() {
    let _lock = tests::EVDEV_TEST_LOCK.lock();
    let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    reset_mouse_state();
    set_abs_tablet_attached(true);

    let peer = EvdevEndpoint::open_new_mouse().unwrap();
    let cur_x = MOUSE_LAST_ABS_X.load(Ordering::Acquire) as u16;
    let cur_y = MOUSE_LAST_ABS_Y.load(Ordering::Acquire) as u16;
    let mut owners = alloc::vec::Vec::new();
    for _ in 0..10 {
        owners.push(EvdevEndpoint::open_new_mouse().unwrap());
    }

    {
        let _guard = MOUSE_EVDEV_LOCK.lock();
        for (i, o) in owners.iter().enumerate() {
            assert_eq!(handle_evdev_ioctl(o.client_id(), TEST_EVIOCGRAB, 1), Ok(0));
            push_tablet_packet_for_source_irq(0x201, 0, cur_x, cur_y, (i as i8) + 1);
            assert_eq!(handle_evdev_ioctl(o.client_id(), TEST_EVIOCGRAB, 0), Ok(0));
        }
        // Followed by a public scroll after 10 distinct grab owners.
        push_tablet_packet_for_source_irq(0x201, 0, cur_x, cur_y, -5);
    }

    drain_pending_mouse_disconnects();

    let mut buf = [0u8; INPUT_EVENT_SIZE * 4];
    // Peer receives ONLY the public -5 wheel event.
    let pn = peer.read(&mut buf, true).expect("peer reads public wheel");
    assert_eq!(pn, INPUT_EVENT_SIZE * 2);
    let pev = InputEvent::from_le_bytes(buf[..INPUT_EVENT_SIZE].try_into().unwrap());
    assert_eq!((pev.type_, pev.code, pev.value), (EV_REL, REL_WHEEL, -5));

    // Each of the 10 grab owners receives its own wheel delta plus the public -5.
    for (i, o) in owners.iter().enumerate() {
        let n = o
            .read(&mut buf, true)
            .expect("owner reads own + public wheel");
        assert_eq!(n, INPUT_EVENT_SIZE * 4);
        let own = InputEvent::from_le_bytes(buf[..INPUT_EVENT_SIZE].try_into().unwrap());
        let pub_ev = InputEvent::from_le_bytes(
            buf[INPUT_EVENT_SIZE * 2..INPUT_EVENT_SIZE * 3]
                .try_into()
                .unwrap(),
        );
        assert_eq!(
            (own.type_, own.code, own.value),
            (EV_REL, REL_WHEEL, (i as i32) + 1)
        );
        assert_eq!(
            (pub_ev.type_, pub_ev.code, pub_ev.value),
            (EV_REL, REL_WHEEL, -5)
        );
    }

    disconnect_mouse_slot_irq(2);
    reset_mouse_state();
}

#[test]
fn fifo_overflow_prevents_stuck_buttons_and_grab_leaks() {
    let _lock = tests::EVDEV_TEST_LOCK.lock();
    let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    reset_mouse_state();

    // Open clients before attaching tablet so relative mode is latched.
    let owner = EvdevEndpoint::open_new_mouse().unwrap();
    let peer = EvdevEndpoint::open_new_mouse().unwrap();
    let mut buf = [0u8; INPUT_EVENT_SIZE * 8];

    push_tablet_packet_for_source_irq(0x201, 0, 100, 200, 0);
    let _ = owner.read(&mut buf, true);
    let _ = peer.read(&mut buf, true);

    {
        let _guard = MOUSE_EVDEV_LOCK.lock();
        // Fill all 128 FIFO slots with alternating sources ending on a public
        // source-0 button-up op at the tail.
        for i in 0..PENDING_POINTER_QUEUE_CAP {
            let src = if i % 2 == 0 { 0x103 } else { 0 };
            push_mouse_packet_for_source_irq(src, 0, 0, 0, 0);
        }
        // Now overflow: grab -> source 0 presses + tablet moves 100 -> 420 ->
        // ungrab -> source 0 releases. Must NOT coalesce into the older FIFO
        // tail or leave source 0 stuck pressed.
        assert_eq!(
            handle_evdev_ioctl(owner.client_id(), TEST_EVIOCGRAB, 1),
            Ok(0)
        );
        push_mouse_packet_for_source_irq(0, 1, 0, 0, 0);
        push_tablet_packet_for_source_irq(0x201, 0, 420, 200, 0);
        assert_eq!(
            handle_evdev_ioctl(owner.client_id(), TEST_EVIOCGRAB, 0),
            Ok(0)
        );
        push_mouse_packet_for_source_irq(0, 0, 0, 0, 0);
    }

    drain_pending_mouse_disconnects();

    // Source 0 must not be stuck pressed, and peer must not see grabbed events.
    assert_eq!(MOUSE_PREV_BUTTONS.load(Ordering::Acquire), 0);
    assert!(!poll_evdev_client(peer.client_id()).readable);
    assert_eq!(peer.read(&mut buf, true), Err(SyscallError::EAGAIN));

    // A subsequent public tablet move 420 -> 452 must emit ONLY REL_X=1
    // (never REL_X=11 from the grabbed overflow move 100 -> 420).
    push_tablet_packet_for_source_irq(0x201, 0, 452, 200, 0);
    let pn = peer
        .read(&mut buf, true)
        .expect("peer reads public REL_X=1");
    assert_eq!(pn, INPUT_EVENT_SIZE * 2);
    let rel = InputEvent::from_le_bytes(buf[..INPUT_EVENT_SIZE].try_into().unwrap());
    assert_eq!((rel.type_, rel.code, rel.value), (EV_REL, REL_X, 1));

    disconnect_mouse_slot_irq(1);
    disconnect_mouse_slot_irq(2);
    reset_mouse_state();
}

#[test]
fn fifo_overflow_delivers_grabbed_button_release_to_owner_without_leaking_to_peer() {
    let _lock = tests::EVDEV_TEST_LOCK.lock();
    let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    reset_mouse_state();

    let owner = EvdevEndpoint::open_new_mouse().unwrap();
    let peer = EvdevEndpoint::open_new_mouse().unwrap();
    let mut buf = [0u8; INPUT_EVENT_SIZE * 4];

    assert_eq!(
        handle_evdev_ioctl(owner.client_id(), TEST_EVIOCGRAB, 1),
        Ok(0)
    );
    // Owner observes BTN_LEFT press under grab.
    push_mouse_packet_for_source_irq(0, 1, 0, 0, 0);
    let press_n = owner.read(&mut buf, true).expect("owner reads press");
    assert_eq!(press_n, INPUT_EVENT_SIZE * 2);

    {
        let _guard = MOUSE_EVDEV_LOCK.lock();
        // Fill the 128-entry FIFO while BTN_LEFT remains held on source 0.
        for i in 0..PENDING_POINTER_QUEUE_CAP {
            let src = if i % 2 == 0 { 0x103 } else { 0x104 };
            push_mouse_packet_for_source_irq(src, 0, 0, 0, 0);
        }
        // Release BTN_LEFT on source 0 into overflow under the same grab.
        push_mouse_packet_for_source_irq(0, 0, 0, 0, 0);
    }

    drain_pending_mouse_disconnects();

    // Owner must receive its reconciled BTN_LEFT release; peer stays isolated.
    let rel_n = owner
        .read(&mut buf, true)
        .expect("owner receives overflow release");
    assert_eq!(rel_n, INPUT_EVENT_SIZE * 2);
    let rel = InputEvent::from_le_bytes(buf[..INPUT_EVENT_SIZE].try_into().unwrap());
    assert_eq!((rel.type_, rel.code, rel.value), (EV_KEY, BTN_LEFT, 0));

    assert_eq!(
        handle_evdev_ioctl(owner.client_id(), TEST_EVIOCGRAB, 0),
        Ok(0)
    );
    assert!(!poll_evdev_client(peer.client_id()).readable);
    assert_eq!(peer.read(&mut buf, true), Err(SyscallError::EAGAIN));

    disconnect_mouse_slot_irq(1);
    reset_mouse_state();
}

#[test]
fn fifo_overflow_preserves_distinct_grab_owners_and_public_updates() {
    let _lock = tests::EVDEV_TEST_LOCK.lock();
    let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    reset_mouse_state();

    let owner_a = EvdevEndpoint::open_new_mouse().unwrap();
    let owner_b = EvdevEndpoint::open_new_mouse().unwrap();
    let peer = EvdevEndpoint::open_new_mouse().unwrap();
    let mut buf = [0u8; INPUT_EVENT_SIZE * 8];

    assert_eq!(
        handle_evdev_ioctl(owner_a.client_id(), TEST_EVIOCGRAB, 1),
        Ok(0)
    );
    push_mouse_packet_for_source_irq(0, 1, 0, 0, 0);
    assert_eq!(owner_a.read(&mut buf, true), Ok(INPUT_EVENT_SIZE * 2));

    {
        let _guard = MOUSE_EVDEV_LOCK.lock();
        for i in 0..PENDING_POINTER_QUEUE_CAP {
            let src = if i % 2 == 0 { 0x103 } else { 0x104 };
            push_mouse_packet_for_source_irq(src, 0, 0, 0, 0);
        }
        // Owner A releases BTN_LEFT in overflow.
        push_mouse_packet_for_source_irq(0, 0, 0, 0, 0);
        assert_eq!(
            handle_evdev_ioctl(owner_a.client_id(), TEST_EVIOCGRAB, 0),
            Ok(0)
        );
        // Owner B grabs and sends an unrelated overflow update.
        assert_eq!(
            handle_evdev_ioctl(owner_b.client_id(), TEST_EVIOCGRAB, 1),
            Ok(0)
        );
        push_tablet_packet_for_source_irq(0x201, 0, 500, 600, 0);
        assert_eq!(
            handle_evdev_ioctl(owner_b.client_id(), TEST_EVIOCGRAB, 0),
            Ok(0)
        );
        // Public BTN_RIGHT press enters overflow after ungrab.
        push_mouse_packet_for_source_irq(0x301, 0x02, 0, 0, 0);
    }

    drain_pending_mouse_disconnects();

    // Peer sees ONLY the public BTN_RIGHT press (never owner A's private BTN_LEFT release).
    let peer_n = peer
        .read(&mut buf, true)
        .expect("peer sees public BTN_RIGHT");
    assert_eq!(peer_n, INPUT_EVENT_SIZE * 2);
    let pk = InputEvent::from_le_bytes(buf[..INPUT_EVENT_SIZE].try_into().unwrap());
    assert_eq!((pk.type_, pk.code, pk.value), (EV_KEY, BTN_RIGHT, 1));

    // Owner B must NOT steal owner A's BTN_LEFT release; it sees only public BTN_RIGHT.
    let b_n = owner_b
        .read(&mut buf, true)
        .expect("owner B sees only public BTN_RIGHT");
    assert_eq!(b_n, INPUT_EVENT_SIZE * 2);
    let bk = InputEvent::from_le_bytes(buf[..INPUT_EVENT_SIZE].try_into().unwrap());
    assert_eq!((bk.type_, bk.code, bk.value), (EV_KEY, BTN_RIGHT, 1));

    // Owner A receives BOTH its private BTN_LEFT release and the public BTN_RIGHT press.
    let a_n = owner_a
        .read(&mut buf, true)
        .expect("owner A sees BTN_LEFT=0 and BTN_RIGHT=1");
    assert_eq!(a_n, INPUT_EVENT_SIZE * 4);
    let mut saw_left_release = false;
    let mut saw_right_press = false;
    for i in 0..4 {
        let ev = InputEvent::from_le_bytes(
            buf[i * INPUT_EVENT_SIZE..(i + 1) * INPUT_EVENT_SIZE]
                .try_into()
                .unwrap(),
        );
        if (ev.type_, ev.code, ev.value) == (EV_KEY, BTN_LEFT, 0) {
            saw_left_release = true;
        }
        if (ev.type_, ev.code, ev.value) == (EV_KEY, BTN_RIGHT, 1) {
            saw_right_press = true;
        }
    }
    assert!(saw_left_release && saw_right_press);

    disconnect_mouse_slot_irq(1);
    disconnect_mouse_slot_irq(2);
    disconnect_mouse_slot_irq(3);
    reset_mouse_state();
}

#[test]
fn ps2_release_survives_32_usb_sources_in_overflow() {
    let _lock = tests::EVDEV_TEST_LOCK.lock();
    let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    reset_mouse_state();

    let mouse = EvdevEndpoint::open_new_mouse().unwrap();
    let mut buf = [0u8; INPUT_EVENT_SIZE * 4];

    // PS/2 holds BTN_LEFT.
    push_mouse_packet_for_source_irq(0, 1, 0, 0, 0);
    assert_eq!(mouse.read(&mut buf, true), Ok(INPUT_EVENT_SIZE * 2));

    {
        let _guard = MOUSE_EVDEV_LOCK.lock();
        // Fill FIFO first.
        for i in 0..PENDING_POINTER_QUEUE_CAP {
            let src = ((1 + (i % 2)) as u16) << 8 | 1;
            push_mouse_packet_for_source_irq(src, 0, 0, 0, 0);
        }
        // Push 32 distinct USB sources with zero buttons into overflow.
        for slot in 1u16..=32u16 {
            push_mouse_packet_for_source_irq((slot << 8) | 1, 0, 0, 0, 0);
        }
        // PS/2 release arrives after all 32 USB sources and must still fit in slot 0.
        push_mouse_packet_for_source_irq(0, 0, 0, 0, 0);
    }

    drain_pending_mouse_disconnects();

    assert_eq!(MOUSE_PREV_BUTTONS.load(Ordering::Acquire), 0);
    let n = mouse.read(&mut buf, true).expect("PS/2 release delivered");
    assert_eq!(n, INPUT_EVENT_SIZE * 2);
    let rel = InputEvent::from_le_bytes(buf[..INPUT_EVENT_SIZE].try_into().unwrap());
    assert_eq!((rel.type_, rel.code, rel.value), (EV_KEY, BTN_LEFT, 0));

    reset_mouse_state();
}

#[test]
fn grabbed_pointer_input_is_suppressed_from_legacy_mice() {
    let _lock = tests::EVDEV_TEST_LOCK.lock();
    let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    reset_mouse_state();

    let owner = EvdevEndpoint::open_new_mouse().unwrap();
    let mut buf = [0u8; INPUT_EVENT_SIZE * 8];

    assert_eq!(
        handle_evdev_ioctl(owner.client_id(), TEST_EVIOCGRAB, 1),
        Ok(0)
    );
    let _ = drain_legacy_mice();

    // Direct mouse press/move, tablet press, and contended release while grabbed
    // must NOT leak to legacy `/dev/input/mice`.
    push_mouse_packet_for_source_irq(0, 1, 5, -3, 1);
    push_tablet_packet_for_source_irq(0x201, 2, 1000, 2000, 1);
    {
        let _guard = MOUSE_EVDEV_LOCK.lock();
        push_mouse_packet_for_source_irq(0, 0, 0, 0, 0);
        push_tablet_packet_for_source_irq(0x201, 0, 1000, 2000, 0);
    }
    drain_pending_mouse_disconnects();
    assert_eq!(drain_legacy_mice(), 0);
    assert!(owner.read(&mut buf, true).is_ok());

    // After ungrab, public pointer input resumes reaching `/dev/input/mice`.
    assert_eq!(
        handle_evdev_ioctl(owner.client_id(), TEST_EVIOCGRAB, 0),
        Ok(0)
    );
    push_mouse_packet_for_source_irq(0, 1, 2, 0, 0);
    assert!(drain_legacy_mice() > 0);
    push_mouse_packet_for_source_irq(0, 0, 0, 0, 0);
    let _ = drain_legacy_mice();

    disconnect_mouse_slot_irq(2);
    reset_mouse_state();
}

#[test]
fn concurrent_eviocrevoke_allows_only_one_success() {
    let _lock = tests::EVDEV_TEST_LOCK.lock();
    let client = EvdevEndpoint::open_new().unwrap();
    let id = client.client_id();
    let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
    let b2 = barrier.clone();
    let t = std::thread::spawn(move || {
        b2.wait();
        handle_evdev_ioctl(id, TEST_EVIOCREVOKE, 0)
    });
    barrier.wait();
    let r1 = handle_evdev_ioctl(id, TEST_EVIOCREVOKE, 0);
    let r2 = t.join().unwrap();
    let results = [r1, r2];
    assert_eq!(results.iter().filter(|r| **r == Ok(0)).count(), 1);
    assert_eq!(
        results
            .iter()
            .filter(|r| **r == Err(SyscallError::ENODEV))
            .count(),
        1
    );
}

#[test]
fn interrupted_wait_returns_eintr_preserves_cursor_and_releases_read_guard() {
    let _lock = tests::EVDEV_TEST_LOCK.lock();
    let client = EvdevEndpoint::open_new().unwrap();
    let mut buf = [0u8; INPUT_EVENT_SIZE * 2];
    let mut nop = |_: &[u8]| Ok(());

    // 1. Interruption on EVDEV_READERS (no data yet).
    assert_eq!(
        client.read_with_wait(&mut buf, false, &mut nop, |_, _| {
            net::WaitOutcome::Interrupted
        }),
        Err(SyscallError::EINTR)
    );
    assert_eq!(
        client.inner.read_state.load(Ordering::Acquire),
        READ_STATE_IDLE
    );

    // 2. Interruption on read_waiters (another reader holds read_state).
    client
        .inner
        .read_state
        .store(READ_STATE_HELD, Ordering::Release);
    assert_eq!(
        client.read_with_wait(&mut buf, false, &mut nop, |_, _| {
            net::WaitOutcome::Interrupted
        }),
        Err(SyscallError::EINTR)
    );
    client
        .inner
        .read_state
        .store(READ_STATE_IDLE, Ordering::Release);

    // 3. Subsequent event is still delivered intact.
    let ev = InputEvent {
        tv_sec: 1,
        tv_usec: 2,
        type_: EV_KEY,
        code: 30,
        value: 1,
    };
    client.write(&ev.to_le_bytes()).unwrap();
    assert_eq!(client.read(&mut buf, true), Ok(INPUT_EVENT_SIZE));
    let got = InputEvent::from_le_bytes(buf[..INPUT_EVENT_SIZE].try_into().unwrap());
    assert_eq!((got.type_, got.code, got.value), (EV_KEY, 30, 1));
}

#[test]
fn shared_fd_contention_notifies_poll_waiters_when_unread_events_remain() {
    let _lock = tests::EVDEV_TEST_LOCK.lock();
    let first = EvdevEndpoint::open_new().unwrap();
    let second = first.clone();
    let ev1 = InputEvent {
        tv_sec: 10,
        tv_usec: 1,
        type_: EV_KEY,
        code: 30,
        value: 1,
    };
    let ev2 = InputEvent {
        tv_sec: 10,
        tv_usec: 2,
        type_: EV_KEY,
        code: 30,
        value: 0,
    };
    first.write(&ev1.to_le_bytes()).unwrap();
    first.write(&ev2.to_le_bytes()).unwrap();

    let mut one_event_buf = [0u8; INPUT_EVENT_SIZE];
    let epoch_before = wait_key::current_epoch(WaitKey::Evdev(0));
    let second_clone = second.clone();
    let res = first.read_with_commit(&mut one_event_buf, false, &mut |_| {
        // Non-blocking peer contends on read_in_flight and receives EAGAIN.
        let mut peer_buf = [0u8; INPUT_EVENT_SIZE];
        assert_eq!(
            second_clone.read(&mut peer_buf, true),
            Err(SyscallError::EAGAIN)
        );
        Ok(())
    });
    assert_eq!(res, Ok(INPUT_EVENT_SIZE));
    // Releasing read_in_flight with ev2 still unread must advance the evdev wait epoch.
    assert_ne!(wait_key::current_epoch(WaitKey::Evdev(0)), epoch_before);
    assert_eq!(second.read(&mut one_event_buf, true), Ok(INPUT_EVENT_SIZE));
}

#[test]
fn coalesced_tablet_wheel_preserves_deltas_beyond_i8_range() {
    let _lock = tests::EVDEV_TEST_LOCK.lock();
    let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    reset_mouse_state();
    set_abs_tablet_attached(true);

    let mouse = EvdevEndpoint::open_new_mouse().unwrap();
    let mut buf = [0u8; INPUT_EVENT_SIZE * 8];

    // Establish baseline coordinates so only wheel events are emitted.
    push_tablet_packet_for_source_irq(0x201, 0, 1000, 1000, 0);
    let _ = mouse.read(&mut buf, true);

    {
        let _guard = MOUSE_EVDEV_LOCK.lock();
        push_tablet_packet_for_source_irq(0x201, 0, 1000, 1000, 100);
        push_tablet_packet_for_source_irq(0x201, 0, 1000, 1000, 100);
    }
    drain_pending_mouse_disconnects();

    let n = mouse.read(&mut buf, true).expect("coalesced wheel read");
    assert_eq!(n, INPUT_EVENT_SIZE * 2);
    let wheel = InputEvent::from_le_bytes(buf[..INPUT_EVENT_SIZE].try_into().unwrap());
    let syn = InputEvent::from_le_bytes(
        buf[INPUT_EVENT_SIZE..INPUT_EVENT_SIZE * 2]
            .try_into()
            .unwrap(),
    );
    assert_eq!(
        (wheel.type_, wheel.code, wheel.value),
        (EV_REL, REL_WHEEL, 200)
    );
    assert_eq!((syn.type_, syn.code, syn.value), (EV_SYN, SYN_REPORT, 0));

    disconnect_mouse_slot_irq(2);
    reset_mouse_state();
}

#[test]
fn overflow_disconnect_preserves_earlier_grabbed_release_owner() {
    let _lock = tests::EVDEV_TEST_LOCK.lock();
    let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    reset_mouse_state();

    let owner = EvdevEndpoint::open_new_mouse().unwrap();
    let peer = EvdevEndpoint::open_new_mouse().unwrap();
    let mut buf = [0u8; INPUT_EVENT_SIZE * 4];

    // USB slot 1 holds BTN_LEFT before overflow.
    push_mouse_packet_for_source_irq(0x103, 1, 0, 0, 0);
    assert_eq!(owner.read(&mut buf, true), Ok(INPUT_EVENT_SIZE * 2));
    assert_eq!(peer.read(&mut buf, true), Ok(INPUT_EVENT_SIZE * 2));

    assert_eq!(
        handle_evdev_ioctl(owner.client_id(), TEST_EVIOCGRAB, 1),
        Ok(0)
    );
    {
        let _guard = MOUSE_EVDEV_LOCK.lock();
        for i in 0..PENDING_POINTER_QUEUE_CAP {
            let src = if i % 2 == 0 { 0x201 } else { 0x202 };
            push_mouse_packet_for_source_irq(src, 0, 0, 0, 0);
        }
        // Release BTN_LEFT under grab in overflow, then ungrab and disconnect slot 1.
        push_mouse_packet_for_source_irq(0x103, 0, 0, 0, 0);
        assert_eq!(
            handle_evdev_ioctl(owner.client_id(), TEST_EVIOCGRAB, 0),
            Ok(0)
        );
        disconnect_mouse_slot_irq(1);
    }

    drain_pending_mouse_disconnects();

    // Peer must NOT receive the grabbed release; owner receives it.
    assert!(!poll_evdev_client(peer.client_id()).readable);
    assert_eq!(peer.read(&mut buf, true), Err(SyscallError::EAGAIN));
    let n = owner
        .read(&mut buf, true)
        .expect("owner receives private release despite later public disconnect");
    assert_eq!(n, INPUT_EVENT_SIZE * 2);
    let ev = InputEvent::from_le_bytes(buf[..INPUT_EVENT_SIZE].try_into().unwrap());
    assert_eq!((ev.type_, ev.code, ev.value), (EV_KEY, BTN_LEFT, 0));

    reset_mouse_state();
}

#[test]
fn overflow_chronological_order_keeps_earlier_usb_grabbed_press_private_over_ps2() {
    let _lock = tests::EVDEV_TEST_LOCK.lock();
    let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    reset_mouse_state();

    let owner = EvdevEndpoint::open_new_mouse().unwrap();
    let peer = EvdevEndpoint::open_new_mouse().unwrap();
    let mut buf = [0u8; INPUT_EVENT_SIZE * 4];

    assert_eq!(
        handle_evdev_ioctl(owner.client_id(), TEST_EVIOCGRAB, 1),
        Ok(0)
    );
    {
        let _guard = MOUSE_EVDEV_LOCK.lock();
        for i in 0..PENDING_POINTER_QUEUE_CAP {
            let src = if i % 2 == 0 { 0x201 } else { 0x202 };
            push_mouse_packet_for_source_irq(src, 0, 0, 0, 0);
        }
        // USB presses BTN_LEFT first under grab, then ungrab, then PS/2 (slot 0) presses BTN_LEFT publicly.
        push_mouse_packet_for_source_irq(0x103, 1, 0, 0, 0);
        assert_eq!(
            handle_evdev_ioctl(owner.client_id(), TEST_EVIOCGRAB, 0),
            Ok(0)
        );
        push_mouse_packet_for_source_irq(0, 1, 0, 0, 0);
    }

    drain_pending_mouse_disconnects();

    // Earliest press was USB under grab -> must stay private to owner, not become public via PS/2 slot 0.
    assert!(!poll_evdev_client(peer.client_id()).readable);
    assert_eq!(peer.read(&mut buf, true), Err(SyscallError::EAGAIN));
    let n = owner
        .read(&mut buf, true)
        .expect("owner receives chronological first press");
    assert_eq!(n, INPUT_EVENT_SIZE * 2);
    let ev = InputEvent::from_le_bytes(buf[..INPUT_EVENT_SIZE].try_into().unwrap());
    assert_eq!((ev.type_, ev.code, ev.value), (EV_KEY, BTN_LEFT, 1));

    disconnect_mouse_slot_irq(1);
    reset_mouse_state();
}

#[test]
fn mixed_owner_overflow_and_deferred_legacy_sync_do_not_leak_grabbed_buttons() {
    let _lock = tests::EVDEV_TEST_LOCK.lock();
    let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    reset_mouse_state();

    let owner = EvdevEndpoint::open_new_mouse().unwrap();

    // 1. Mixed-owner overflow: grabbed BTN_LEFT + public BTN_RIGHT must only report BTN_RIGHT to /dev/input/mice.
    assert_eq!(
        handle_evdev_ioctl(owner.client_id(), TEST_EVIOCGRAB, 1),
        Ok(0)
    );
    let _ = drain_legacy_mice();
    {
        let _guard = MOUSE_EVDEV_LOCK.lock();
        for i in 0..PENDING_POINTER_QUEUE_CAP {
            let src = if i % 2 == 0 { 0x201 } else { 0x202 };
            push_mouse_packet_for_source_irq(src, 0, 0, 0, 0);
        }
        push_mouse_packet_for_source_irq(0x103, 0x01, 0, 0, 0); // grabbed BTN_LEFT
        assert_eq!(
            handle_evdev_ioctl(owner.client_id(), TEST_EVIOCGRAB, 0),
            Ok(0)
        );
        push_mouse_packet_for_source_irq(0x301, 0x02, 0, 0, 0); // public BTN_RIGHT
    }
    drain_pending_mouse_disconnects();

    let pkt = drivers::keyboard::pop_mouse_packet().expect("public BTN_RIGHT reaches legacy mice");
    assert_eq!(
        pkt.buttons, 0x02,
        "grabbed BTN_LEFT must not leak into /dev/input/mice"
    );
    assert_eq!(drain_legacy_mice(), 0);

    // 2. Deferred legacy sync preserves the exact public mask (0x02), not a later grabbed BTN_MIDDLE (0x04).
    PENDING_LEGACY_MICE_MASK.store(0x02, Ordering::Release);
    assert_eq!(
        handle_evdev_ioctl(owner.client_id(), TEST_EVIOCGRAB, 1),
        Ok(0)
    );
    push_mouse_packet_for_source_irq(0x401, 0x04, 0, 0, 0); // grabbed BTN_MIDDLE
    assert_eq!(
        handle_evdev_ioctl(owner.client_id(), TEST_EVIOCGRAB, 0),
        Ok(0)
    );
    drain_pending_mouse_disconnects();
    let retry_pkt = drivers::keyboard::pop_mouse_packet().expect("deferred legacy sync flushed");
    assert_eq!(
        retry_pkt.buttons, 0x02,
        "deferred legacy sync must not leak later grabbed BTN_MIDDLE"
    );

    disconnect_mouse_slot_irq(1);
    disconnect_mouse_slot_irq(3);
    disconnect_mouse_slot_irq(4);
    reset_mouse_state();
}

#[test]
fn overflow_handoff_preserves_transient_grabbed_rising_and_falling_edges() {
    let _lock = tests::EVDEV_TEST_LOCK.lock();
    let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    reset_mouse_state();

    // Case 1: Rising-edge handoff: USB presses under grab, PS/2 presses publicly,
    // USB releases -> aggregate rising edge stays private to owner.
    {
        let owner = EvdevEndpoint::open_new_mouse().unwrap();
        let peer = EvdevEndpoint::open_new_mouse().unwrap();
        let mut buf = [0u8; INPUT_EVENT_SIZE * 4];
        assert_eq!(
            handle_evdev_ioctl(owner.client_id(), TEST_EVIOCGRAB, 1),
            Ok(0)
        );
        {
            let _guard = MOUSE_EVDEV_LOCK.lock();
            for i in 0..PENDING_POINTER_QUEUE_CAP {
                let src = if i % 2 == 0 { 0x201 } else { 0x202 };
                push_mouse_packet_for_source_irq(src, 0, 0, 0, 0);
            }
            push_mouse_packet_for_source_irq(0x103, 1, 0, 0, 0); // grabbed press
            assert_eq!(
                handle_evdev_ioctl(owner.client_id(), TEST_EVIOCGRAB, 0),
                Ok(0)
            );
            push_mouse_packet_for_source_irq(0, 1, 0, 0, 0); // public handoff press
            push_mouse_packet_for_source_irq(0x103, 0, 0, 0, 0); // USB releases
        }
        drain_pending_mouse_disconnects();
        assert!(!poll_evdev_client(peer.client_id()).readable);
        assert_eq!(peer.read(&mut buf, true), Err(SyscallError::EAGAIN));
        let n = owner.read(&mut buf, true).expect("owner gets rising edge");
        assert_eq!(n, INPUT_EVENT_SIZE * 2);
        let ev = InputEvent::from_le_bytes(buf[..INPUT_EVENT_SIZE].try_into().unwrap());
        assert_eq!((ev.type_, ev.code, ev.value), (EV_KEY, BTN_LEFT, 1));
        reset_mouse_state();
    }

    // Case 2: Falling-edge handoff: PS/2 held before overflow, USB presses publicly,
    // PS/2 releases publicly, then USB disconnects under grab -> falling edge stays private.
    {
        let owner = EvdevEndpoint::open_new_mouse().unwrap();
        let peer = EvdevEndpoint::open_new_mouse().unwrap();
        let mut buf = [0u8; INPUT_EVENT_SIZE * 4];
        push_mouse_packet_for_source_irq(0, 1, 0, 0, 0);
        assert_eq!(owner.read(&mut buf, true), Ok(INPUT_EVENT_SIZE * 2));
        assert_eq!(peer.read(&mut buf, true), Ok(INPUT_EVENT_SIZE * 2));
        {
            let _guard = MOUSE_EVDEV_LOCK.lock();
            for i in 0..PENDING_POINTER_QUEUE_CAP {
                let src = if i % 2 == 0 { 0x201 } else { 0x202 };
                push_mouse_packet_for_source_irq(src, 0, 0, 0, 0);
            }
            push_mouse_packet_for_source_irq(0x103, 1, 0, 0, 0); // transient public holder
            push_mouse_packet_for_source_irq(0, 0, 0, 0, 0); // PS/2 releases publicly
            assert_eq!(
                handle_evdev_ioctl(owner.client_id(), TEST_EVIOCGRAB, 1),
                Ok(0)
            );
            disconnect_mouse_slot_irq(1); // transient USB disconnects under grab
            assert_eq!(
                handle_evdev_ioctl(owner.client_id(), TEST_EVIOCGRAB, 0),
                Ok(0)
            );
        }
        drain_pending_mouse_disconnects();
        assert!(!poll_evdev_client(peer.client_id()).readable);
        assert_eq!(peer.read(&mut buf, true), Err(SyscallError::EAGAIN));
        let n = owner.read(&mut buf, true).expect("owner gets falling edge");
        assert_eq!(n, INPUT_EVENT_SIZE * 2);
        let ev = InputEvent::from_le_bytes(buf[..INPUT_EVENT_SIZE].try_into().unwrap());
        assert_eq!((ev.type_, ev.code, ev.value), (EV_KEY, BTN_LEFT, 0));
        reset_mouse_state();
    }
}
