// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 Zero-kernel Contributors

//! Regression tests for POSIX message queue `RLIMIT_MSGQUEUE` real-UID
//! accounting when `ruid != euid` (PR #677 / #439).

use super::*;

#[test]
fn mq_rlimit_charges_real_uid_while_keeping_effective_uid_as_dac_owner() {
    mm::publish_heap_budgets();

    let ns = 0x439_7701u64;
    let ruid = 62_101u32;
    let euid = 62_202u32;
    let egid = 62_202u32;
    let attr = MqAttr {
        mq_flags: 0,
        mq_maxmsg: 4,
        mq_msgsize: 64,
        mq_curmsgs: 0,
        _pad: [0; 4],
    };
    let charge = mq_queue_charge_bytes(4, 64).expect("charge bytes");
    let min_expected = 4 * (64 + core::mem::size_of::<SmallIpcPayload>() as u64)
        + 4 * core::mem::size_of::<AdmittedDeque<SmallIpcPayload>>() as u64;
    assert_eq!(
        charge, min_expected,
        "RLIMIT_MSGQUEUE charge must include both per-message and per-priority bucket overhead"
    );

    let (id, mq) = mq_open_arc_with_limits(
        ns,
        "mq_ruid_vs_euid_1",
        O_CREAT_MQ | O_EXCL_MQ | O_RDWR_MQ,
        0o600,
        0,
        Some(attr),
        ruid,
        euid,
        egid,
        false,
        false,
        charge,
    )
    .expect("first queue within ruid RLIMIT_MSGQUEUE");

    // 1. Byte quota must be charged to real UID (`ruid`), NOT effective UID (`euid`).
    assert_eq!(MQ_USER_BYTES.lock().used_bytes(ruid), charge);
    assert_eq!(MQ_USER_BYTES.lock().used_bytes(euid), 0);

    // 2. DAC ownership of the created queue still belongs to effective UID/GID.
    {
        let inner = mq.inner.lock();
        assert_eq!(inner.uid, euid);
        assert_eq!(inner.gid, egid);
        assert_eq!(inner.charged_uid, ruid);
    }

    // 3. A second queue by the same real UID under a different effective UID
    //    must still fail with EMFILE against `ruid`'s limit.
    assert_eq!(
        mq_open_arc_with_limits(
            ns,
            "mq_ruid_vs_euid_2",
            O_CREAT_MQ | O_EXCL_MQ | O_RDWR_MQ,
            0o600,
            0,
            Some(attr),
            ruid,
            euid + 1,
            egid + 1,
            false,
            false,
            charge,
        )
        .err(),
        Some(SyscallError::EMFILE)
    );

    // 4. Unlink + final close must release `ruid`'s charge back to zero.
    mq_unlink(ns, "mq_ruid_vs_euid_1", euid, false).expect("unlink by euid");
    mq_release_handle_arc(id, Some(mq));
    assert_eq!(MQ_USER_BYTES.lock().used_bytes(ruid), 0);
    assert_eq!(MQ_USER_BYTES.lock().used_bytes(euid), 0);
    assert_eq!(MQ_NS_COUNTS.lock().count(ns), 0);
}
