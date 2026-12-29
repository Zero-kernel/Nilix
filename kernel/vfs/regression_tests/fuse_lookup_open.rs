//! Regression tests for FUSE `LOOKUP("..")` root lookup-reference balancing
//! and truncated `FUSE_OPEN` reply rejection with compensating `FUSE_RELEASE`.

use super::*;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use kernel_core::fuse_channel::{
    FuseDevEndpoint, FUSE_FORGET, FUSE_INIT, FUSE_LOOKUP, FUSE_OPEN, FUSE_RELEASE, FUSE_ROOT_ID,
};

fn build_test_fuse_attr(ino: u64, size: u64, mode: u32) -> [u8; FUSE_ATTR_LEN] {
    let mut a = [0u8; FUSE_ATTR_LEN];
    a[0..8].copy_from_slice(&ino.to_le_bytes());
    a[8..16].copy_from_slice(&size.to_le_bytes());
    a[60..64].copy_from_slice(&mode.to_le_bytes());
    a[64..68].copy_from_slice(&1u32.to_le_bytes());
    a[80..84].copy_from_slice(&4096u32.to_le_bytes());
    a
}

fn build_test_entry_out(nodeid: u64, mode: u32, size: u64) -> [u8; FUSE_ENTRY_OUT_LEN] {
    let mut out = [0u8; FUSE_ENTRY_OUT_LEN];
    out[0..8].copy_from_slice(&nodeid.to_le_bytes());
    let attr = build_test_fuse_attr(nodeid, size, mode);
    out[40..40 + FUSE_ATTR_LEN].copy_from_slice(&attr);
    out
}

fn send_test_reply(dev: &FuseDevEndpoint, unique: u64, error: i32, payload: &[u8]) {
    let len = (16 + payload.len()) as u32;
    let mut frame = [0u8; 256];
    frame[0..4].copy_from_slice(&len.to_le_bytes());
    frame[4..8].copy_from_slice(&error.to_le_bytes());
    frame[8..16].copy_from_slice(&unique.to_le_bytes());
    frame[16..16 + payload.len()].copy_from_slice(payload);
    let _ = dev.write(&frame[..16 + payload.len()]);
}

#[test]
// lint-fallible-fn: INFALLIBLE-OK(hosted regression test for FUSE_LOOKUP root balancing and truncated FUSE_OPEN release)
fn fuse_lookup_dotdot_root_balances_forget_and_truncated_open_releases_fh() {
    extern crate std;
    use std::sync::Arc as StdArc;

    let _lock = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    const CHILD_DIR_ID: u64 = 10;
    const CHILD_FILE_ID: u64 = 11;
    const TRUNC_FH: u64 = 0xDEAD_BEEF_1234_5678;

    let dev = FuseDevEndpoint::open_new().expect("open /dev/fuse");
    let ch = dev.channel();
    let fs = FuseFs::mount(ch, FuseMountOptions::default()).expect("mount fuse");

    let root_forget_nlookup = StdArc::new(AtomicU64::new(0));
    let released_fh = StdArc::new(AtomicU64::new(0));
    let release_count = StdArc::new(AtomicUsize::new(0));
    let stop = StdArc::new(AtomicBool::new(false));

    let root_forget_d = StdArc::clone(&root_forget_nlookup);
    let released_fh_d = StdArc::clone(&released_fh);
    let release_count_d = StdArc::clone(&release_count);
    let stop_d = StdArc::clone(&stop);

    let daemon = std::thread::spawn(move || {
        let mut req_buf = alloc::vec![0u8; 4096];
        while !stop_d.load(Ordering::Acquire) {
            let n = match dev.read(&mut req_buf, true) {
                Ok(n) if n >= 40 => n,
                _ => {
                    std::thread::yield_now();
                    continue;
                }
            };
            let opcode = u32::from_le_bytes(req_buf[4..8].try_into().unwrap());
            let unique = u64::from_le_bytes(req_buf[8..16].try_into().unwrap());
            let nodeid = u64::from_le_bytes(req_buf[16..24].try_into().unwrap());
            let payload = &req_buf[40..n];
            match opcode {
                FUSE_INIT => {
                    let mut init_out = [0u8; 64];
                    init_out[0..4].copy_from_slice(&7u32.to_le_bytes());
                    init_out[4..8].copy_from_slice(&31u32.to_le_bytes());
                    init_out[24..28].copy_from_slice(&(128u32 * 1024).to_le_bytes());
                    send_test_reply(&dev, unique, 0, &init_out);
                }
                FUSE_LOOKUP => {
                    let name_bytes = payload.split(|&b| b == 0).next().unwrap_or(&[]);
                    let name = core::str::from_utf8(name_bytes).unwrap_or("");
                    match name {
                        "sub" => {
                            let entry = build_test_entry_out(CHILD_DIR_ID, 0o040755, 0);
                            send_test_reply(&dev, unique, 0, &entry);
                        }
                        ".." => {
                            let entry = build_test_entry_out(FUSE_ROOT_ID, 0o040755, 0);
                            send_test_reply(&dev, unique, 0, &entry);
                        }
                        "file" => {
                            let entry = build_test_entry_out(CHILD_FILE_ID, 0o100644, 64);
                            send_test_reply(&dev, unique, 0, &entry);
                        }
                        _ => send_test_reply(&dev, unique, -2, &[]),
                    }
                }
                FUSE_FORGET => {
                    if nodeid == FUSE_ROOT_ID && payload.len() >= 8 {
                        let nlookup = u64::from_le_bytes(payload[0..8].try_into().unwrap());
                        root_forget_d.fetch_add(nlookup, Ordering::AcqRel);
                    }
                }
                FUSE_OPEN => {
                    // Return a truncated 12-byte open reply (8-byte fh + 4 bytes < 16 bytes).
                    let mut truncated = [0u8; 12];
                    truncated[0..8].copy_from_slice(&TRUNC_FH.to_le_bytes());
                    send_test_reply(&dev, unique, 0, &truncated);
                }
                FUSE_RELEASE => {
                    if payload.len() >= 8 {
                        let fh = u64::from_le_bytes(payload[0..8].try_into().unwrap());
                        released_fh_d.store(fh, Ordering::Release);
                    }
                    // lint-fetch-add: allow (test counter)
                    release_count_d.fetch_add(1, Ordering::AcqRel);
                    send_test_reply(&dev, unique, 0, &[]);
                }
                _ => send_test_reply(&dev, unique, -38, &[]),
            }
        }
    });

    let root = fs.root_inode();
    let sub = fs.lookup(&root, "sub").expect("lookup sub");
    let dotdot = fs
        .lookup(&sub, "..")
        .expect("lookup .. returning FUSE_ROOT_ID must resolve mount root");
    assert_eq!(dotdot.ino(), FUSE_ROOT_ID);

    // Regular file open with truncated 12-byte FUSE_OPEN reply must fail EIO
    // AND emit compensating FUSE_RELEASE for the recovered fh.
    let file = fs.lookup(&root, "file").expect("lookup file");
    let prepared = PreparedFileHandle::try_new().expect("prepare file handle");
    let open_res = file.open(OpenFlags(OpenFlags::O_RDONLY), prepared);
    assert!(
        matches!(open_res, Err(FsError::Io)),
        "truncated 12-byte FUSE_OPEN reply must return EIO"
    );

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while root_forget_nlookup.load(Ordering::Acquire) < 1
        || release_count.load(Ordering::Acquire) < 1
    {
        if std::time::Instant::now() >= deadline {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    stop.store(true, Ordering::Release);
    drop(sub);
    drop(dotdot);
    drop(root);
    drop(fs);
    daemon.join().expect("daemon join");

    assert_eq!(
        root_forget_nlookup.load(Ordering::Acquire),
        1,
        "FUSE_LOOKUP(\"..\") returning FUSE_ROOT_ID must emit compensating FORGET(root, 1)"
    );
    assert_eq!(
        release_count.load(Ordering::Acquire),
        1,
        "truncated FUSE_OPEN reply with recoverable fh must emit compensating FUSE_RELEASE"
    );
    assert_eq!(released_fh.load(Ordering::Acquire), TRUNC_FH);
}
