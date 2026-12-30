//! Production `livepatch::KernelOps` wiring for Nilix.
//!
//! Bridges the `livepatch` crate to Nilix's privilege model, LSM hooks,
//! SMAP-safe usercopy, W^X `KPATCH_EXEC_REGION` allocator, direct-map alias
//! text-poking (kernel `.text` is never mapped writable), and SMP IPI
//! instruction-stream synchronization.

use crate::process;
use crate::syscall::{lsm_process_ctx_from, SyscallError};
use crate::usercopy;

const CAP_SYS_MODULE: u32 = 16;

/// Production `KernelOps` provider installed into `livepatch::init()` at boot
/// whenever build-time ECDSA P-256 trust root keys are provisioned.
pub struct KernelLivepatchOps;

pub static KERNEL_LIVEPATCH_OPS: KernelLivepatchOps = KernelLivepatchOps;

#[inline]
fn current_lsm_ctx() -> Result<lsm::ProcessCtx, livepatch::Errno> {
    let pid = process::current_pid().ok_or(livepatch::Errno::EPERM)?;
    let proc_arc = process::get_process(pid).ok_or(livepatch::Errno::EPERM)?;
    let proc = proc_arc.lock();
    let ctx = lsm_process_ctx_from(&proc).map_err(|_| livepatch::Errno::EPERM)?;
    Ok(ctx)
}

impl livepatch::KernelOps for KernelLivepatchOps {
    fn is_privileged(&self) -> bool {
        let Some(pid) = process::current_pid() else {
            return false;
        };
        let Some(proc_arc) = process::get_process(pid) else {
            return false;
        };
        let proc = proc_arc.lock();
        if !proc.user_ns.is_root() {
            return false;
        }
        proc.try_credentials_read()
            .is_some_and(|creds| creds.euid == 0 && creds.has_cap(CAP_SYS_MODULE))
    }

    fn check_lsm_kpatch_load(&self, patch_len: usize) -> Result<(), livepatch::Errno> {
        let ctx = current_lsm_ctx()?;
        lsm::hook_kpatch_load(&ctx, patch_len).map_err(|_| livepatch::Errno::EPERM)
    }

    fn check_lsm_kpatch_enable(&self, patch_id: u64) -> Result<(), livepatch::Errno> {
        let ctx = current_lsm_ctx()?;
        lsm::hook_kpatch_enable(&ctx, patch_id).map_err(|_| livepatch::Errno::EPERM)
    }

    fn check_lsm_kpatch_disable(&self, patch_id: u64) -> Result<(), livepatch::Errno> {
        let ctx = current_lsm_ctx()?;
        lsm::hook_kpatch_disable(&ctx, patch_id).map_err(|_| livepatch::Errno::EPERM)
    }

    fn check_lsm_kpatch_unload(&self, patch_id: u64) -> Result<(), livepatch::Errno> {
        let ctx = current_lsm_ctx()?;
        lsm::hook_kpatch_unload(&ctx, patch_id).map_err(|_| livepatch::Errno::EPERM)
    }

    unsafe fn copy_from_user(
        &self,
        dst: *mut u8,
        user_src: usize,
        len: usize,
    ) -> Result<(), livepatch::Errno> {
        if len == 0 {
            return Ok(());
        }
        let dst_slice = core::slice::from_raw_parts_mut(dst, len);
        let src = usercopy::UserSlice::from_const(user_src as *const u8, len)
            .map_err(|_| livepatch::Errno::EFAULT)?;
        let copied =
            usercopy::copy_from_user_slice(dst_slice, src).map_err(|_| livepatch::Errno::EFAULT)?;
        if copied != len {
            return Err(livepatch::Errno::EFAULT);
        }
        Ok(())
    }

    unsafe fn alloc_exec(&self, len: usize) -> Result<usize, livepatch::Errno> {
        mm::alloc_kpatch_exec_rw(len).map_err(|err| match err {
            mm::MapError::FrameAllocationFailed => livepatch::Errno::ENOMEM,
            _ => livepatch::Errno::EINVAL,
        })
    }

    unsafe fn seal_exec(&self, addr: usize, len: usize) -> Result<(), livepatch::Errno> {
        mm::seal_kpatch_exec_rx(addr, len).map_err(|err| match err {
            mm::MapError::FrameAllocationFailed => livepatch::Errno::ENOMEM,
            _ => livepatch::Errno::EINVAL,
        })
    }

    unsafe fn free_exec(&self, addr: usize, len: usize) {
        mm::free_kpatch_exec(addr, len);
    }

    unsafe fn make_text_writable(&self, _addr: usize, _len: usize) -> Result<(), livepatch::Errno> {
        // Production livepatch writes exclusively through `text_poke_u8`'s
        // validated RW+NX direct-map alias and never marks kernel `.text` writable.
        Err(livepatch::Errno::ENOSYS)
    }

    unsafe fn make_text_readonly(&self, _addr: usize, _len: usize) {}

    fn validate_target(&self, target: usize) -> Result<(), livepatch::Errno> {
        crate::probes::validate_livepatch_target(target as u64).map_err(|err| match err {
            SyscallError::EBUSY => livepatch::Errno::EBUSY,
            _ => livepatch::Errno::EINVAL,
        })
    }

    unsafe fn text_poke_u8(
        &self,
        target: usize,
        expected: Option<u8>,
        new_byte: u8,
        mismatch_err: livepatch::Errno,
        before_write: &dyn Fn(),
    ) -> Result<u8, livepatch::Errno> {
        crate::probes::livepatch_text_poke_u8(
            target as u64,
            expected,
            new_byte,
            mismatch_err,
            before_write,
        )
    }

    fn sync_cores(&self) {
        crate::probes::sync_all_cores_icache_pub();
    }

    fn flush_icache(&self, _addr: usize, _len: usize) {
        #[cfg(all(target_arch = "x86_64", target_os = "none"))]
        unsafe {
            core::arch::asm!(
                "push rbx",
                "cpuid",
                "pop rbx",
                inout("eax") 0u32 => _,
                out("ecx") _,
                out("edx") _,
                options(preserves_flags)
            );
        }
    }
}

/// Initialize the production livepatch subsystem once kernel probe/arch
/// blacklists are populated. Returns `Err(ENOSYS)` (fail-closed) if no
/// build-time P-256 trust keys were provisioned.
pub fn init_livepatch_subsystem() -> Result<usize, livepatch::Errno> {
    if livepatch::trusted_key_count() == 0 {
        return Err(livepatch::Errno::ENOSYS);
    }
    mm::prepare_text_poke_window().map_err(|err| match err {
        mm::MapError::FrameAllocationFailed => livepatch::Errno::ENOMEM,
        _ => livepatch::Errno::EINVAL,
    })?;
    livepatch::init(&KERNEL_LIVEPATCH_OPS)?;
    Ok(livepatch::trusted_key_count())
}

/// Fast lock-free check used by the Ring-0 `#BP` exception handler.
#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
pub fn has_active_livepatches() -> bool {
    livepatch::has_active_patches()
}

/// Redirect a Ring-0 `#BP` hit to an active livepatch handler if present.
#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
pub fn handle_livepatch_breakpoint(rip: u64) -> Option<u64> {
    livepatch::breakpoint_dispatch_value(rip)
}

/// Protected `livepatch_ops` code ranges registered in the kprobe/livepatch
/// blacklist to prevent recursive `#BP` faults.
///
/// On bare-metal builds (`target_os = "none"`), these functions reside in the
/// linker-bounded `.noprobe.text` section registered via
/// `livepatch::protected_runtime_ranges()`, so no guessed 4 KiB spans are emitted.
#[cfg(target_os = "none")]
pub fn protected_ops_ranges() -> [(usize, usize); 0] {
    []
}

#[cfg(not(target_os = "none"))]
pub fn protected_ops_ranges() -> [(usize, usize); 2] {
    [
        (handle_livepatch_breakpoint as *const () as usize, 1),
        (has_active_livepatches as *const () as usize, 1),
    ]
}
