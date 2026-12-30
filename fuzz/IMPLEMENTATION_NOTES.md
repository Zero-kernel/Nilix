# Kernel Fuzz Testing - Implementation Notes

## Issue: no_std Kernel + cargo-fuzz Incompatibility

The fuzz targets as written cannot compile because:
1. The kernel is `no_std` bare-metal code
2. cargo-fuzz/libFuzzer requires a hosted environment (std)
3. Cannot directly link kernel modules into userspace fuzz harness

## Recommended Approaches

### Approach 1: Unit-Level Fuzzing (Immediate)
Extract pure algorithms into separate crates that can be tested in `std` environment:
- Path parsing logic
- ELF header validation
- Signal frame construction
- VFS operations (in-memory only)

### Approach 2: QEMU-based Fuzzing (Medium-term)
Use a kernel fuzzing framework like:
- **syzkaller** - Google's kernel fuzzer (most mature)
- **kAFL** - Hardware-assisted kernel fuzzing
- **TriforceAFL** - QEMU + AFL integration

### Approach 3: Syscall Fuzzing via Syscall Stub (Long-term)
Create a minimal userspace harness that:
1. Boots the kernel in QEMU
2. Makes syscalls with fuzzed inputs
3. Monitors for crashes/hangs
4. Uses AFL++ or libFuzzer as the fuzzing engine

## Immediate Action: syzkaller Integration

syzkaller is the industry-standard kernel fuzzer used by Linux, FreeBSD, and others.

### Setup Steps

1. **Install syzkaller**
   ```bash
   git clone https://github.com/google/syzkaller
   cd syzkaller
   make
   ```

2. **Create syscall descriptions** (`sys/nilix/nilix.txt`)
   ```
   # Nilix syscall descriptions for syzkaller
   read(fd fd, buf buffer[out], count len[buf])
   write(fd fd, buf buffer[in], count len[buf])
   open(path ptr[in, filename], flags flags[open_flags], mode flags[open_mode]) fd
   close(fd fd)
   # ... add all syscalls
   ```

3. **Create kernel config** (`nilix.cfg`)
   ```json
   {
     "target": "linux/amd64",
     "http": "0.0.0.0:56741",
     "workdir": "./workdir",
     "kernel_obj": "./path/to/kernel.elf",
     "image": "./path/to/disk.img",
     "sshkey": "./ssh-key",
     "syzkaller": "./syzkaller",
     "procs": 8,
     "type": "qemu",
     "vm": {
       "count": 4,
       "cpu": 2,
       "mem": 2048,
       "kernel": "./kernel.elf",
       "cmdline": "console=ttyS0"
     }
   }
   ```

4. **Run syzkaller**
   ```bash
   ./bin/syz-manager -config=nilix.cfg
   ```

## Alternative: Targeted Unit Testing

Since full kernel fuzzing requires significant setup, the **best immediate approach** is:

### Create Fuzzable Unit Tests

Move complex parsing/validation logic into testable functions:

**Example: kernel/kernel_core/syscall_validation.rs**
```rust
#[cfg(test)]
mod fuzz_tests {
    use super::*;
    
    // Can be fuzzed with cargo-fuzz in std environment
    pub fn validate_fcntl_args(fd: i32, cmd: i32, arg: u64) -> Result<(), SyscallError> {
        // Pure validation logic extracted from sys_fcntl
    }
    
    pub fn validate_mmap_args(addr: u64, len: u64, prot: i32, flags: i32) -> Result<(), SyscallError> {
        // Pure validation logic extracted from sys_mmap
    }
}
```

Then create std-compatible fuzz harness in `fuzz/`:
```rust
use kernel_validation::*; // Separate validation crate

fuzz_target!(|input: (i32, i32, u64)| {
    let _ = validate_fcntl_args(input.0, input.1, input.2);
});
```

## Status (updated)

The "cannot compile" premise above held only for the whole kernel. The kernel's
pure validation/parsing layers and isolated stateful components compile and link
into hosted `std` cargo-fuzz harnesses once `mm`'s `#[global_allocator]` and
bare-metal CPU-local instructions are gated under `host_harness` cargo features
(see `fuzz/Cargo.toml` and `fuzz/coverage.json`).

Current classification (authoritative source: `fuzz/coverage.json`):

- ✅ **Production parsers (4 scheduled targets):** `fuzz_elf_loader`
  (`kernel_core::validate_elf_image`), `fuzz_network_packet` (`net` frame
  decoders), `fuzz_vfs_path` (`vfs::normalize_path` / `split_path`), and
  `fuzz_memory_ops` (production physical-range admission against a `u128`
  reference).
- ✅ **Production stateful components (6 scheduled targets):** `fuzz_syscall`
  (`UserAddr` arithmetic), `fuzz_signal_delivery` (`PendingSignals`),
  `fuzz_ipc_message` (`PipeInner` ring + owned-heap admission/accounting),
  `fuzz_scheduler` (`StealHint`), `fuzz_cgroup_ops` (`pids` admission/release),
  and `fuzz_futex_ops` (`FUTEX_WAKE_OP` decode/arithmetic).
- ✅ **Guest E2E (1 scheduled target):** `fuzz_syscall_qemu` (authenticated
  QEMU syscall executor with KCOV coverage and return-value receipts).
- ⚠️ **Model-only (2 non-campaign targets):** `fuzz_buddy_allocator` and
  `fuzz_page_table_ops` remain simplified models, explicitly excluded from
  scheduled campaigns and production coverage claims.

## Decision

Keep every scheduled target backed by production parser/component code or the
authenticated QEMU executor, enforce that classification via
`scripts/tools/fuzz_coverage.py` against `fuzz/coverage.json`, and keep
model-only harnesses excluded from campaigns until replaced with production code.

## References

- [syzkaller docs](https://github.com/google/syzkaller/tree/master/docs)
- [Linux kernel fuzzing](https://www.kernel.org/doc/html/latest/dev-tools/kunit/running_tips.html#fuzzing)
- [kAFL paper](https://github.com/IntelLabs/kAFL)
