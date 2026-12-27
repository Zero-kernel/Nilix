"""Run the production C result publisher against a host syscall shim."""

import errno
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
HARNESS = r'''
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>

static int observed_open(const char *path, int flags, ...);
static ssize_t observed_write(int fd, const void *buffer, size_t count);
static int observed_close(int fd);
static long observed_syscall(long number, ...);

#define main guest_executor_main
#define open observed_open
#define write observed_write
#define close observed_close
#define syscall observed_syscall
#include "nilix_syz_executor.c"
#undef main
#undef open
#undef write
#undef close
#undef syscall

static const char *mode;
static char event_log[512];
static size_t event_len;
static int file_fd_open;
static int dir_fd_open;
static int open_flags_seen;
static int dir_flags_seen;

static void record_event(const char *name) {
    const int n = snprintf(
        event_log + event_len,
        sizeof(event_log) - event_len,
        "%s%s",
        event_len > 0 ? "," : "",
        name
    );
    if (n > 0 && (size_t)n < sizeof(event_log) - event_len) {
        event_len += (size_t)n;
    }
}

static int observed_open(const char *path, int flags, ...) {
    if (strcmp(path, RESULT_TEMP_PATH) == 0) {
        record_event("open_tmp");
        open_flags_seen = flags;
        file_fd_open = 1;
        return 101;
    }
    if (strcmp(path, RESULT_DIR_PATH) == 0) {
        record_event("open_dir");
        dir_flags_seen = flags;
        if (strcmp(mode, "dir_open_error") == 0) {
            errno = ENOENT;
            return -1;
        }
        dir_fd_open = 1;
        return 202;
    }
    errno = EINVAL;
    return -1;
}

static ssize_t observed_write(int fd, const void *buffer, size_t count) {
    (void)buffer;
    if (fd != 101 || !file_fd_open) {
        errno = EBADF;
        return -1;
    }
    record_event("write_tmp");
    return (ssize_t)count;
}

static int observed_close(int fd) {
    if (fd == 101 && file_fd_open) {
        record_event("close_tmp");
        file_fd_open = 0;
        return 0;
    }
    if (fd == 202 && dir_fd_open) {
        record_event("close_dir");
        dir_fd_open = 0;
        if (strcmp(mode, "dir_close_error") == 0) {
            errno = EIO;
            return -1;
        }
        return 0;
    }
    errno = EBADF;
    return -1;
}

static long observed_syscall(long number, ...) {
    va_list args;
    va_start(args, number);
    const uint64_t a0 = va_arg(args, uint64_t);
    const uint64_t a1 = va_arg(args, uint64_t);
    const uint64_t a2 = va_arg(args, uint64_t);
    const uint64_t a3 = va_arg(args, uint64_t);
    const uint64_t a4 = va_arg(args, uint64_t);
    const uint64_t a5 = va_arg(args, uint64_t);
    va_end(args);
    (void)a5;

    if (number == NILIX_SYS_RENAMEAT2) {
        record_event("renameat2");
        if ((int64_t)a0 != NILIX_AT_FDCWD ||
            strcmp((const char *)(uintptr_t)a1, RESULT_TEMP_PATH) != 0 ||
            (int64_t)a2 != NILIX_AT_FDCWD ||
            strcmp((const char *)(uintptr_t)a3, RESULT_PATH) != 0 ||
            a4 != NILIX_RENAME_NOREPLACE) {
            errno = EINVAL;
            return -1;
        }
        if (strcmp(mode, "rename_error") == 0) {
            errno = EEXIST;
            return -1;
        }
        return 0;
    }
    if (number == NILIX_SYS_SYNCFS) {
        record_event("syncfs");
        if ((int64_t)a0 != 202 || !dir_fd_open) {
            errno = EBADF;
            return -1;
        }
        if (strcmp(mode, "syncfs_error") == 0) {
            errno = EIO;
            return -1;
        }
        return 0;
    }
    if (number == NILIX_SYS_UNLINK) {
        record_event("unlink_tmp");
        return 0;
    }
    errno = ENOSYS;
    return -1;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        return 2;
    }
    mode = argv[1];
    memset(result_buffer, 0x5a, 64);
    ExecutorError error = {"none", 0};
    const int status = write_result_file(64, &error);
    const int dir_flags_ok =
        (dir_flags_seen & (O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW)) ==
        (O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
    printf(
        "%d %s %" PRId64 " %d %d %d %s\n",
        status,
        error.stage,
        error.code,
        file_fd_open,
        dir_fd_open,
        dir_flags_ok,
        event_log
    );
    return 0;
}
'''


class ExecutorResultPublishTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which("cc")
        if compiler is None:
            raise RuntimeError("the executor result regression requires a C compiler")
        cls.directory = tempfile.TemporaryDirectory(prefix="nilix-executor-result-")
        cls.addClassCleanup(cls.directory.cleanup)
        root = Path(cls.directory.name)
        source = root / "publisher.c"
        cls.binary = root / "publisher"
        source.write_text(HARNESS)
        compiled = subprocess.run(
            [compiler, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
             "-I", str(ROOT / "userspace"), str(source), "-o", str(cls.binary)],
            capture_output=True, text=True,
        )
        if compiled.returncode:
            raise RuntimeError(f"executor publisher harness compilation failed:\n{compiled.stderr}")

    def run_mode(self, mode):
        fields = subprocess.run(
            [str(self.binary), mode],
            check=True, capture_output=True, text=True,
        ).stdout.split()
        status, stage, code, file_open, dir_open, dir_flags_ok, events = fields
        self.assertEqual(int(file_open), 0, "temporary result fd leaked")
        self.assertEqual(int(dir_open), 0, "result directory fd leaked")
        return int(status), stage, int(code), bool(int(dir_flags_ok)), events

    def test_publish_checkpoints_result_directory_with_syncfs_after_rename(self):
        status, stage, code, dir_flags_ok, events = self.run_mode("normal")
        self.assertEqual((status, stage, code), (0, "none", 0))
        self.assertTrue(dir_flags_ok)
        self.assertEqual(
            events,
            "open_tmp,write_tmp,close_tmp,renameat2,open_dir,syncfs,close_dir",
        )

    def test_syncfs_failure_closes_dir_fd_and_reports_result_syncfs(self):
        status, stage, code, _, events = self.run_mode("syncfs_error")
        self.assertEqual((status, stage, code), (-1, "result_syncfs", -errno.EIO))
        self.assertEqual(
            events,
            "open_tmp,write_tmp,close_tmp,renameat2,open_dir,syncfs,close_dir",
        )

    def test_dir_open_failure_reports_result_dir_open_without_unlinking_temp(self):
        status, stage, code, _, events = self.run_mode("dir_open_error")
        self.assertEqual((status, stage, code), (-1, "result_dir_open", -errno.ENOENT))
        self.assertEqual(
            events,
            "open_tmp,write_tmp,close_tmp,renameat2,open_dir",
        )

    def test_dir_close_failure_reports_result_dir_close(self):
        status, stage, code, _, events = self.run_mode("dir_close_error")
        self.assertEqual((status, stage, code), (-1, "result_dir_close", -errno.EIO))
        self.assertEqual(
            events,
            "open_tmp,write_tmp,close_tmp,renameat2,open_dir,syncfs,close_dir",
        )

    def test_rename_failure_unlinks_temp_and_skips_syncfs(self):
        status, stage, code, _, events = self.run_mode("rename_error")
        self.assertEqual((status, stage, code), (-1, "result_rename", -errno.EEXIST))
        self.assertEqual(
            events,
            "open_tmp,write_tmp,close_tmp,renameat2,unlink_tmp",
        )


if __name__ == "__main__":
    unittest.main()
