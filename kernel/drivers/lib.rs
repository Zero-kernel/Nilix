#![no_std]
#![feature(abi_x86_interrupt)]
#![feature(allocator_api)]
extern crate alloc;

pub mod audio;
pub mod bus;
pub mod drm_virtio_gpu;
pub mod framebuffer;
pub mod keyboard;
pub mod usb_xhci;
pub mod vga_buffer;
pub mod virtio_fs;
pub mod virtio_vsock;

// 宏已经通过 #[macro_export] 在 crate 根部导出了，无需重新导出

// Re-export keyboard API for convenient access
pub use keyboard::{
    available as keyboard_available, clear as keyboard_clear, has_input as keyboard_has_input,
    push_scancode, read_buf as keyboard_read, read_buf_with_commit as keyboard_read_with_commit,
    read_char as keyboard_read_char,
};

pub fn init() {
    // 不使用 println! 宏，因为它还没有完全初始化
    // 驱动程序初始化静默完成
}
