//! Network packet buffer implementation.
//!
//! This module provides DMA-compatible packet buffers with configurable
//! headroom and tailroom for efficient protocol header manipulation.

use alloc::vec::Vec;
use core::slice;
use core::sync::atomic::{AtomicU64, Ordering};
use spin::Mutex;
use x86_64::PhysAddr;

use crate::{DEFAULT_HEADROOM, DEFAULT_MTU, DEFAULT_TAILROOM};
use mm::dma::{
    alloc_dma_buffer_for_domain, DmaBuffer, DmaDirection, DmaError, DomainId, DMA_PAGE_SIZE,
};

// ============================================================================
// NetBuf - Network Packet Buffer
// ============================================================================

/// A network packet buffer with DMA support and headroom/tailroom management.
///
/// `NetBuf` provides a contiguous memory region for network packets, with
/// reserved space at the head and tail for protocol headers and trailers.
/// The buffer tracks both virtual and physical addresses for DMA operations.
///
/// # Memory Layout
///
/// ```text
/// +-------------+------------------+-------------+
/// |  headroom   |      data        |  tailroom   |
/// +-------------+------------------+-------------+
/// ^             ^                  ^             ^
/// |             |                  |             |
/// virt_base     data_offset        data_end      total_len
/// ```
///
/// # Safety
///
/// The buffer owns the physical memory and provides safe access through
/// slice references. Raw pointer access is only used internally.
/// Transmit hardware offload request attached to a `NetBuf`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TxOffload {
    /// No hardware offload; checksums and segmentation already completed in software.
    #[default]
    None,
    /// Partial transport checksum offload (`VIRTIO_NET_HDR_F_NEEDS_CSUM`).
    Csum {
        /// Byte offset from start of Ethernet frame where checksumming starts (L4 header).
        csum_start: u16,
        /// Byte offset from `csum_start` to the 16-bit checksum field (TCP=16, UDP=6).
        csum_offset: u16,
    },
    /// IPv4 TCP Segmentation Offload (`VIRTIO_NET_HDR_GSO_TCPV4` + `NEEDS_CSUM`).
    Tso4 {
        /// Combined Ethernet + IPv4 + TCP header length in bytes.
        hdr_len: u16,
        /// Maximum TCP payload size per segmented wire packet (MSS).
        gso_size: u16,
        /// Byte offset to start of TCP header.
        csum_start: u16,
        /// Byte offset within TCP header to checksum field (16).
        csum_offset: u16,
    },
    /// IPv6 TCP Segmentation Offload (`VIRTIO_NET_HDR_GSO_TCPV6` + `NEEDS_CSUM`).
    Tso6 {
        /// Combined Ethernet + IPv6 + TCP header length in bytes.
        hdr_len: u16,
        /// Maximum TCP payload size per segmented wire packet (MSS).
        gso_size: u16,
        /// Byte offset to start of TCP header.
        csum_start: u16,
        /// Byte offset within TCP header to checksum field (16).
        csum_offset: u16,
    },
}

/// Receive hardware offload metadata recorded on a `NetBuf`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RxOffload {
    /// No hardware checksum offload claimed.
    #[default]
    None,
    /// NIC/hypervisor verified transport checksum (`VIRTIO_NET_HDR_F_DATA_VALID`).
    ChecksumVerified,
}

/// Maximum number of non-linear physical scatter-gather payload fragments
/// attached to a single [`NetBuf`] (mirrors Linux `skb_shared_info::frags[]`).
pub const MAX_NETBUF_FRAGS: usize = 8;

/// One non-linear physical page fragment in a scatter-gather [`NetBuf`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NetBufFrag {
    /// Physical address of the page containing fragment data.
    pub phys_addr: u64,
    /// Byte offset inside the page (`0..4096`).
    pub offset: u16,
    /// Byte length of this fragment (`1..=4096`).
    pub len: u16,
}

/// Fixed-capacity inline scatter-gather fragment table attached to a [`NetBuf`]
/// (zero heap allocation, mirroring Linux `skb_shared_info::frags[]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NetBufFragList {
    frags: [NetBufFrag; MAX_NETBUF_FRAGS],
    nr_frags: u8,
    frags_len: usize,
}

impl Default for NetBufFragList {
    fn default() -> Self {
        Self::new()
    }
}

impl NetBufFragList {
    /// Create an empty scatter-gather fragment list.
    #[inline]
    pub const fn new() -> Self {
        Self {
            frags: [NetBufFrag {
                phys_addr: 0,
                offset: 0,
                len: 0,
            }; MAX_NETBUF_FRAGS],
            nr_frags: 0,
            frags_len: 0,
        }
    }

    /// Append a non-linear physical fragment. Returns `false` if full, `len == 0`,
    /// or `offset + len > DMA_PAGE_SIZE`.
    pub fn add_frag(&mut self, phys_addr: u64, offset: u16, len: u16) -> bool {
        let idx = usize::from(self.nr_frags);
        if idx >= MAX_NETBUF_FRAGS || len == 0 {
            return false;
        }
        let end = u32::from(offset).saturating_add(u32::from(len));
        if end > DMA_PAGE_SIZE as u32 {
            return false;
        }
        self.frags[idx] = NetBufFrag {
            phys_addr,
            offset,
            len,
        };
        self.nr_frags += 1;
        self.frags_len = self.frags_len.saturating_add(usize::from(len));
        true
    }

    /// Return the slice of attached fragments.
    #[inline]
    pub fn frags(&self) -> &[NetBufFrag] {
        &self.frags[..usize::from(self.nr_frags)]
    }

    /// Number of attached fragments.
    #[inline]
    pub fn nr_frags(&self) -> usize {
        usize::from(self.nr_frags)
    }

    /// True if at least one fragment is attached.
    #[inline]
    pub fn is_nonlinear(&self) -> bool {
        self.nr_frags > 0
    }

    /// Aggregate byte length across all fragments.
    #[inline]
    pub fn total_len(&self) -> usize {
        self.frags_len
    }

    /// Detach all fragments.
    #[inline]
    pub fn clear(&mut self) {
        self.nr_frags = 0;
        self.frags_len = 0;
    }
}

/// Zero-copy transmit completion descriptor attached to a `MSG_ZEROCOPY` [`NetBuf`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZeroCopyToken {
    /// Owning socket identifier for completion routing.
    pub socket_id: u64,
    /// Monotonic per-socket zero-copy notification key (`ee_info` / `ee_data`).
    pub notify_id: u32,
    /// `true` if the stack had to fall back to a kernel copy (`SO_EE_CODE_ZEROCOPY_COPIED`).
    pub copied: bool,
}

#[derive(Debug)]
enum NetBufBacking {
    Dma(DmaBuffer),
    /// Placeholder used only inside `Drop` after returning a pooled TX DMA page
    /// to `TX_DMA_POOL` (`net-tcp-stack-11`).
    Released,
    #[cfg(test)]
    Host {
        page: alloc::boxed::Box<[u8; DMA_PAGE_SIZE]>,
        fake_phys: u64,
    },
}

impl NetBufBacking {
    #[inline]
    fn virt_ptr(&self) -> *const u8 {
        match self {
            Self::Dma(dma) => dma.virt_ptr() as *const u8,
            Self::Released => core::ptr::null(),
            #[cfg(test)]
            Self::Host { page, .. } => page.as_ptr(),
        }
    }

    #[inline]
    fn virt_ptr_mut(&mut self) -> *mut u8 {
        match self {
            Self::Dma(dma) => dma.virt_ptr(),
            Self::Released => core::ptr::null_mut(),
            #[cfg(test)]
            Self::Host { page, .. } => page.as_mut_ptr(),
        }
    }

    #[inline]
    fn phys(&self) -> u64 {
        match self {
            Self::Dma(dma) => dma.phys(),
            Self::Released => 0,
            #[cfg(test)]
            Self::Host { fake_phys, .. } => *fake_phys,
        }
    }

    #[inline]
    fn iova(&self) -> u64 {
        match self {
            Self::Dma(dma) => dma.iova(),
            Self::Released => 0,
            #[cfg(test)]
            Self::Host { fake_phys, .. } => *fake_phys,
        }
    }

    #[inline]
    fn size(&self) -> usize {
        match self {
            Self::Dma(dma) => dma.size(),
            Self::Released => 0,
            #[cfg(test)]
            Self::Host { .. } => DMA_PAGE_SIZE,
        }
    }
}

/// Fixed-capacity recycling pool for 4 KiB TX DMA buffers (`net-tcp-stack-11`).
///
/// Avoids per-packet buddy/IOMMU page allocation and teardown on steady-state
/// off-box transmit. Returned pages are volatile-scrubbed across the full 4 KiB
/// page before re-entering the pool so stale bytes can never leak across tenants.
const TX_DMA_POOL_CAP: usize = 64;

struct TxDmaPool<T = DmaBuffer> {
    slots: [Option<T>; TX_DMA_POOL_CAP],
    len: usize,
}

impl<T> TxDmaPool<T> {
    const fn new() -> Self {
        Self {
            slots: [const { None }; TX_DMA_POOL_CAP],
            len: 0,
        }
    }

    fn pop(&mut self) -> Option<T> {
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        self.slots[self.len].take()
    }

    fn push_with_size(&mut self, item: T, size: usize) -> Result<(), T> {
        if self.len >= TX_DMA_POOL_CAP || size < DMA_PAGE_SIZE {
            return Err(item);
        }
        self.slots[self.len] = Some(item);
        self.len += 1;
        Ok(())
    }
}

impl TxDmaPool<DmaBuffer> {
    fn push(&mut self, dma: DmaBuffer) -> Result<(), DmaBuffer> {
        let size = dma.size();
        self.push_with_size(dma, size)
    }
}

static TX_DMA_POOL: Mutex<TxDmaPool> = Mutex::new(TxDmaPool::new());

#[cfg(test)]
type HostTxPage = (alloc::boxed::Box<[u8; DMA_PAGE_SIZE]>, u64);

#[cfg(test)]
static HOST_TX_DMA_POOL: Mutex<TxDmaPool<HostTxPage>> = Mutex::new(TxDmaPool::new());

#[cfg(test)]
static HOST_TX_DMA_POOL_TEST_LOCK: Mutex<()> = Mutex::new(());

/// Volatile byte-by-byte zero scrub with a compiler fence so the compiler
/// cannot dead-store-eliminate scrubbing of a recycled DMA page before it
/// returns to `TX_DMA_POOL` for another tenant.
#[inline]
fn scrub_page_volatile(bytes: &mut [u8]) {
    for b in bytes.iter_mut() {
        // SAFETY: `b` points to valid, exclusively owned writable memory.
        unsafe { core::ptr::write_volatile(b, 0) };
    }
    core::sync::atomic::compiler_fence(Ordering::SeqCst);
}

/// Obtain a 4 KiB DMA page for off-box transmit mapped read-only
/// (`DmaDirection::ToDevice`) in `domain_id`, reusing a recycled page from
/// `TX_DMA_POOL` only in Legacy (non-IOMMU) mode (`net-tcp-stack-11`).
///
/// Matches `virtio/blk.rs`: whenever IOMMU transitions away from Legacy
/// (Probing / Active / Failed), any cached Legacy pages are drained and
/// allocations go through `alloc_dma_buffer_for_domain(..., ToDevice)` so
/// per-device VT-d domain isolation, directional read-only permissions, and
/// fail-closed contracts are never bypassed.
pub fn alloc_tx_dma_buffer_for_domain(domain_id: DomainId) -> Result<DmaBuffer, DmaError> {
    if let Some(mut pool) = TX_DMA_POOL.try_lock() {
        if mm::dma::is_iommu_legacy() {
            while let Some(dma) = pool.pop() {
                if !dma.is_iommu_mapped() && dma.size() == DMA_PAGE_SIZE {
                    return Ok(dma);
                }
                drop(dma);
            }
        } else {
            while let Some(stale) = pool.pop() {
                drop(stale);
            }
        }
    }
    alloc_dma_buffer_for_domain(domain_id, DMA_PAGE_SIZE, DmaDirection::ToDevice)
}

#[derive(Debug)]
pub struct NetBuf {
    /// DMA buffer backing this packet buffer (IOMMU-mapped).
    dma: NetBufBacking,
    /// Total buffer size in bytes.
    total_len: usize,
    /// Reserved headroom (bytes before data can start).
    headroom: usize,
    /// Reserved tailroom (bytes after max data can end).
    reserved_tailroom: usize,
    /// Current offset where data starts.
    data_offset: usize,
    /// Current linear data length.
    data_len: usize,
    /// Transmit hardware checksum/TSO offload request.
    tx_offload: TxOffload,
    /// Receive hardware checksum verification status.
    rx_offload: RxOffload,
    /// Scatter-gather non-linear payload fragments (`frags[..nr_frags]`).
    sg: NetBufFragList,
    /// Optional `MSG_ZEROCOPY` completion token.
    zc_token: Option<ZeroCopyToken>,
    /// When true, `Drop` volatile-scrubs the full 4 KiB DMA page and returns it
    /// to `TX_DMA_POOL` (only in Legacy mode) instead of immediately freeing it.
    recycle_to_tx_pool: bool,
    /// Hosted test-only counter tracking how many times `NetBuf::reset()` ran
    /// on this buffer instance.
    #[cfg(test)]
    reset_count: u64,
}

// SAFETY: NetBuf owns its memory exclusively and provides synchronized access.
// The raw pointer is only used for internal buffer access and is derived from
// a valid DMA buffer allocation.
unsafe impl Send for NetBuf {}
unsafe impl Sync for NetBuf {}

/// Prevent leaks and information disclosure on drop.
///
/// Pooled TX buffers scrub the entire 4 KiB DMA page (including headroom /
/// `VirtioNetHdr` and tailroom) with volatile writes + `compiler_fence(SeqCst)`
/// and recycle ONLY unmapped Legacy-mode 4 KiB pages back to `TX_DMA_POOL`.
/// All IOMMU-mapped or non-pooled buffers release their `DmaBuffer` directly
/// so `DmaBuffer::drop()` unmaps SLPT entries, scrubs, and frees immediately.
impl Drop for NetBuf {
    fn drop(&mut self) {
        if !self.recycle_to_tx_pool {
            return;
        }
        let backing = core::mem::replace(&mut self.dma, NetBufBacking::Released);
        match backing {
            NetBufBacking::Dma(mut dma) => {
                if !dma.is_iommu_mapped()
                    && dma.size() == DMA_PAGE_SIZE
                    && mm::dma::is_iommu_legacy()
                {
                    // SAFETY: `NetBuf` exclusively owns `dma` on drop (NIC TX
                    // completion has finished before dropping the buffer), and
                    // `dma.size() == DMA_PAGE_SIZE`.
                    let page = unsafe { &mut dma.as_mut_slice()[..DMA_PAGE_SIZE] };
                    scrub_page_volatile(page);
                    if let Some(mut pool) = TX_DMA_POOL.try_lock() {
                        if mm::dma::is_iommu_legacy() {
                            if let Err(unpooled) = pool.push(dma) {
                                drop(pool);
                                drop(unpooled);
                            }
                        } else {
                            while let Some(stale) = pool.pop() {
                                drop(stale);
                            }
                            drop(pool);
                            drop(dma);
                        }
                    } else {
                        drop(dma);
                    }
                } else {
                    drop(dma);
                }
            }
            #[cfg(test)]
            NetBufBacking::Host {
                mut page,
                fake_phys,
            } => {
                scrub_page_volatile(page.as_mut_slice());
                if let Some(mut pool) = HOST_TX_DMA_POOL.try_lock() {
                    if let Err(unpooled) = pool.push_with_size((page, fake_phys), DMA_PAGE_SIZE) {
                        drop(pool);
                        drop(unpooled);
                    }
                }
            }
            NetBufBacking::Released => {}
        }
    }
}

impl NetBuf {
    /// Create a new buffer backed by a DMA buffer (IOMMU-mapped).
    ///
    /// # Arguments
    ///
    /// * `dma` - DMA buffer providing the backing memory (IOMMU-mapped)
    /// * `mtu` - Maximum transmission unit (payload capacity)
    /// * `headroom` - Bytes to reserve at the start for headers
    /// * `tailroom` - Bytes to reserve at the end for trailers
    ///
    /// # Returns
    ///
    /// `None` if `headroom + mtu + tailroom` exceeds the DMA buffer size.
    pub fn new(dma: DmaBuffer, mtu: usize, headroom: usize, tailroom: usize) -> Option<Self> {
        // Use checked arithmetic to prevent integer overflow from
        // bypassing the DMA_PAGE_SIZE bound check below.
        let total_len = headroom.checked_add(mtu)?.checked_add(tailroom)?;

        // Validate that the requested layout fits within the DMA buffer
        if total_len > DMA_PAGE_SIZE || total_len > dma.size() {
            return None;
        }

        Some(NetBuf {
            dma: NetBufBacking::Dma(dma),
            total_len,
            headroom,
            reserved_tailroom: tailroom,
            data_offset: headroom,
            data_len: 0,
            tx_offload: TxOffload::None,
            rx_offload: RxOffload::None,
            sg: NetBufFragList::new(),
            zc_token: None,
            recycle_to_tx_pool: false,
            #[cfg(test)]
            reset_count: 0,
        })
    }

    /// Create a TX `NetBuf` that recycles its DMA page back to `TX_DMA_POOL`
    /// upon completion drop (`net-tcp-stack-11`).
    pub fn new_tx_pooled(
        dma: DmaBuffer,
        mtu: usize,
        headroom: usize,
        tailroom: usize,
    ) -> Option<Self> {
        let mut buf = Self::new(dma, mtu, headroom, tailroom)?;
        buf.recycle_to_tx_pool = true;
        Some(buf)
    }

    /// Create a default-layout TX `NetBuf` backed by `TX_DMA_POOL`.
    pub fn with_tx_pool_defaults(dma: DmaBuffer) -> Option<Self> {
        Self::new_tx_pooled(dma, DEFAULT_MTU, DEFAULT_HEADROOM, DEFAULT_TAILROOM)
    }

    /// Append a non-linear scatter-gather physical fragment to this buffer.
    /// Returns `false` if `MAX_NETBUF_FRAGS` is reached, `len == 0`, or the
    /// fragment crosses a 4 KiB page boundary.
    pub fn add_frag(&mut self, phys_addr: u64, offset: u16, len: u16) -> bool {
        self.sg.add_frag(phys_addr, offset, len)
    }

    /// Return the slice of attached non-linear scatter-gather fragments.
    #[inline]
    pub fn frags(&self) -> &[NetBufFrag] {
        self.sg.frags()
    }

    /// Number of non-linear scatter-gather fragments attached.
    #[inline]
    pub fn nr_frags(&self) -> usize {
        self.sg.nr_frags()
    }

    /// True if this buffer carries one or more non-linear scatter-gather fragments.
    #[inline]
    pub fn is_nonlinear(&self) -> bool {
        self.sg.is_nonlinear()
    }

    /// Total logical packet length (linear head + all scatter-gather fragments).
    #[inline]
    pub fn total_data_len(&self) -> usize {
        self.data_len.saturating_add(self.sg.total_len())
    }

    /// Detach all non-linear scatter-gather fragments without touching linear data.
    #[inline]
    pub fn clear_frags(&mut self) {
        self.sg.clear();
    }

    /// Attach a `MSG_ZEROCOPY` completion token to this packet buffer.
    #[inline]
    pub fn set_zerocopy_token(&mut self, token: ZeroCopyToken) {
        self.zc_token = Some(token);
    }

    /// Peek at any attached `MSG_ZEROCOPY` completion token.
    #[inline]
    pub fn zerocopy_token(&self) -> Option<ZeroCopyToken> {
        self.zc_token
    }

    /// Consume and return any attached `MSG_ZEROCOPY` completion token.
    #[inline]
    pub fn take_zerocopy_token(&mut self) -> Option<ZeroCopyToken> {
        self.zc_token.take()
    }

    /// Returns the transmit offload request for this packet buffer.
    #[inline]
    pub fn tx_offload(&self) -> TxOffload {
        self.tx_offload
    }

    /// Attach a transmit checksum or TSO offload request to this packet buffer.
    #[inline]
    pub fn set_tx_offload(&mut self, offload: TxOffload) {
        self.tx_offload = offload;
    }

    /// Returns the receive checksum offload status for this packet buffer.
    #[inline]
    pub fn rx_offload(&self) -> RxOffload {
        self.rx_offload
    }

    /// Record receive checksum offload metadata on this packet buffer.
    #[inline]
    pub fn set_rx_offload(&mut self, offload: RxOffload) {
        self.rx_offload = offload;
    }

    /// Create a buffer with default layout (MTU=1500, headroom=64, tailroom=64).
    ///
    /// Returns `None` if the DMA buffer is too small.
    pub fn with_defaults(dma: DmaBuffer) -> Option<Self> {
        Self::new(dma, DEFAULT_MTU, DEFAULT_HEADROOM, DEFAULT_TAILROOM)
    }

    /// Returns the current data length.
    #[inline]
    pub fn len(&self) -> usize {
        self.data_len
    }

    /// Returns true if the buffer contains no data.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data_len == 0
    }

    /// Returns the total buffer capacity.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.total_len
    }

    /// Returns the maximum payload capacity (excluding reserved headroom/tailroom).
    #[inline]
    pub fn payload_capacity(&self) -> usize {
        self.total_len - self.headroom - self.reserved_tailroom
    }

    /// Returns the available headroom (bytes before current data start).
    #[inline]
    pub fn headroom(&self) -> usize {
        self.data_offset
    }

    /// Returns the available tailroom (bytes after current data end).
    #[inline]
    pub fn tailroom(&self) -> usize {
        self.total_len - (self.data_offset + self.data_len)
    }

    /// Returns an immutable view of the current data.
    #[inline]
    pub fn data(&self) -> &[u8] {
        self.buffer_slice(self.data_offset, self.data_len)
    }

    /// Returns a mutable view of the current data.
    #[inline]
    pub fn data_mut(&mut self) -> &mut [u8] {
        self.buffer_slice_mut(self.data_offset, self.data_len)
    }

    /// Prepend space to the buffer, returning a mutable view of the new region.
    ///
    /// This operation expands the data region towards the start of the buffer,
    /// consuming headroom. Useful for prepending protocol headers.
    ///
    /// # Arguments
    ///
    /// * `len` - Number of bytes to prepend
    ///
    /// # Returns
    ///
    /// `Some(&mut [u8])` containing the newly prepended region, or `None` if
    /// insufficient headroom is available.
    pub fn push_head(&mut self, len: usize) -> Option<&mut [u8]> {
        if len > self.data_offset {
            return None;
        }

        self.data_offset -= len;
        self.data_len += len;
        Some(self.buffer_slice_mut(self.data_offset, len))
    }

    /// Append space to the buffer, returning a mutable view of the new region.
    ///
    /// This operation expands the data region towards the end of the buffer,
    /// consuming tailroom. Useful for receiving data or adding trailers.
    ///
    /// # Arguments
    ///
    /// * `len` - Number of bytes to append
    ///
    /// # Returns
    ///
    /// `Some(&mut [u8])` containing the newly appended region, or `None` if
    /// insufficient tailroom is available.
    pub fn push_tail(&mut self, len: usize) -> Option<&mut [u8]> {
        if len > self.tailroom() {
            return None;
        }

        let start = self.data_offset + self.data_len;
        self.data_len += len;
        Some(self.buffer_slice_mut(start, len))
    }

    /// Remove and return data from the head of the buffer.
    ///
    /// This operation shrinks the data region from the start, reclaiming
    /// headroom. Useful for stripping protocol headers after processing.
    ///
    /// # Arguments
    ///
    /// * `len` - Number of bytes to remove
    ///
    /// # Returns
    ///
    /// `Some(&[u8])` containing the removed bytes, or `None` if `len` exceeds
    /// the current data length.
    pub fn pull_head(&mut self, len: usize) -> Option<&[u8]> {
        if len > self.data_len {
            return None;
        }

        let start = self.data_offset;
        // Create slice before modifying state
        let slice_ptr = self.dma.virt_ptr();
        self.data_offset += len;
        self.data_len -= len;

        // SAFETY: We've validated bounds and the buffer owns this memory
        Some(unsafe { slice::from_raw_parts(slice_ptr.add(start), len) })
    }

    /// Remove and return data from the tail of the buffer.
    ///
    /// This operation shrinks the data region from the end, reclaiming
    /// tailroom. Useful for removing trailers.
    ///
    /// # Arguments
    ///
    /// * `len` - Number of bytes to remove
    ///
    /// # Returns
    ///
    /// `Some(&[u8])` containing the removed bytes, or `None` if `len` exceeds
    /// the current data length.
    pub fn pull_tail(&mut self, len: usize) -> Option<&[u8]> {
        if len > self.data_len {
            return None;
        }

        let start = self.data_offset + self.data_len - len;
        self.data_len -= len;

        // SAFETY: We've validated bounds and the buffer owns this memory
        Some(unsafe { slice::from_raw_parts(self.dma.virt_ptr().add(start), len) })
    }

    /// Returns the IOMMU-mapped DMA IOVA of the current data start.
    #[inline]
    pub fn dma_iova(&self) -> u64 {
        self.dma.iova() + self.data_offset as u64
    }

    /// Returns the remaining backing DMA capacity in bytes from `data_offset`
    /// to the end of the underlying DMA allocation.
    #[inline]
    pub fn dma_tail_capacity(&self) -> usize {
        self.dma.size().saturating_sub(self.data_offset)
    }

    /// Returns the physical address of the current data start.
    ///
    /// Use this address for DMA operations when the device needs to read
    /// or write packet data.
    #[inline]
    pub fn phys_addr(&self) -> PhysAddr {
        PhysAddr::new(self.dma.phys()) + self.data_offset as u64
    }

    /// Returns the physical address of the buffer base.
    ///
    /// This is the start of the entire buffer including headroom.
    #[inline]
    pub fn buffer_phys_addr(&self) -> PhysAddr {
        PhysAddr::new(self.dma.phys())
    }

    /// Reset the buffer for reuse.
    ///
    /// This restores the initial headroom/tailroom configuration and
    /// clears the data length.
    ///
    /// # R43-5 FIX (v3): Zero the ENTIRE buffer to prevent information leakage
    /// When buffers are returned to the pool and reused for RX, stale data
    /// could be exposed to DMA devices. We must zero the complete buffer
    /// including tailroom in case future offload features expose it.
    pub fn reset(&mut self) {
        // Zero the ENTIRE backing DMA allocation (not just `total_len`), so
        // hardware writing up to its configured RX buffer size (e.g. e1000 2048B)
        // or trailers can never leave stale bytes across buffer reuse.
        let size = self.dma.size();
        unsafe {
            core::ptr::write_bytes(self.dma.virt_ptr_mut(), 0, size);
        }

        self.data_offset = self.headroom;
        self.data_len = 0;
        self.tx_offload = TxOffload::None;
        self.rx_offload = RxOffload::None;
        self.sg.clear();
        self.zc_token = None;
        #[cfg(test)]
        {
            self.reset_count = self.reset_count.saturating_add(1);
        }
    }

    #[cfg(test)]
    pub(crate) fn new_host_for_test(fake_phys: u64) -> Self {
        Self::new_host_with_mtu_for_test(fake_phys, DEFAULT_MTU)
    }

    #[cfg(test)]
    fn new_host_with_mtu_for_test(fake_phys: u64, mtu: usize) -> Self {
        let total_len = DEFAULT_HEADROOM + mtu + DEFAULT_TAILROOM;
        assert!(total_len <= DMA_PAGE_SIZE);
        NetBuf {
            dma: NetBufBacking::Host {
                page: alloc::boxed::Box::new([0u8; DMA_PAGE_SIZE]),
                fake_phys,
            },
            total_len,
            headroom: DEFAULT_HEADROOM,
            reserved_tailroom: DEFAULT_TAILROOM,
            data_offset: DEFAULT_HEADROOM,
            data_len: 0,
            tx_offload: TxOffload::None,
            rx_offload: RxOffload::None,
            sg: NetBufFragList::new(),
            zc_token: None,
            recycle_to_tx_pool: false,
            reset_count: 0,
        }
    }

    #[cfg(test)]
    pub(crate) fn reset_count(&self) -> u64 {
        self.reset_count
    }

    #[cfg(test)]
    pub(crate) fn raw_dma_bytes(&self) -> &[u8] {
        // SAFETY: `self.dma` owns `self.dma.size()` contiguous mapped bytes.
        unsafe { slice::from_raw_parts(self.dma.virt_ptr(), self.dma.size()) }
    }

    #[cfg(test)]
    pub(crate) fn dirty_all_dma_bytes(&mut self, byte: u8) {
        let size = self.dma.size();
        // SAFETY: `self.dma` owns `size` contiguous mapped bytes.
        unsafe {
            core::ptr::write_bytes(self.dma.virt_ptr_mut(), byte, size);
        }
    }

    /// Set the data length directly (for receive operations).
    ///
    /// # Arguments
    ///
    /// * `len` - New data length
    ///
    /// # Returns
    ///
    /// `true` if successful, `false` if `len` exceeds available space.
    pub fn set_len(&mut self, len: usize) -> bool {
        let max_len = self.total_len - self.data_offset;
        if len > max_len {
            return false;
        }
        self.data_len = len;
        true
    }

    /// Get an immutable slice of the buffer.
    ///
    /// # R43-4 FIX: Use assert! instead of debug_assert! for bounds checking
    /// The original debug_assert! would not run in release builds, allowing
    /// potential OOB access if the caller passes invalid offset/len.
    #[inline]
    fn buffer_slice(&self, offset: usize, len: usize) -> &[u8] {
        // Use checked arithmetic and assert! for release safety
        assert!(
            offset
                .checked_add(len)
                .map_or(false, |end| end <= self.total_len),
            "NetBuf::buffer_slice OOB: offset={}, len={}, total={}",
            offset,
            len,
            self.total_len
        );
        // SAFETY: Bounds checked by assert above
        unsafe { slice::from_raw_parts(self.dma.virt_ptr().add(offset), len) }
    }

    /// Get a mutable slice of the buffer.
    ///
    /// # R43-4 FIX: Use assert! instead of debug_assert! for bounds checking
    #[inline]
    fn buffer_slice_mut(&mut self, offset: usize, len: usize) -> &mut [u8] {
        // Use checked arithmetic and assert! for release safety
        assert!(
            offset
                .checked_add(len)
                .map_or(false, |end| end <= self.total_len),
            "NetBuf::buffer_slice_mut OOB: offset={}, len={}, total={}",
            offset,
            len,
            self.total_len
        );
        // SAFETY: Bounds checked by assert above
        unsafe { slice::from_raw_parts_mut(self.dma.virt_ptr_mut().add(offset), len) }
    }
}

// ============================================================================
// BufPool - Network Buffer Pool
// ============================================================================

/// A pool of preallocated network buffers for efficient packet handling.
///
/// `BufPool` maintains a collection of `NetBuf` instances that can be
/// allocated and freed without touching the system allocator in the
/// hot path. This is critical for network performance.
///
/// # Thread Safety
///
/// All operations are protected by a spin lock, making `BufPool` safe
/// for concurrent access from multiple contexts (e.g., interrupt handlers
/// and process context).
///
/// # Example
///
/// ```ignore
/// // Create a pool with 64 buffers
/// let pool = BufPool::new(64);
///
/// // Allocate a buffer
/// let buf = pool.alloc().expect("pool exhausted");
///
/// // Use the buffer...
///
/// // Return to pool
/// pool.free(buf);
/// ```
#[derive(Debug)]
pub struct BufPool {
    /// Available buffers.
    buffers: Mutex<Vec<NetBuf>>,
    /// RX-COMPLETION provenance set: the DMA base physical
    /// address of every buffer this pool constructed, sorted for binary
    /// search. Built once at construction and immutable afterwards — pool
    /// pages are owned for the pool's whole life (in the pool or loaned out),
    /// so membership can never go stale, and `DmaBuffer` ownership guarantees
    /// no two live `NetBuf`s share a base address. `try_free` uses this to
    /// reject foreign buffers instead of silently absorbing them (which would
    /// corrupt `in_use()` into a usize underflow).
    home: Vec<u64>,
    /// Failed `alloc()` calls that found the pool empty (exhaustion
    /// telemetry, distinct from construction shortfall).
    pool_empty_allocs: AtomicU64,
    /// MTU for buffers in this pool.
    mtu: usize,
    /// Headroom for buffers in this pool.
    headroom: usize,
    /// Tailroom for buffers in this pool.
    tailroom: usize,
    /// Total number of buffers allocated (including in-use).
    total_allocated: usize,
}

impl BufPool {
    /// Hosted test-only pool backed by heap-allocated 4 KiB pages so unit
    /// tests can exercise real `BufPool::alloc`/`free`/`try_free` and
    /// `NetBuf::reset` without bare-metal physical memory mappings.
    #[cfg(test)]
    pub(crate) fn new_host_for_test(pool_size: usize) -> Self {
        Self::new_host_with_mtu_for_test(pool_size, DEFAULT_MTU)
    }

    #[cfg(test)]
    pub(crate) fn new_host_with_mtu_for_test(pool_size: usize, mtu: usize) -> Self {
        let mut buffers = Vec::with_capacity(pool_size);
        let mut home = Vec::with_capacity(pool_size);
        for i in 0..pool_size {
            let fake_phys = 0x1000_0000u64 + (i as u64) * (DMA_PAGE_SIZE as u64);
            buffers.push(NetBuf::new_host_with_mtu_for_test(fake_phys, mtu));
            home.push(fake_phys);
        }
        home.sort_unstable();
        BufPool {
            buffers: Mutex::new(buffers),
            home,
            pool_empty_allocs: AtomicU64::new(0),
            mtu,
            headroom: DEFAULT_HEADROOM,
            tailroom: DEFAULT_TAILROOM,
            total_allocated: pool_size,
        }
    }

    /// Create a pool with default buffer layout (MTU=1500, headroom=64, tailroom=64).
    ///
    /// # Arguments
    ///
    /// * `pool_size` - Number of buffers to preallocate
    ///
    /// # Returns
    ///
    /// A new buffer pool. If memory allocation fails for some buffers,
    /// the pool will contain fewer than `pool_size` buffers.
    ///
    /// # Panics
    ///
    /// Panics if pool METADATA allocation fails (`with_layout` also returns
    /// `None` for heap OOM, which this constructor cannot distinguish from a
    /// bad layout). Fallible callers — the production RX path — must use
    /// [`Self::with_layout`] directly.
    pub fn new(pool_size: usize) -> Self {
        // Default layout (64 + 1500 + 64 = 1628) always fits in a page
        Self::with_layout(pool_size, DEFAULT_MTU, DEFAULT_HEADROOM, DEFAULT_TAILROOM)
            .expect("default buffer layout should fit in page")
    }

    /// Create a pool with custom buffer layout.
    ///
    /// # Arguments
    ///
    /// * `pool_size` - Number of buffers to preallocate
    /// * `mtu` - Maximum transmission unit for each buffer
    /// * `headroom` - Bytes to reserve for headers
    /// * `tailroom` - Bytes to reserve for trailers
    ///
    /// # Returns
    ///
    /// `None` if the layout exceeds page size OR if pool metadata (the
    /// buffer/provenance vectors — bounded, ~70 bytes per slot) cannot be
    /// allocated: metadata allocation is FALLIBLE (`try_reserve_exact`), so
    /// a heap-pressure construction attempt fails cleanly instead of
    /// panicking in the caller's context (Codex round-23 finding 2; the
    /// production caller retries on its next poll). Otherwise returns the
    /// pool, which may contain fewer DMA buffers than requested if physical
    /// memory is low.
    pub fn with_layout(
        pool_size: usize,
        mtu: usize,
        headroom: usize,
        tailroom: usize,
    ) -> Option<Self> {
        Self::with_layout_for_domain(
            pool_size,
            mtu,
            headroom,
            tailroom,
            0,
            DmaDirection::FromDevice,
        )
    }

    /// Create a pool with custom layout whose DMA pages are mapped exclusively
    /// into `domain_id` with `direction` permissions.
    pub fn with_layout_for_domain(
        pool_size: usize,
        mtu: usize,
        headroom: usize,
        tailroom: usize,
        domain_id: DomainId,
        direction: DmaDirection,
    ) -> Option<Self> {
        // Validate layout fits in a page
        // Use checked arithmetic to prevent integer overflow from
        // bypassing the DMA_PAGE_SIZE bound check below.
        let total_len = headroom.checked_add(mtu)?.checked_add(tailroom)?;
        if total_len > DMA_PAGE_SIZE {
            return None;
        }

        let mut buffers = Vec::new();
        buffers.try_reserve_exact(pool_size).ok()?;
        let mut home = Vec::new();
        home.try_reserve_exact(pool_size).ok()?;
        for _ in 0..pool_size {
            match alloc_frame_for_domain(domain_id, direction) {
                Ok(dma) => {
                    let phys = dma.phys();
                    if let Some(buf) = NetBuf::new(dma, mtu, headroom, tailroom) {
                        buffers.push(buf);
                        home.push(phys);
                    }
                }
                Err(_) => break,
            }
        }
        home.sort_unstable();
        let total_allocated = buffers.len();
        Some(BufPool {
            buffers: Mutex::new(buffers),
            home,
            pool_empty_allocs: AtomicU64::new(0),
            mtu,
            headroom,
            tailroom,
            total_allocated,
        })
    }

    /// Allocate a buffer from the pool.
    ///
    /// # Returns
    ///
    /// `Some(NetBuf)` if a buffer is available, `None` if the pool is empty
    /// (counted in [`Self::pool_empty_allocs`]).
    pub fn alloc(&self) -> Option<NetBuf> {
        let buf = self.buffers.lock().pop();
        if buf.is_none() {
            self.pool_empty_allocs.fetch_add(1, Ordering::Relaxed);
        }
        buf
    }

    /// Return a buffer to the pool.
    ///
    /// The buffer is reset before being returned to the pool.
    ///
    /// CONTRACT: the caller asserts pool origin. The driver-internal
    /// replenish failure paths satisfy this by construction (the buffer was
    /// just `alloc()`d, or came from a recycle queue that only ever holds
    /// previously-posted pool buffers). Callers that CANNOT prove origin
    /// (e.g. the RX ingress loop, which receives buffers from arbitrary
    /// registered devices) MUST use [`Self::try_free`] instead — freeing a
    /// foreign buffer here corrupts the `in_use()` ledger.
    pub fn free(&self, mut buf: NetBuf) {
        // Keep the public convenience API safe even when a caller
        // violates the provenance convention.  A foreign buffer must be
        // dropped, never inserted into this pool: inserting it would make
        // `available() > total_allocated` and underflow `in_use()`.
        if self
            .home
            .binary_search(&buf.buffer_phys_addr().as_u64())
            .is_err()
        {
            drop(buf);
            return;
        }
        buf.reset();
        self.buffers.lock().push(buf);
    }

    /// Return a buffer to the pool ONLY if this pool constructed it
    /// (provenance verified against the immutable `home` set).
    ///
    /// RX-COMPLETION: the ingress loop routes EVERY
    /// received buffer through this one call — pool-origin buffers go home
    /// (closing the fixed pool's lifecycle so it can never drain), foreign
    /// buffers (self-stocking synthetic devices) are handed back for a normal
    /// drop. This is verification, not trust: no trait flag or per-device
    /// declaration can corrupt the ledger (Codex round-21 finding 3).
    ///
    /// # Returns
    ///
    /// `Ok(())` if the buffer belonged to this pool and was returned;
    /// `Err(buf)` handing a foreign buffer back to the caller.
    pub fn try_free(&self, buf: NetBuf) -> Result<(), NetBuf> {
        let base = buf.buffer_phys_addr().as_u64();
        if self.home.binary_search(&base).is_err() {
            return Err(buf);
        }
        self.free(buf);
        Ok(())
    }

    /// Failed `alloc()` calls that found the pool empty.
    pub fn pool_empty_allocs(&self) -> u64 {
        self.pool_empty_allocs.load(Ordering::Relaxed)
    }

    /// Returns the number of buffers currently available in the pool.
    pub fn available(&self) -> usize {
        self.buffers.lock().len()
    }

    /// Returns the total number of buffers managed by this pool.
    pub fn total(&self) -> usize {
        self.total_allocated
    }

    /// Returns the number of buffers currently in use.
    pub fn in_use(&self) -> usize {
        self.total_allocated - self.available()
    }

    /// Returns the buffer layout (mtu, headroom, tailroom).
    pub fn layout(&self) -> (usize, usize, usize) {
        (self.mtu, self.headroom, self.tailroom)
    }
}

// ============================================================================
// Helper Functions
// ============================================================================

/// Allocate a DMA-mapped page for packet buffers in a specific IOMMU domain.
fn alloc_frame_for_domain(
    domain_id: DomainId,
    direction: DmaDirection,
) -> Result<DmaBuffer, DmaError> {
    alloc_dma_buffer_for_domain(domain_id, DMA_PAGE_SIZE, direction)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn netbuf_frag_list_validates_bounds_and_tracks_lengths() {
        let mut list = NetBufFragList::new();
        assert!(!list.is_nonlinear());
        assert_eq!(list.nr_frags(), 0);
        assert_eq!(list.total_len(), 0);

        // Zero-length and cross-page fragments must be rejected.
        assert!(!list.add_frag(0x1000_0000, 0, 0));
        assert!(!list.add_frag(0x1000_0000, 4000, 200));

        for i in 0..MAX_NETBUF_FRAGS {
            assert!(list.add_frag(0x2000_0000 + (i as u64) * 4096, 64, 512));
        }
        // Capacity cap enforced.
        assert!(!list.add_frag(0x3000_0000, 0, 64));
        assert!(list.is_nonlinear());
        assert_eq!(list.nr_frags(), MAX_NETBUF_FRAGS);
        assert_eq!(list.total_len(), MAX_NETBUF_FRAGS * 512);
        assert_eq!(list.frags()[0].phys_addr, 0x2000_0000);
        assert_eq!(list.frags()[0].offset, 64);
        assert_eq!(list.frags()[0].len, 512);

        list.clear();
        assert!(!list.is_nonlinear());
        assert_eq!(list.nr_frags(), 0);
        assert_eq!(list.total_len(), 0);

        let tok = ZeroCopyToken {
            socket_id: 42,
            notify_id: 7,
            copied: true,
        };
        assert_eq!(tok.socket_id, 42);
        assert_eq!(tok.notify_id, 7);
        assert!(tok.copied);
    }

    #[test]
    fn audit_459_tx_dma_pool_push_pop_cap_and_netbuf_drop_scrub() {
        use alloc::sync::Arc;
        use core::sync::atomic::AtomicUsize;

        let _serial = HOST_TX_DMA_POOL_TEST_LOCK.lock();
        struct DrainHostPool;
        impl Drop for DrainHostPool {
            fn drop(&mut self) {
                let mut pool = HOST_TX_DMA_POOL.lock();
                while pool.pop().is_some() {}
            }
        }
        {
            let mut pool = HOST_TX_DMA_POOL.lock();
            while pool.pop().is_some() {}
        }
        let _drain = DrainHostPool;

        // 1) Direct TxDmaPool push/pop, undersized rejection, and cap-64 overflow drop.
        struct TrackedPage {
            id: usize,
            drops: Arc<AtomicUsize>,
        }
        impl Drop for TrackedPage {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Ordering::AcqRel);
            }
        }

        let drops = Arc::new(AtomicUsize::new(0));
        let mut pool: TxDmaPool<TrackedPage> = TxDmaPool::new();
        assert!(pool.pop().is_none());

        // Undersized page (< DMA_PAGE_SIZE) is rejected and dropped by caller.
        let small = TrackedPage {
            id: 999,
            drops: Arc::clone(&drops),
        };
        let err_small = pool
            .push_with_size(small, DMA_PAGE_SIZE - 1)
            .err()
            .expect("undersized page must be rejected");
        assert_eq!(err_small.id, 999);
        drop(err_small);
        assert_eq!(drops.load(Ordering::Acquire), 1);
        assert_eq!(pool.len, 0);

        // Fill pool to exact cap (64).
        for id in 0..TX_DMA_POOL_CAP {
            let page = TrackedPage {
                id,
                drops: Arc::clone(&drops),
            };
            assert!(pool.push_with_size(page, DMA_PAGE_SIZE).is_ok());
        }
        assert_eq!(pool.len, TX_DMA_POOL_CAP);
        assert_eq!(drops.load(Ordering::Acquire), 1);

        // 65th push overflows and returns Err(item), which drops cleanly.
        let overflow = TrackedPage {
            id: TX_DMA_POOL_CAP,
            drops: Arc::clone(&drops),
        };
        let returned = pool
            .push_with_size(overflow, DMA_PAGE_SIZE)
            .err()
            .expect("65th push must overflow cap 64");
        assert_eq!(returned.id, TX_DMA_POOL_CAP);
        drop(returned);
        assert_eq!(drops.load(Ordering::Acquire), 2);
        assert_eq!(pool.len, TX_DMA_POOL_CAP);

        // LIFO pop drains all 64 slots back to empty.
        for expected_id in (0..TX_DMA_POOL_CAP).rev() {
            let popped = pool.pop().expect("pooled slot");
            assert_eq!(popped.id, expected_id);
        }
        assert!(pool.pop().is_none());
        assert_eq!(pool.len, 0);
        assert_eq!(drops.load(Ordering::Acquire), 2 + TX_DMA_POOL_CAP);

        // 2) NetBuf::drop volatile-scrubs the full 4 KiB page before recycling
        //    to pool, leaves non-pooled NetBufs unrecycled, and caps at 64.
        let mut non_pooled = NetBuf::new_host_for_test(0x4590_0000);
        non_pooled.push_tail(32).unwrap().fill(0xEE);
        drop(non_pooled);
        assert_eq!(HOST_TX_DMA_POOL.lock().len, 0);

        let mut pooled = NetBuf::new_host_for_test(0x4590_1000);
        pooled.recycle_to_tx_pool = true;
        if let NetBufBacking::Host { ref mut page, .. } = pooled.dma {
            page.fill(0xA5);
        }
        let written_offset = pooled.data_offset;
        let written = pooled.push_tail(128).expect("push 128 bytes");
        written.fill(0x5A);
        drop(pooled);

        let (recycled_page, recycled_phys) = HOST_TX_DMA_POOL
            .lock()
            .pop()
            .expect("pooled NetBuf must recycle page to pool on drop");
        assert_eq!(recycled_phys, 0x4590_1000);
        assert!(
            recycled_page[written_offset..written_offset + 128]
                .iter()
                .all(|&b| b == 0),
            "NetBuf::drop must zero-scrub written region before recycling"
        );
        assert!(
            recycled_page[..written_offset].iter().all(|&b| b == 0),
            "headroom (incl. VirtioNetHdr) must be zero-scrubbed before cross-tenant reuse"
        );
        assert!(
            recycled_page[written_offset + 128..]
                .iter()
                .all(|&b| b == 0),
            "tailroom must be zero-scrubbed before cross-tenant reuse"
        );
        drop(recycled_page);

        // Dropping 65 pooled NetBufs caps the pool at 64 and drops the overflow page.
        for i in 0..(TX_DMA_POOL_CAP + 1) {
            let mut b = NetBuf::new_host_for_test(0x4591_0000 + (i as u64) * 4096);
            b.recycle_to_tx_pool = true;
            b.push_tail(64).unwrap().fill(0x77);
            drop(b);
        }
        {
            let mut host_pool = HOST_TX_DMA_POOL.lock();
            assert_eq!(host_pool.len, TX_DMA_POOL_CAP);
            let mut count = 0usize;
            while let Some((page, phys)) = host_pool.pop() {
                assert!(
                    phys < 0x4591_0000 + (TX_DMA_POOL_CAP as u64) * 4096,
                    "65th buffer must have been dropped on overflow, not retained"
                );
                assert!(page[DEFAULT_HEADROOM..DEFAULT_HEADROOM + 64]
                    .iter()
                    .all(|&b| b == 0));
                count += 1;
            }
            assert_eq!(count, TX_DMA_POOL_CAP);
        }
    }
}
