//! Kernel Audio Subsystem: Intel AC97 / Intel HDA / VirtIO-sound PCI Probe & PCM Core.
//!
//! Exposes a bounded PCM playback ring, format/rate/channel negotiation, mixer
//! volume state, and PCI hardware discovery for:
//! - Intel 82801AA AC97 (`0x8086:0x2415`, QEMU `-device AC97`)
//! - Intel HD Audio (`class 0x040300`, QEMU `-device intel-hda`)
//! - VirtIO-sound (`0x1AF4:0x1059`, QEMU `-device virtio-sound-pci`)
//!
//! Exposed to userspace via `/dev/dsp` (OSS) and `/dev/snd/{controlC0,pcmC0D0p}` (ALSA).

use alloc::collections::VecDeque;
use alloc::format;
use spin::Mutex;

/// Intel 82801AA AC97 Audio Controller PCI vendor/device IDs.
pub const AC97_PCI_VENDOR: u16 = 0x8086;
pub const AC97_PCI_DEVICE: u16 = 0x2415;
/// VirtIO-sound 1.2 PCI vendor/device IDs (`VIRTIO_ID_SOUND = 25`).
pub const VIRTIO_SND_PCI_VENDOR: u16 = 0x1AF4;
pub const VIRTIO_SND_PCI_DEVICE: u16 = 0x1059;
/// Intel High Definition Audio PCI class (`class=0x04, subclass=0x03, prog_if=0x00`).
pub const PCI_CLASS_HDA: u32 = 0x040300;

/// Supported PCM sample formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PcmFormat {
    U8,
    S16Le,
    S32Le,
}

impl PcmFormat {
    pub const fn bytes_per_sample(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::S16Le => 2,
            Self::S32Le => 4,
        }
    }

    /// OSS `AFMT_*` encoding.
    pub const fn oss_fmt(self) -> i32 {
        match self {
            Self::U8 => 0x0000_0008,    // AFMT_U8
            Self::S16Le => 0x0000_0010, // AFMT_S16_LE
            Self::S32Le => 0x0000_1000, // AFMT_S32_LE
        }
    }

    pub const fn from_oss_fmt(v: i32) -> Option<Self> {
        match v {
            0x0000_0008 => Some(Self::U8),
            0x0000_0010 => Some(Self::S16Le),
            0x0000_1000 => Some(Self::S32Le),
            _ => None,
        }
    }
}

/// Detected audio hardware backend type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioBackendKind {
    SoftwareNull,
    IntelAc97 {
        bus: u8,
        device: u8,
        function: u8,
        nam_iobase: u16,
        nabm_iobase: u16,
    },
    IntelHda {
        bus: u8,
        device: u8,
        function: u8,
    },
    VirtioSound {
        bus: u8,
        device: u8,
        function: u8,
    },
}

impl AudioBackendKind {
    pub const fn driver_name(self) -> &'static str {
        match self {
            Self::SoftwareNull => "nilix-snd-dummy",
            Self::IntelAc97 { .. } => "snd_intel8x0",
            Self::IntelHda { .. } => "snd_hda_intel",
            Self::VirtioSound { .. } => "virtio_snd",
        }
    }
}

/// Bounded PCM audio playback engine.
pub struct AudioDeviceState {
    pub backend: AudioBackendKind,
    pub sample_rate: u32,
    pub channels: u32,
    pub format: PcmFormat,
    pub volume_pct: u8,
    pub prepared: bool,
    pub frames_written: u64,
    pub bytes_written: u64,
    playback_owner: Option<u64>,
    ring: VecDeque<u8>,
}

impl AudioDeviceState {
    /// Maximum buffered PCM bytes (64 KiB, ~370 ms at 44.1 kHz S16_LE stereo).
    pub const MAX_RING_BYTES: usize = 64 * 1024;
    pub const FRAG_SIZE: usize = 4096;

    pub const fn new() -> Self {
        Self {
            backend: AudioBackendKind::SoftwareNull,
            sample_rate: 44_100,
            channels: 2,
            format: PcmFormat::S16Le,
            volume_pct: 80,
            prepared: true,
            frames_written: 0,
            bytes_written: 0,
            playback_owner: None,
            ring: VecDeque::new(),
        }
    }

    /// Acquire exclusive ownership of the single hardware playback stream for `owner_id`.
    /// Returns `false` (`EBUSY`) if another open audio handle currently owns the stream.
    pub fn try_acquire_playback_owner(&mut self, owner_id: u64) -> bool {
        if self.playback_owner.is_none() || self.playback_owner == Some(owner_id) {
            self.playback_owner = Some(owner_id);
            true
        } else {
            false
        }
    }

    /// Return `true` iff `owner_id` holds exclusive playback stream ownership.
    pub fn is_playback_owner(&self, owner_id: u64) -> bool {
        self.playback_owner == Some(owner_id)
    }

    /// Release exclusive playback stream ownership when `owner_id`'s open description closes,
    /// resetting hardware/ring stream state and default format so the next opener never plays
    /// leftover partial DMA samples from the previous client at a mismatched rate.
    pub fn release_playback_owner(&mut self, owner_id: u64) {
        if self.playback_owner == Some(owner_id) {
            let _ = self.reset();
            self.sample_rate = 44_100;
            self.channels = 2;
            self.format = PcmFormat::S16Le;
            self.prepared = true;
            self.playback_owner = None;
        }
    }

    pub const fn frame_bytes(&self) -> usize {
        self.format.bytes_per_sample() * (self.channels as usize)
    }

    pub fn set_rate(&mut self, rate: u32) -> Result<u32, ()> {
        if !(8_000..=192_000).contains(&rate) {
            return Err(());
        }
        // Intel AC97 hardware DAC caps playback at 48 kHz; return the actual
        // negotiated rate so OSS/ALSA callers (`SNDCTL_DSP_SPEED`) never
        // assume a higher sample rate than the hardware plays.
        let negotiated = match self.backend {
            AudioBackendKind::IntelAc97 { .. } => rate.min(48_000),
            AudioBackendKind::SoftwareNull
            | AudioBackendKind::IntelHda { .. }
            | AudioBackendKind::VirtioSound { .. } => rate,
        };
        self.sample_rate = negotiated;
        Ok(negotiated)
    }

    pub fn set_channels(&mut self, channels: u32) -> Result<u32, ()> {
        if !(1..=2).contains(&channels) {
            return Err(());
        }
        self.channels = channels;
        Ok(channels)
    }

    pub fn set_format(&mut self, fmt: PcmFormat) {
        self.format = fmt;
    }

    /// Write raw PCM audio bytes into the playback ring (evicting oldest samples if full
    /// so non-blocking writers make forward progress cleanly when no hardware IRQ drains).
    pub fn write_pcm(&mut self, data: &[u8]) -> usize {
        if data.is_empty() {
            return 0;
        }
        let sample_rate = self.sample_rate;
        let channels = self.channels;
        let fmt = self.format;
        let dma_hook = *AUDIO_DMA_HOOK.lock();
        let accepted = if let Some(hook) = dma_hook {
            hook(data, sample_rate, channels as u16, fmt).min(data.len())
        } else {
            data.len()
        };
        if accepted == 0 {
            return 0;
        }
        let written = &data[..accepted];
        let max_cap = Self::MAX_RING_BYTES;
        let to_store = if written.len() > max_cap {
            &written[written.len() - max_cap..]
        } else {
            written
        };
        let overflow = self
            .ring
            .len()
            .saturating_add(to_store.len())
            .saturating_sub(max_cap);
        if overflow > 0 {
            let to_drop = overflow.min(self.ring.len());
            self.ring.drain(..to_drop);
        }
        if self.ring.try_reserve(to_store.len()).is_ok() {
            self.ring.extend(to_store.iter().copied());
        }
        self.bytes_written = self.bytes_written.saturating_add(accepted as u64);
        let fb = self.frame_bytes().max(1);
        self.frames_written = self.frames_written.saturating_add((accepted / fb) as u64);
        accepted
    }

    /// Drain/clear buffered samples (`SNDCTL_DSP_RESET` / `SNDRV_PCM_IOCTL_DROP`).
    /// Returns `Err(())` if the underlying hardware audio controller failed to confirm reset.
    pub fn reset(&mut self) -> Result<(), ()> {
        let reset_hook = *AUDIO_RESET_HOOK.lock();
        if let Some(hook) = reset_hook {
            if !hook() {
                self.prepared = false;
                return Err(());
            }
        }
        self.ring.clear();
        self.prepared = true;
        Ok(())
    }

    /// Available space in bytes for OSS `SNDCTL_DSP_GETOSPACE`.
    /// When a live hardware DMA hook is active, queries real hardware descriptor
    /// headroom; for the software null/history backend (which accepts writes
    /// continuously without stalling), always reports full writable capacity.
    pub fn free_bytes(&self) -> usize {
        let free_hook = *AUDIO_FREE_BYTES_HOOK.lock();
        if let Some(hook) = free_hook {
            return hook(self.channels as u16, self.format).min(Self::MAX_RING_BYTES);
        }
        Self::MAX_RING_BYTES
    }

    /// Currently buffered PCM bytes (useful for diagnostics & tests).
    pub fn buffered_bytes(&self) -> usize {
        self.ring.len()
    }
}

impl Default for AudioDeviceState {
    fn default() -> Self {
        Self::new()
    }
}

/// Outcome of draining queued audio samples through the hardware DMA engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioDrainResult {
    /// All buffered samples (including any partial slot) have been played by hardware.
    Drained,
    /// Waiting for hardware drain was interrupted by a deliverable signal (`EINTR`).
    Interrupted,
    /// Hardware DMA engine failed to drain queued samples within the safety timeout (`EIO`).
    TimedOut,
}

/// Optional hardware DMA playback hook (e.g. Intel AC97 BDL DMA) registered by the kernel.
pub type AudioDmaHook = fn(pcm: &[u8], sample_rate: u32, channels: u16, format: PcmFormat) -> usize;
/// Optional hardware DMA free-space query hook (e.g. Intel AC97 free BDL bytes
/// converted into the caller's configured PCM format/channels) for `SNDCTL_DSP_GETOSPACE`.
pub type AudioFreeBytesHook = fn(channels: u16, format: PcmFormat) -> usize;
/// Optional hardware DMA drain hook invoked by OSS `SNDCTL_DSP_SYNC` and ALSA `SNDRV_PCM_IOCTL_DRAIN`.
pub type AudioDrainHook = fn() -> AudioDrainResult;
/// Optional hardware DMA reset/drop hook invoked by OSS `SNDCTL_DSP_RESET` and ALSA `DROP`/`RESET`.
/// Returns `true` only once the hardware controller confirms reset completion.
pub type AudioResetHook = fn() -> bool;

static AUDIO_DMA_HOOK: Mutex<Option<AudioDmaHook>> = Mutex::new(None);
static AUDIO_FREE_BYTES_HOOK: Mutex<Option<AudioFreeBytesHook>> = Mutex::new(None);
static AUDIO_DRAIN_HOOK: Mutex<Option<AudioDrainHook>> = Mutex::new(None);
static AUDIO_RESET_HOOK: Mutex<Option<AudioResetHook>> = Mutex::new(None);

/// Register the hardware audio DMA playback hook.
pub fn register_audio_dma_hook(hook: AudioDmaHook) {
    *AUDIO_DMA_HOOK.lock() = Some(hook);
}

/// Register the hardware audio DMA free-space callback queried by `AudioDeviceState::free_bytes()`.
pub fn register_audio_free_bytes_hook(hook: AudioFreeBytesHook) {
    *AUDIO_FREE_BYTES_HOOK.lock() = Some(hook);
}

/// Register the hardware audio DMA drain callback for `SNDCTL_DSP_SYNC` and `SNDRV_PCM_IOCTL_DRAIN`.
pub fn register_audio_drain_hook(hook: AudioDrainHook) {
    *AUDIO_DRAIN_HOOK.lock() = Some(hook);
}

/// Register the hardware audio DMA reset/drop callback for `SNDCTL_DSP_RESET` and ALSA `DROP`/`RESET`.
pub fn register_audio_reset_hook(hook: AudioResetHook) {
    *AUDIO_RESET_HOOK.lock() = Some(hook);
}

/// Flush any buffered partial DMA slot and wait until the audio hardware finishes playback.
/// Runs without holding `GLOBAL_AUDIO` so concurrent queries cannot deadlock.
pub fn drain_audio_hardware() -> AudioDrainResult {
    let hook = *AUDIO_DRAIN_HOOK.lock();
    if let Some(f) = hook {
        f()
    } else {
        AudioDrainResult::Drained
    }
}

/// Return the currently discovered audio backend kind.
pub fn audio_backend() -> AudioBackendKind {
    GLOBAL_AUDIO.lock().backend
}

/// Global audio device state backing `/dev/dsp` and `/dev/snd/*`.
pub static GLOBAL_AUDIO: Mutex<AudioDeviceState> = Mutex::new(AudioDeviceState::new());

static AUDIO_DRIVER_IDS: [crate::bus::DriverIdTable; 3] = [
    crate::bus::DriverIdTable {
        bus: crate::bus::BusType::Pci,
        vendor_id: VIRTIO_SND_PCI_VENDOR,
        product_id: VIRTIO_SND_PCI_DEVICE,
        class_code: 0,
    },
    crate::bus::DriverIdTable {
        bus: crate::bus::BusType::Pci,
        vendor_id: AC97_PCI_VENDOR,
        product_id: AC97_PCI_DEVICE,
        class_code: 0,
    },
    crate::bus::DriverIdTable {
        bus: crate::bus::BusType::Pci,
        vendor_id: crate::bus::DriverIdTable::ANY_ID,
        product_id: crate::bus::DriverIdTable::ANY_ID,
        class_code: PCI_CLASS_HDA,
    },
];

/// Perform basic AC97 cold-reset & master/PCM unmute when I/O BARs are active.
#[cfg(target_os = "none")]
unsafe fn init_ac97_hardware(nam_iobase: u16, nabm_iobase: u16) {
    use x86_64::instructions::port::Port;
    if nam_iobase == 0 || nabm_iobase == 0 {
        return;
    }
    // Global Control register (NABM + 0x2C): bit 1 = Cold Reset (deassert reset).
    let mut glob_cnt = Port::<u32>::new(nabm_iobase.wrapping_add(0x2C));
    let cur = glob_cnt.read();
    glob_cnt.write(cur | 0x02);
    // NAM Reset register (NAM + 0x00)
    Port::<u16>::new(nam_iobase).write(0x0001);
    // Unmute Master Volume (NAM + 0x02) and PCM Out Volume (NAM + 0x18): 0 dB attenuation.
    Port::<u16>::new(nam_iobase.wrapping_add(0x02)).write(0x0000);
    Port::<u16>::new(nam_iobase.wrapping_add(0x18)).write(0x0808);
}

/// Probe PCI for VirtIO-sound, Intel AC97, or Intel HDA controllers and initialize `GLOBAL_AUDIO`.
pub fn init_audio_subsystem() -> AudioBackendKind {
    let found = crate::bus::pci_scan_matching(|d| {
        (d.vendor_id == VIRTIO_SND_PCI_VENDOR && d.device_id == VIRTIO_SND_PCI_DEVICE)
            || (d.vendor_id == AC97_PCI_VENDOR && d.device_id == AC97_PCI_DEVICE)
            || d.class_code == PCI_CLASS_HDA
    });

    let backend = if let Some(dev) = found.first() {
        if dev.vendor_id == VIRTIO_SND_PCI_VENDOR && dev.device_id == VIRTIO_SND_PCI_DEVICE {
            AudioBackendKind::VirtioSound {
                bus: dev.bus,
                device: dev.device,
                function: dev.function,
            }
        } else if dev.vendor_id == AC97_PCI_VENDOR && dev.device_id == AC97_PCI_DEVICE {
            // AC97 NAM (BAR0) and NABM (BAR1) must be I/O-space BARs (bit 0 == 1)
            // with non-zero 16-bit I/O port bases; fail closed to SoftwareNull if
            // firmware/device advertised MMIO BARs or invalid port ranges.
            let bar0_io = (dev.bar0 & 0x1) == 1 && (dev.bar0 & !0x3) <= u16::MAX as u32;
            let bar1_io = (dev.bar1 & 0x1) == 1 && (dev.bar1 & !0x3) <= u16::MAX as u32;
            let nam = if bar0_io { (dev.bar0 & !0x3) as u16 } else { 0 };
            let nabm = if bar1_io { (dev.bar1 & !0x3) as u16 } else { 0 };
            if nam != 0 && nabm != 0 {
                #[cfg(target_os = "none")]
                unsafe {
                    init_ac97_hardware(nam, nabm);
                }
                AudioBackendKind::IntelAc97 {
                    bus: dev.bus,
                    device: dev.device,
                    function: dev.function,
                    nam_iobase: nam,
                    nabm_iobase: nabm,
                }
            } else {
                AudioBackendKind::SoftwareNull
            }
        } else {
            AudioBackendKind::IntelHda {
                bus: dev.bus,
                device: dev.device,
                function: dev.function,
            }
        }
    } else {
        AudioBackendKind::SoftwareNull
    };

    GLOBAL_AUDIO.lock().backend = backend;

    let mut bus = crate::bus::GLOBAL_BUS_REGISTRY.lock();
    bus.register_driver(crate::bus::DriverDescriptor {
        name: backend.driver_name(),
        id_table: &AUDIO_DRIVER_IDS,
    });
    if let Some(dev) = found.first() {
        let devpath = format!(
            "/devices/pci0000:{:02x}/{:02x}:{:02x}.{}",
            dev.bus, dev.bus, dev.device, dev.function
        );
        bus.register_device(
            crate::bus::BusType::Pci,
            dev.vendor_id,
            dev.device_id,
            dev.class_code,
            &devpath,
        );
    }

    backend
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_pcm_ring_format_negotiation_and_reset() {
        let mut dev = AudioDeviceState::new();
        assert_eq!(dev.set_rate(48_000), Ok(48_000));
        assert!(dev.set_rate(100).is_err());
        assert_eq!(dev.set_channels(2), Ok(2));
        assert!(dev.set_channels(9).is_err());
        dev.set_format(PcmFormat::S16Le);
        assert_eq!(dev.frame_bytes(), 4);

        let samples = [0x12u8; 4096];
        assert_eq!(dev.write_pcm(&samples), 4096);
        assert_eq!(dev.frames_written, 1024);
        assert_eq!(dev.buffered_bytes(), 4096);
        assert_eq!(dev.free_bytes(), AudioDeviceState::MAX_RING_BYTES);

        dev.reset().expect("software audio reset");
        assert_eq!(dev.buffered_bytes(), 0);
    }
}
