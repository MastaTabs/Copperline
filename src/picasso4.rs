// SPDX-License-Identifier: GPL-3.0-or-later

//! Village Tronic Picasso IV RTG boards (Zorro II and Zorro III).
//!
//! Picasso IV reuses the CL-GD5446 core
//! ([`crate::picasso2::CirrusGd5426`]'s `Gd5446` model) under the same
//! Village Tronic manufacturer ID Picasso II/II+ use (2167), with its own
//! product numbers:
//!
//! - The Zorro II board chains two identities, like Picasso II and
//!   Graffity: a 128 KB register/flash-ROM aperture (product 23) and a
//!   2-4 MB linear VRAM aperture (product 24).
//! - The Zorro III board is a single 32 MB autoconfig window (product 24)
//!   with the register/flash aperture at its base and VRAM at `+0x800000`.
//!
//! Unlike every other RTG board Copperline fits, the real Picasso IV has no
//! freely redistributable boot ROM to bundle: its 128 KB flash image is
//! Village Tronic firmware, so `[rtg] picasso4_rom` names a file the user
//! supplies (see [](guide/configuration)). [`load_rom`] reads it, and
//! [`Picasso4Z2::new`]/[`Picasso4Z3::new`] serve two pieces of it from the
//! register aperture, both through the same chip-level encoding
//! ([`Picasso4Regs::doubled_byte`]): the DiagArea boot code (file bytes
//! `256..4096`, at window offset `0x0200`) that gets Picasso96's
//! `PicassoIV.card` running, and the "main flash" region (file bytes
//! `16384..65536`, at window offset `0x8000`) read-only. The board's own
//! firmware reads a size field from the start of that main flash region --
//! at the same doubled stride -- to decide whether to proceed at all, so
//! this is load-bearing: serving it densely (an earlier version of this
//! model did) corrupts that field and the init silently aborts.
//!
//! ## Known simplifications
//!
//! This model comes from reading another emulator's (amiberry's) source
//! and from reading the board's own init code once copied into guest RAM,
//! rather than the real board's technical reference manual, and stops well
//! short of replicating it bit-for-bit:
//!
//! - A PCI configuration-space shim some driver versions probe, an onboard
//!   I2C DDC register, and byte-swapped MMIO passthrough to the CL-GD5446
//!   core are not modelled at all.
//! - Guest-driven flash *programming* (erase/write) is not modelled: the
//!   loaded ROM is read-only here. The `BANK_FLASHBANK` bit is honoured
//!   only as an alternate file-byte offset into the loaded image; its real
//!   stride is not confirmed.
//! - The monitor-switch decision is exactly the `flifi` register's bit 0,
//!   reset to native pass-through like real hardware does. It omits the
//!   real board's extra CL-GD5446 CR51 gate (falls back to RTG when the
//!   video-capture/overlay block isn't configured) and its debounce over
//!   several VSYNCs; porting the CR51 gate was tried and reverted; see
//!   [`Picasso4Regs::rtg_active`].
//!
//! The CL-GD5446 register file (ordinary VGA ports, decoded directly like
//! [`crate::graffity`] already does) is modelled faithfully. So is the
//! DiagArea boot code's placement, including the real board's flash chip
//! quirk: its data lines reach only every other CPU byte lane, so a loaded
//! file byte lands at *twice* its file-relative offset and the CPU address
//! in between reads open bus (`src/picasso4.rs`'s `rom_byte`).

use crate::picasso2::CirrusGd5426;
use crate::zorro::DEVICE_WINDOW_SHIFT;
use crate::zorro_device::{DeviceHost, ZorroDevice};
use anyhow::{bail, Result};
use std::path::Path;

const WINDOW_MASK: u32 = (1 << DEVICE_WINDOW_SHIFT) - 1;
const WINDOW_REGS: u32 = 0;
const WINDOW_VRAM: u32 = 1;

/// The real board's flash chip size, and the size `[rtg] picasso4_rom`
/// must be.
pub const ROM_SIZE: usize = 0x2_0000;
/// File offset `loadp4rom` reads the DiagArea boot code from.
const DIAG_SRC_OFFSET: usize = 256;
/// Register-window offset the DiagArea boot code is served from -- the
/// board's `diag_vec`.
const DIAG_DST_OFFSET: usize = 0x0200;
const DIAG_LEN: usize = 4096 - DIAG_SRC_OFFSET;
/// File offset `loadp4rom` reads the "main flash" region from.
const FLASH_SRC_OFFSET: usize = 16384;
/// Register-window offset the main flash region is served from.
const FLASH_DST_OFFSET: usize = 0x8000;
/// `GFXBOARD_AUTOCONFIG_SIZE - 32768` (`PICASSOIV_MAX_FLASH`): the register
/// window's budget for the main flash region, in CPU-visible bytes. Real
/// bytes there land at twice their file-relative offset (see
/// [`Picasso4Regs::doubled_byte`]), same as the DiagArea -- it is the same
/// physical flash chip -- so this budget holds half as many real bytes.
const FLASH_WINDOW_LEN: usize = ROM_SIZE - FLASH_DST_OFFSET;
const FLASH_LEN: usize = FLASH_WINDOW_LEN / 2;
/// Bank-switch register bits, at register-window offset 0.
const BANK_UNMAPFLASH: u8 = 0x02;
const BANK_FLASHBANK: u8 = 0x80;
/// The alternate file-byte offset `BANK_FLASHBANK` selects into the loaded
/// image's main flash region.
const FLASH_BANK_STRIDE: usize = 0x1_0000;
/// Monitor-switch register offset, live only while `BANK_UNMAPFLASH` is set.
const FLIFI_OFFSET: u32 = 0x0404;
/// Real VGA I/O port range the CL-GD5446 core answers, live only while
/// `BANK_UNMAPFLASH` is set.
const VGA_PORT_RANGE: std::ops::RangeInclusive<u16> = 0x3b0..=0x3df;

fn open_bus(size: usize) -> u32 {
    match size {
        1 => 0xff,
        2 => 0xffff,
        4 => 0xffff_ffff,
        _ => 0,
    }
}

/// Read Picasso IV's `[rtg] picasso4_rom`: a 128K flash image dump.
pub fn load_rom(path: &Path) -> Result<Vec<u8>> {
    let rom = std::fs::read(path)
        .map_err(|e| anyhow::anyhow!("reading Picasso IV ROM {}: {e}", path.display()))?;
    if rom.len() != ROM_SIZE {
        bail!(
            "Picasso IV ROM {} is {} bytes; expected exactly {} (128K)",
            path.display(),
            rom.len(),
            ROM_SIZE
        );
    }
    Ok(rom)
}

/// The register/flash-ROM aperture logic shared by the Zorro II and Zorro
/// III boards: the CL-GD5446 core, the loaded flash image, and the
/// bank-switch/monitor-switch registers deciding which of the two the
/// aperture currently serves.
#[derive(serde::Serialize, serde::Deserialize)]
struct Picasso4Regs {
    chip: CirrusGd5426,
    #[serde(with = "crate::bytes_serde")]
    rom: Vec<u8>,
    bank: u8,
    flifi: u8,
}

impl Picasso4Regs {
    fn new(rom: Vec<u8>, vram_bytes: usize) -> Self {
        Self {
            chip: CirrusGd5426::new_gd5446(vram_bytes),
            rom,
            bank: 0,
            flifi: 1,
        }
    }

    fn reset(&mut self) {
        self.chip.reset();
        self.bank = 0;
        // Real hardware (confirmed against amiberry's `gfxboard.cpp`, which
        // resets its own `picassoiv_flifi` to 1) comes up pass-through: the
        // flicker-fixer defaults to showing the Amiga's own picture until a
        // driver explicitly asks for the VGA/RTG side, not the other way
        // round. Resetting to 0 here (an earlier version of this model
        // did) meant any CRTC programming at all -- including a board's own
        // DiagArea diagnostics, which touch the CRTC long before any real
        // driver loads -- made the board appear to switch itself to RTG
        // with nobody having asked it to.
        self.flifi = 1;
    }

    /// The `flifi` register's bit 0, electrically: clear selects the VGA
    /// (RTG) output, set selects native Amiga pass-through. Real hardware
    /// (per amiberry's `gfxboard.cpp`, `picassoiv_checkswitch`) also gates
    /// pass-through on the Cirrus chip's video-overlay/capture block being
    /// configured (CRTC index 0x51 bit 3) -- without it there is nothing
    /// for the flicker-fixer to pass through, so real hardware falls back
    /// to its own framebuffer regardless of `flifi` -- and debounces the
    /// switch over several VSYNCs so a momentary register write mid-probe
    /// cannot flicker the display. Neither is reproduced here: porting just
    /// the capture-block gate was tried and measurably backfired, since
    /// nothing in this model's boot path yet drives that register to a
    /// configured state, so the fallback it is meant to be a *temporary*
    /// detour through just stayed latched for the rest of the session --
    /// the same class of bug as the one `flifi`'s own default below fixes.
    /// `flifi` alone is enough to track real hardware for every case
    /// exercised so far.
    fn rtg_active(&self) -> bool {
        self.flifi & 1 == 0 && self.chip.video_valid()
    }

    /// This flash chip's data lines reach only every other byte lane the
    /// CPU can address: a real byte lands at twice its file-relative
    /// offset, and the CPU address in between reads open bus. This applies
    /// uniformly across the whole register/flash-ROM aperture -- the
    /// DiagArea boot code and the "main flash" region are the same
    /// physical chip -- and the board's own firmware depends on it: its
    /// DiagArea init code reads a size field from the main flash region at
    /// this same stride to decide whether to proceed, so serving that
    /// region densely (as an earlier version of this model did) corrupts
    /// the value it reads and makes the init abort.
    fn doubled_byte(&self, rel: usize, src_offset: usize, len: usize) -> Option<u8> {
        if rel >= len * 2 || !rel.is_multiple_of(2) {
            return None;
        }
        self.rom.get(src_offset + rel / 2).copied()
    }

    fn rom_byte(&self, off: u32) -> Option<u8> {
        let off = off as usize;
        if (DIAG_DST_OFFSET..DIAG_DST_OFFSET + DIAG_LEN * 2).contains(&off) {
            return self.doubled_byte(off - DIAG_DST_OFFSET, DIAG_SRC_OFFSET, DIAG_LEN);
        }
        if (FLASH_DST_OFFSET..FLASH_DST_OFFSET + FLASH_LEN * 2).contains(&off) {
            let bank = if self.bank & BANK_FLASHBANK != 0 {
                FLASH_BANK_STRIDE
            } else {
                0
            };
            return self.doubled_byte(off - FLASH_DST_OFFSET, FLASH_SRC_OFFSET + bank, FLASH_LEN);
        }
        None
    }

    fn read_reg_byte(&mut self, off: u32) -> u8 {
        if off == 0 {
            return self.bank;
        }
        if self.bank & BANK_UNMAPFLASH != 0 {
            if off == FLIFI_OFFSET {
                return self.flifi;
            }
            let port = off as u16;
            return if VGA_PORT_RANGE.contains(&port) {
                self.chip.io_read(port)
            } else {
                0xff
            };
        }
        self.rom_byte(off).unwrap_or(0xff)
    }

    fn write_reg_byte(&mut self, off: u32, value: u8) {
        if off == 0 {
            self.bank = value;
            return;
        }
        if self.bank & BANK_UNMAPFLASH != 0 {
            if off == FLIFI_OFFSET {
                self.flifi = value;
                return;
            }
            let port = off as u16;
            if VGA_PORT_RANGE.contains(&port) {
                self.chip.io_write(port, value);
            }
        }
        // Flash is modelled read-only: no guest-driven programming.
    }

    fn read_window(&mut self, off: u32, size: usize) -> u32 {
        let mut value = 0;
        for i in 0..size {
            value = (value << 8) | u32::from(self.read_reg_byte(off + i as u32));
        }
        value
    }

    fn write_window(&mut self, off: u32, size: usize, value: u32) {
        for i in 0..size {
            let byte = (value >> (8 * (size - 1 - i))) as u8;
            self.write_reg_byte(off + i as u32, byte);
        }
    }
}

/// Picasso IV [Zorro II]: VRAM aperture (product 24, window 1) chained to
/// the register/flash-ROM aperture (product 23, window 0).
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Picasso4Z2 {
    #[serde(skip)]
    scanout_sampled: bool,
    regs: Picasso4Regs,
}

impl Picasso4Z2 {
    pub fn new(rom: Vec<u8>, vram_bytes: usize) -> Result<Self> {
        if rom.len() != ROM_SIZE {
            bail!(
                "Picasso IV ROM is {} bytes; expected exactly {} (128K)",
                rom.len(),
                ROM_SIZE
            );
        }
        Ok(Self {
            scanout_sampled: false,
            regs: Picasso4Regs::new(rom, vram_bytes),
        })
    }

    pub(crate) fn take_scanout_dirty(&mut self) -> bool {
        !std::mem::replace(&mut self.scanout_sampled, true)
    }

    pub fn rtg_active(&self) -> bool {
        self.regs.rtg_active()
    }

    pub fn rtg_frame(&self, out: &mut Vec<u32>) -> Option<(u32, u32)> {
        self.regs
            .rtg_active()
            .then(|| self.regs.chip.compose_frame(out))
            .flatten()
    }
}

impl ZorroDevice for Picasso4Z2 {
    fn read(&mut self, tagged_off: u32, size: usize, _host: &mut DeviceHost) -> u32 {
        let window = tagged_off >> DEVICE_WINDOW_SHIFT;
        let off = tagged_off & WINDOW_MASK;
        match window {
            WINDOW_REGS => self.regs.read_window(off, size),
            WINDOW_VRAM => self.regs.chip.vram_read(off as usize, size),
            _ => open_bus(size),
        }
    }

    fn write(&mut self, tagged_off: u32, size: usize, value: u32, _host: &mut DeviceHost) {
        self.scanout_sampled = false;
        let window = tagged_off >> DEVICE_WINDOW_SHIFT;
        let off = tagged_off & WINDOW_MASK;
        match window {
            WINDOW_REGS => self.regs.write_window(off, size, value),
            WINDOW_VRAM => self.regs.chip.vram_write(off as usize, size, value),
            _ => {}
        }
    }

    fn peek_word(&self, tagged_off: u32) -> Option<u16> {
        let window = tagged_off >> DEVICE_WINDOW_SHIFT;
        let off = (tagged_off & WINDOW_MASK) as usize;
        if window != WINDOW_VRAM || off + 2 > self.regs.chip.vram_len() {
            return None;
        }
        Some(self.regs.chip.vram_read(off, 2) as u16)
    }

    fn tick(&mut self, cck: u32, _host: &mut DeviceHost) {
        self.regs.chip.tick(cck);
    }

    fn int2_line(&self) -> bool {
        self.regs.chip.vblank_pending()
    }

    fn next_deadline(&self) -> crate::zorro_device::DeviceDeadline {
        // Besides the retrace latch, guest firmware can poll
        // input_status_0/1's display-enable and retrace bits directly
        // without ever enabling an interrupt -- the real board's DAC-sense
        // settling loop does exactly this -- so this needs a deadline
        // whenever the sequencer is running at all.
        crate::zorro_device::DeviceDeadline::from_cck(self.regs.chip.next_status_edge_cck())
    }

    fn reset(&mut self) {
        self.scanout_sampled = false;
        self.regs.reset();
    }

    fn kind(&self) -> &'static str {
        "picasso4z2"
    }
}

/// Picasso IV [Zorro III] sub-aperture layout inside its single 32 MB
/// window: the register/flash-ROM aperture at the base, VRAM at `+0x800000`
/// (the real board's `PICASSOIV_VRAM2` offset).
const Z3_VRAM_BASE: u32 = 0x0080_0000;

/// Picasso IV [Zorro III]: one 32 MB autoconfig window (product 24) with
/// the register/flash-ROM aperture at its base and VRAM at `+0x800000`.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Picasso4Z3 {
    #[serde(skip)]
    scanout_sampled: bool,
    regs: Picasso4Regs,
}

impl Picasso4Z3 {
    pub fn new(rom: Vec<u8>, vram_bytes: usize) -> Result<Self> {
        if rom.len() != ROM_SIZE {
            bail!(
                "Picasso IV ROM is {} bytes; expected exactly {} (128K)",
                rom.len(),
                ROM_SIZE
            );
        }
        Ok(Self {
            scanout_sampled: false,
            regs: Picasso4Regs::new(rom, vram_bytes),
        })
    }

    pub(crate) fn take_scanout_dirty(&mut self) -> bool {
        !std::mem::replace(&mut self.scanout_sampled, true)
    }

    pub fn rtg_active(&self) -> bool {
        self.regs.rtg_active()
    }

    pub fn rtg_frame(&self, out: &mut Vec<u32>) -> Option<(u32, u32)> {
        self.regs
            .rtg_active()
            .then(|| self.regs.chip.compose_frame(out))
            .flatten()
    }

    fn vram_offset(&self, off: u32) -> Option<usize> {
        let rel = usize::try_from(off.checked_sub(Z3_VRAM_BASE)?).ok()?;
        (rel < self.regs.chip.vram_len()).then_some(rel)
    }
}

impl ZorroDevice for Picasso4Z3 {
    fn read(&mut self, off: u32, size: usize, _host: &mut DeviceHost) -> u32 {
        if let Some(vram_off) = self.vram_offset(off) {
            return self.regs.chip.vram_read(vram_off, size);
        }
        if off < Z3_VRAM_BASE {
            return self.regs.read_window(off, size);
        }
        open_bus(size)
    }

    fn write(&mut self, off: u32, size: usize, value: u32, _host: &mut DeviceHost) {
        self.scanout_sampled = false;
        if let Some(vram_off) = self.vram_offset(off) {
            self.regs.chip.vram_write(vram_off, size, value);
            return;
        }
        if off < Z3_VRAM_BASE {
            self.regs.write_window(off, size, value);
        }
    }

    fn peek_word(&self, off: u32) -> Option<u16> {
        let rel = self.vram_offset(off)?;
        if rel + 2 > self.regs.chip.vram_len() {
            return None;
        }
        Some(self.regs.chip.vram_read(rel, 2) as u16)
    }

    fn tick(&mut self, cck: u32, _host: &mut DeviceHost) {
        self.regs.chip.tick(cck);
    }

    fn int2_line(&self) -> bool {
        self.regs.chip.vblank_pending()
    }

    fn next_deadline(&self) -> crate::zorro_device::DeviceDeadline {
        // Besides the retrace latch, guest firmware can poll
        // input_status_0/1's display-enable and retrace bits directly
        // without ever enabling an interrupt -- the real board's DAC-sense
        // settling loop does exactly this -- so this needs a deadline
        // whenever the sequencer is running at all.
        crate::zorro_device::DeviceDeadline::from_cck(self.regs.chip.next_status_edge_cck())
    }

    fn reset(&mut self) {
        self.scanout_sampled = false;
        self.regs.reset();
    }

    fn kind(&self) -> &'static str {
        "picasso4z3"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::Memory;

    fn memory() -> Memory {
        Memory {
            chip_ram: vec![0; 0x100],
            slow_ram: Vec::new(),
            mb_ram: Vec::new(),
            accel_ram: Vec::new(),
            rom: Vec::new(),
            overlay: false,
            zorro: crate::zorro::ZorroChain::default(),
            extended_rom: Vec::new(),
            extended_rom_base: 0,
            wcs: Vec::new(),
            wcs_write_protected: false,
        }
    }

    /// A synthetic 128K image: the DiagArea source span (file bytes
    /// 256..4096) filled with its own byte offset, the main flash span
    /// filled with `0xAA`, and its `BANK_FLASHBANK`-selected span (one
    /// `FLASH_BANK_STRIDE` further into the file) filled with `0x55` so a
    /// test can tell the two apart.
    fn test_rom() -> Vec<u8> {
        let mut rom = vec![0u8; ROM_SIZE];
        for (i, b) in rom[DIAG_SRC_OFFSET..4096].iter_mut().enumerate() {
            *b = i as u8;
        }
        for b in &mut rom[FLASH_SRC_OFFSET..FLASH_SRC_OFFSET + FLASH_LEN] {
            *b = 0xaa;
        }
        let banked = FLASH_SRC_OFFSET + FLASH_BANK_STRIDE;
        for b in &mut rom[banked..banked + FLASH_LEN] {
            *b = 0x55;
        }
        rom
    }

    fn z2_regs(off: u32) -> u32 {
        off
    }

    fn z2_vram(off: u32) -> u32 {
        WINDOW_VRAM << DEVICE_WINDOW_SHIFT | off
    }

    #[test]
    fn rejects_a_rom_of_the_wrong_size() {
        assert!(Picasso4Z2::new(vec![0; 100], 2 * 1024 * 1024).is_err());
        assert!(Picasso4Z3::new(vec![0; ROM_SIZE - 1], 2 * 1024 * 1024).is_err());
    }

    #[test]
    fn z2_diag_area_serves_the_boot_code_at_its_diag_vec() {
        let mut board = Picasso4Z2::new(test_rom(), 2 * 1024 * 1024).unwrap();
        let mut mem = memory();
        let mut host = DeviceHost::new(&mut mem);
        // Bank register defaults to flash mapped (UNMAPFLASH clear). Real
        // boot-code bytes land at twice their file-relative offset; the
        // CPU address in between reads open bus.
        assert_eq!(board.read(z2_regs(DIAG_DST_OFFSET as u32), 1, &mut host), 0);
        assert_eq!(
            board.read(z2_regs(DIAG_DST_OFFSET as u32 + 1), 1, &mut host),
            0xff
        );
        assert_eq!(
            board.read(z2_regs(DIAG_DST_OFFSET as u32 + 10), 1, &mut host),
            5
        );
        assert_eq!(
            board.read(z2_regs(DIAG_DST_OFFSET as u32 + 11), 1, &mut host),
            0xff
        );
        // Past the loaded DiagArea span but before the main flash region.
        assert_eq!(board.read(z2_regs(0x4000), 1, &mut host), 0xff);
    }

    #[test]
    fn z2_main_flash_follows_the_flashbank_bit() {
        let mut board = Picasso4Z2::new(test_rom(), 2 * 1024 * 1024).unwrap();
        let mut mem = memory();
        let mut host = DeviceHost::new(&mut mem);
        assert_eq!(
            board.read(z2_regs(FLASH_DST_OFFSET as u32), 1, &mut host),
            0xaa
        );
        // Setting FLASHBANK switches to the other half of the test image.
        board.write(z2_regs(0), 1, BANK_FLASHBANK as u32, &mut host);
        assert_eq!(
            board.read(z2_regs(FLASH_DST_OFFSET as u32), 1, &mut host),
            0x55
        );
    }

    /// The real board's firmware reads a size field from this region at
    /// this exact stride to decide whether to proceed at all (see the
    /// module docs); getting the stride wrong here is a boot-blocking bug,
    /// not a cosmetic one.
    #[test]
    fn z2_main_flash_doubles_addresses_like_the_diag_area() {
        let mut board = Picasso4Z2::new(test_rom(), 2 * 1024 * 1024).unwrap();
        let mut mem = memory();
        let mut host = DeviceHost::new(&mut mem);
        assert_eq!(
            board.read(z2_regs(FLASH_DST_OFFSET as u32), 1, &mut host),
            0xaa
        );
        assert_eq!(
            board.read(z2_regs(FLASH_DST_OFFSET as u32 + 1), 1, &mut host),
            0xff
        );
        assert_eq!(
            board.read(z2_regs(FLASH_DST_OFFSET as u32 + 2), 1, &mut host),
            0xaa
        );
    }

    #[test]
    fn z2_unmapflash_switches_the_low_window_to_cirrus_registers() {
        let mut board = Picasso4Z2::new(test_rom(), 2 * 1024 * 1024).unwrap();
        let mut mem = memory();
        let mut host = DeviceHost::new(&mut mem);
        board.write(z2_regs(0), 1, BANK_UNMAPFLASH as u32, &mut host);
        board.write(z2_regs(0x3c4), 2, 0x0612, &mut host);
        assert_eq!(board.read(z2_regs(0x3c4), 2, &mut host), 0x0612);
        // The DiagArea offset no longer serves ROM bytes in this mode.
        assert_eq!(
            board.read(z2_regs(DIAG_DST_OFFSET as u32 + 10), 1, &mut host),
            0xff
        );
    }

    #[test]
    fn z2_monitor_switch_register_only_writes_while_unmapflash_is_set() {
        let mut board = Picasso4Z2::new(test_rom(), 2 * 1024 * 1024).unwrap();
        let mut mem = memory();
        let mut host = DeviceHost::new(&mut mem);
        // Flash mapped (reset state): the flifi offset is not special, so
        // it reads back whatever rom_byte serves there (open bus here).
        board.write(z2_regs(FLIFI_OFFSET), 1, 0, &mut host);
        assert!(!board.rtg_active());

        board.write(z2_regs(0), 1, BANK_UNMAPFLASH as u32, &mut host);
        board.write(z2_regs(FLIFI_OFFSET), 1, 0, &mut host);
        assert_eq!(board.read(z2_regs(FLIFI_OFFSET), 1, &mut host), 0);
    }

    #[test]
    fn z2_vram_window_is_big_endian_on_the_bus_and_linear_in_storage() {
        let mut board = Picasso4Z2::new(test_rom(), 1024 * 1024).unwrap();
        let mut mem = memory();
        let mut host = DeviceHost::new(&mut mem);
        board.write(z2_vram(2), 4, 0x1234_5678, &mut host);
        assert_eq!(board.read(z2_vram(2), 4, &mut host), 0x1234_5678);
        assert_eq!(board.peek_word(z2_vram(3)), Some(0x3456));
    }

    #[test]
    fn z3_register_window_reaches_vga_ports_and_flash_at_the_base() {
        let mut board = Picasso4Z3::new(test_rom(), 2 * 1024 * 1024).unwrap();
        let mut mem = memory();
        let mut host = DeviceHost::new(&mut mem);
        assert_eq!(board.read(FLASH_DST_OFFSET as u32, 1, &mut host), 0xaa);
        board.write(0, 1, BANK_UNMAPFLASH as u32, &mut host);
        board.write(0x3c4, 2, 0x0612, &mut host);
        assert_eq!(board.read(0x3c4, 2, &mut host), 0x0612);
    }

    #[test]
    fn z3_vram_lives_at_the_0x800000_offset() {
        let mut board = Picasso4Z3::new(test_rom(), 2 * 1024 * 1024).unwrap();
        let mut mem = memory();
        let mut host = DeviceHost::new(&mut mem);
        board.write(Z3_VRAM_BASE + 2, 4, 0x1234_5678, &mut host);
        assert_eq!(board.read(Z3_VRAM_BASE + 2, 4, &mut host), 0x1234_5678);
        assert_eq!(board.peek_word(Z3_VRAM_BASE + 3), Some(0x3456));
    }

    #[test]
    fn reset_remaps_flash_and_restores_native_passthrough() {
        let mut board = Picasso4Z2::new(test_rom(), 2 * 1024 * 1024).unwrap();
        let mut mem = memory();
        let mut host = DeviceHost::new(&mut mem);
        board.write(z2_regs(0), 1, BANK_UNMAPFLASH as u32, &mut host);
        board.write(z2_regs(FLIFI_OFFSET), 1, 0, &mut host);
        board.reset();
        assert_eq!(board.read(z2_regs(DIAG_DST_OFFSET as u32), 1, &mut host), 0);
        assert_eq!(
            board.regs.flifi, 1,
            "reset restores native pass-through, like real hardware"
        );
    }

    #[test]
    fn savestate_round_trips_both_variants() {
        let mut z2 = Picasso4Z2::new(test_rom(), 1024 * 1024).unwrap();
        let mut mem = memory();
        let mut host = DeviceHost::new(&mut mem);
        z2.write(z2_regs(0), 1, BANK_UNMAPFLASH as u32, &mut host);
        z2.write(z2_regs(0x3c4), 2, 0x0612, &mut host);
        z2.write(z2_vram(4), 4, 0xcafe_babe, &mut host);
        let bytes = bincode::serialize(&z2).unwrap();
        let mut resumed: Picasso4Z2 = bincode::deserialize(&bytes).unwrap();
        assert_eq!(resumed.kind(), "picasso4z2");
        assert_eq!(resumed.read(z2_regs(0x3c4), 2, &mut host), 0x0612);
        assert_eq!(resumed.read(z2_vram(4), 4, &mut host), 0xcafe_babe);

        let mut z3 = Picasso4Z3::new(test_rom(), 2 * 1024 * 1024).unwrap();
        z3.write(0, 1, BANK_UNMAPFLASH as u32, &mut host);
        z3.write(0x3c4, 2, 0x0612, &mut host);
        z3.write(Z3_VRAM_BASE + 4, 4, 0xcafe_babe, &mut host);
        let bytes = bincode::serialize(&z3).unwrap();
        let mut resumed: Picasso4Z3 = bincode::deserialize(&bytes).unwrap();
        assert_eq!(resumed.kind(), "picasso4z3");
        assert_eq!(resumed.read(0x3c4, 2, &mut host), 0x0612);
        assert_eq!(resumed.read(Z3_VRAM_BASE + 4, 4, &mut host), 0xcafe_babe);
    }
}
