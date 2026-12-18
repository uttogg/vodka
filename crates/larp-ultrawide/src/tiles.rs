//! Lighting past 4096 px. The title's lighting tile list packs a 16 px screen tile as `x | y << 8 | flags << 16`, so
//! x stops at 255 and everything right of 4096 render px is left unlit (a hard dark strip). Bit 8 of x moves into
//! bit 30 (flags bit 14, which the title neither sets nor tests): entries with x < 256 stay exactly as they were, so a
//! program not recognised here behaves as it did before. The one program writing the list and the ones reading it are
//! found by their instructions and rewritten as the title hands them to the device.
use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};

use crate::sys::VirtualProtect;

// ---- GFX10 code ----
const NOP: u32 = 0xbf80_0000;
const CODE_END: u32 = 0xbf9f_0000; // s_code_end, the padding after a program
const KEEP_BFE_X: u32 = 0x8_0000; // s_bfe_u32 literals: offset | width << 16
const BFE_Y: u32 = 0x8_0008;
const BFE_FLAGS: u32 = 0x10_0010;

fn branch(at: usize, to: usize) -> u32 {
    0xbf82_0000 | (to.wrapping_sub(at + 1) & 0xffff) as u32 // s_branch, in words from the next instruction
}
fn near(at: usize, to: usize) -> bool {
    i16::try_from(to as i64 - at as i64 - 1).is_ok()
}
/// s_bfe_u32 sD, sS, literal
fn s_bfe(w: u32) -> bool {
    w & 0xff80_ff00 == 0x9380_ff00
}

enum Site {
    /// s_bfe_u32 sD, sE, 0x80000
    Scalar { d: u32, e: u32 },
    /// v_bfe_u32 vD, vE, 0, 8
    Vector { d: u32, e: u32 },
    /// v_or3_b32 vD, vY (y << 8), vX, vF (flags << 16)
    Writer { d: u32, y: u32, x: u32, f: u32 },
}

impl Site {
    /// The instructions that take the two words' place.
    fn stub(&self, old: [u32; 2]) -> Vec<u32> {
        let v = |r: u32| 256 + r;
        match *self {
            // the original; s_bitcmp1_b32 sE, 30; s_cbranch_scc0 +1; s_bitset1_b32 sD, 8; s_cmp_lg_u32 sD, 0 (SCC
            // as s_bfe leaves it)
            Site::Scalar { d, e } => vec![old[0], old[1], 0xbf0d_9e00 | e, 0xbf84_0001, 0xbe80_1d88 | d << 16, 0xbf07_8000 | d],
            // v_bfe_u32 vD, vE, 30, 1; v_lshlrev_b32 vD, 8, vD; v_and_or_b32 vD, vE, 0xff, vD
            Site::Vector { d, e } => vec![0xd548_0000 | d, v(e) | 158 << 9 | 129 << 18, 0x3400_0000 | d << 17 | d << 9 | 136, 0xd771_0000 | d, v(e) | 255 << 9 | v(d) << 18, 0xff],
            // v_bfe_u32 vD, vX, 8, 1; v_lshl_or_b32 vD, vD, 30, vF; v_or_b32 vD, vD, vY; v_and_or_b32 vD, vX, 0xff, vD
            Site::Writer { d, y, x, f } => vec![0xd548_0000 | d, v(x) | 136 << 9 | 129 << 18, 0xd76f_0000 | d, v(d) | 158 << 9 | v(f) << 18, 0x3800_0000 | d << 17 | y << 9 | v(d), 0xd771_0000 | d, v(x) | 255 << 9 | v(d) << 18, 0xff],
        }
    }
}

/// The instructions (word index) to rewrite in a program that reads or writes the tile list.
fn sites(w: &[u32]) -> Vec<(usize, Site)> {
    // Per (vector, source register): which of x, y, flags are extracted, and where x is.
    let mut seen: Vec<((bool, u32), u8, Vec<(usize, u32)>)> = vec![];
    for i in 1..w.len() {
        let (op, a) = (w[i - 1], w[i]);
        let found = if s_bfe(op) {
            [KEEP_BFE_X, BFE_Y, BFE_FLAGS].iter().position(|&l| l == a).map(|field| ((false, op & 0xff), field, op >> 16 & 0x7f))
        } else if op & 0xffff_ff00 == 0xd548_0000 && a & 0x1ff >= 256 {
            // inline constants: 128 + n
            [(128, 136), (136, 136), (144, 144)].iter().position(|&f| f == (a >> 9 & 0x1ff, a >> 18 & 0x1ff)).map(|field| ((true, (a & 0x1ff) - 256), field, op & 0xff))
        } else {
            None
        };
        let Some((key, field, d)) = found else { continue };
        let at = seen.iter().position(|s| s.0 == key).unwrap_or_else(|| {
            seen.push((key, 0, vec![]));
            seen.len() - 1
        });
        seen[at].1 |= 1 << field;
        if field == 0 && d != key.1 {
            seen[at].2.push((i - 1, d));
        }
    }
    let mut out = vec![];
    for ((vector, e), fields, xs) in seen {
        if fields == 0b111 {
            out.extend(xs.into_iter().map(|(i, d)| (i, if vector { Site::Vector { d, e } } else { Site::Scalar { d, e } })));
        }
    }
    for i in 0..w.len().saturating_sub(1) {
        if w[i] & 0xffff_ff00 != 0xd772_0000 {
            continue;
        }
        let src = |shift: u32| (w[i + 1] >> shift & 0x1ff).checked_sub(256);
        let (d, Some(y), Some(x), Some(f)) = (w[i] & 0xff, src(0), src(9), src(18)) else { continue };
        // v_lshlrev_b32 vR, n, vR shortly before
        let shifted = |r: u32, n: u32| w[i.saturating_sub(6)..i].iter().any(|&s| s & 0xfe00_01ff == 0x3400_0000 | (128 + n) && s >> 17 & 0xff == r && s >> 9 & 0xff == r);
        if shifted(y, 8) && shifted(f, 16) && ![y, x, f].contains(&d) {
            out.push((i, Site::Writer { d, y, x, f }));
        }
    }
    out
}

/// Rewrites the program's tile reads and writes, with the added instructions in the padding after it. None: not a
/// tile list program (or no room).
fn patch_code(code: &[u32]) -> Option<Vec<u32>> {
    let sites = sites(code);
    if sites.is_empty() {
        return None;
    }
    let pad = code.len() - code.iter().rev().take_while(|&&w| w == CODE_END).count();
    let mut w = code.to_vec();
    let mut free = pad;
    for (i, site) in &sites {
        let i = *i;
        let mut stub = site.stub([w[i], w[i + 1]]);
        let (start, back) = (free, free + stub.len());
        free = back + 1;
        if free > w.len() {
            return None;
        }
        // Where to jump from `a` to get to `b`: b, or a relay. A jump reaches 32767 words and the largest programs
        // are longer: a two-word bit extract about halfway moves to the padding and its place holds both jumps.
        let mut hop = |w: &mut Vec<u32>, a: usize, b: usize| -> Option<usize> {
            if near(a, b) {
                return Some(b);
            }
            let m = (2..pad.saturating_sub(2)).find(|&m| {
                s_bfe(w[m]) && w[m + 1] >> 16 <= 32 && sites.iter().all(|s| m + 1 < s.0 || m > s.0 + 1)
                    && near(a, m + 1) && near(m + 1, b) && near(m, free) && near(free + 2, m + 2)
            })?;
            if free + 3 > w.len() {
                return None;
            }
            (w[free], w[free + 1], w[free + 2]) = (w[m], w[m + 1], branch(free + 2, m + 2));
            (w[m], w[m + 1]) = (branch(m, free), branch(m + 1, b));
            free += 3;
            Some(m + 1)
        };
        let ret = hop(&mut w, back, i + 2)?;
        stub.push(branch(back, ret));
        w[start..=back].copy_from_slice(&stub);
        let to = hop(&mut w, i, start)?;
        (w[i], w[i + 1]) = (branch(i, to), NOP);
    }
    Some(w)
}

// ---- the shader container (DXBC -> DXIL part -> XDAT entry -> zlib packed native programs) ----
const XDAT: usize = 0x18; // in the DXIL part: "XDAT", u32 count, u32, then (u32 kind, offset, size) entries
const KIND_NATIVE: usize = 0x0d; // "XBCH", u32 version, u64 packed, u64 unpacked, zlib stream
const COMPUTE_SLOT: usize = 0x60; // in the unpacked payload: the compute record's offset

fn u32_at(b: &[u8], at: usize) -> Option<usize> {
    Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?) as usize)
}
fn u64_at(b: &[u8], at: usize) -> Option<usize> {
    usize::try_from(u64::from_le_bytes(b.get(at..at.checked_add(8)?)?.try_into().ok()?)).ok()
}
fn put(b: &mut [u8], at: usize, v: usize) {
    b[at..at + 4].copy_from_slice(&(v as u32).to_le_bytes());
}

/// The container with its compute program rewritten; None: not a tile list program, hand over the title's own.
pub fn widen(container: &[u8]) -> Option<Vec<u8>> {
    if container.get(..4)? != b"DXBC" {
        return None;
    }
    let count = u32_at(container, 28)?;
    if count > 64 {
        return None;
    }
    let mut parts: Vec<Vec<u8>> = vec![];
    for i in 0..count {
        let at = u32_at(container, 32 + 4 * i)?;
        parts.push(container.get(at..at.checked_add(8 + u32_at(container, at + 4)?)?)?.to_vec());
    }
    let part = parts.iter_mut().find(|p| p.starts_with(b"DXIL"))?;
    let mut data = part.split_off(8);
    if data.get(XDAT..XDAT + 4)? != b"XDAT" {
        return None;
    }
    let entry = (0..u32_at(&data, XDAT + 4)?.min(64)).map(|e| XDAT + 12 + 12 * e).find(|&e| u32_at(&data, e) == Some(KIND_NATIVE))?;
    let blob = data.get(u32_at(&data, entry + 4)?..)?;
    if blob.get(..4)? != b"XBCH" || u32_at(blob, 4)? != 3 {
        return None;
    }
    let packed = blob.get(24..24usize.checked_add(u64_at(blob, 8)?)?)?;
    let mut raw = miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(packed, 16 << 20).ok()?;
    // "FSSM", u32 version, u64 size, payload
    let record = u64_at(&raw, 16 + COMPUTE_SLOT)?.checked_add(16)?;
    let at = u64_at(&raw, record)?.checked_add(16)?;
    let end = at.checked_add(u64_at(&raw, record.checked_add(8)?)?)?;
    let code = raw.get_mut(at..end)?;
    let words: Vec<u32> = code.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    for (to, w) in code.chunks_exact_mut(4).zip(patch_code(&words)?) {
        to.copy_from_slice(&w.to_le_bytes());
    }
    // The new blob goes at the end of the part (it may pack larger than the old one).
    let new = miniz_oxide::deflate::compress_to_vec_zlib(&raw, 6);
    data.resize(data.len().next_multiple_of(4), 0);
    let off = data.len();
    data.extend(b"XBCH");
    data.extend(3u32.to_le_bytes());
    data.extend((new.len() as u64).to_le_bytes());
    data.extend((raw.len() as u64).to_le_bytes());
    data.extend(&new);
    put(&mut data, entry + 4, off);
    put(&mut data, entry + 8, 24 + new.len());
    data.resize(data.len().next_multiple_of(4), 0);
    put(part, 4, data.len());
    part.extend(data);

    let mut out = container.get(..32 + 4 * count)?.to_vec();
    for (i, p) in parts.iter().enumerate() {
        let at = out.len();
        put(&mut out, 32 + 4 * i, at);
        out.extend(p);
    }
    let len = out.len();
    put(&mut out, 24, len);
    Some(out)
}

// ---- handing the title's compute programs over ----
/// The game image, for its import slot of D3D12XboxCreateDevice.
pub static GAME: AtomicUsize = AtomicUsize::new(0);
pub const CREATE_DEVICE_IAT: usize = 0x6793C18;

type CreateDevice = unsafe extern "system" fn(usize, usize, usize, *mut *const *const usize) -> i32;
type CreateCompute = unsafe extern "system" fn(usize, *const [usize; 7], usize, usize) -> i32;
type CreateComputeX = unsafe extern "system" fn(usize, *const [usize; 7], u32, usize, usize, usize) -> i32;
type CreateStream = unsafe extern "system" fn(usize, *const [usize; 2], usize, usize) -> i32;
/// Device vtable slots: CreateComputePipelineState, CreateComputePipelineStateX, CreatePipelineState.
const SLOTS: [usize; 3] = [11, 62, 86];
static ORIGINAL: OnceLock<[usize; 3]> = OnceLock::new();
static DONE: AtomicUsize = AtomicUsize::new(0);

/// The new container for the (pointer, length) the title is about to compile.
unsafe fn widened(code: usize, len: usize) -> Option<Vec<u8>> {
    if code == 0 || len == 0 {
        return None;
    }
    let new = widen(unsafe { std::slice::from_raw_parts(code as *const u8, len) })?;
    let n = DONE.fetch_add(1, Relaxed) + 1;
    eprintln!("uw: lighting past 4096 px: rewrote shader #{n}");
    Some(new)
}

/// D3D12_COMPUTE_PIPELINE_STATE_DESC as words: root signature, bytecode pointer, bytecode length, ...
unsafe fn with_desc(desc: *const [usize; 7], call: impl FnOnce(*const [usize; 7]) -> i32) -> i32 {
    if desc.is_null() {
        return call(desc);
    }
    let mut copy = unsafe { desc.read() };
    match unsafe { widened(copy[1], copy[2]) } {
        Some(new) => {
            (copy[1], copy[2]) = (new.as_ptr() as usize, new.len());
            call(&copy)
        }
        None => call(desc),
    }
}

unsafe extern "system" fn compute(this: usize, desc: *const [usize; 7], iid: usize, out: usize) -> i32 {
    let f: CreateCompute = unsafe { std::mem::transmute(ORIGINAL.get().unwrap()[0]) };
    unsafe { with_desc(desc, |d| f(this, d, iid, out)) }
}

unsafe extern "system" fn compute_x(this: usize, desc: *const [usize; 7], n: u32, ext: usize, iid: usize, out: usize) -> i32 {
    let f: CreateComputeX = unsafe { std::mem::transmute(ORIGINAL.get().unwrap()[1]) };
    unsafe { with_desc(desc, |d| f(this, d, n, ext, iid, out)) }
}

/// A stream is (size, subobjects); each is a u32 type and its data, 8-byte aligned. Compute is type 6.
unsafe extern "system" fn stream(this: usize, desc: *const [usize; 2], iid: usize, out: usize) -> i32 {
    let f: CreateStream = unsafe { std::mem::transmute(ORIGINAL.get().unwrap()[2]) };
    let Some(&[size, data]) = (unsafe { desc.as_ref() }) else { return unsafe { f(this, desc, iid, out) } };
    if data != 0 {
        let mut copy = unsafe { std::slice::from_raw_parts(data as *const u64, size / 8) }.to_vec();
        let mut at = 0;
        while at < copy.len() {
            // words of a subobject of each type a compute pipeline has
            at += match copy[at] as u32 {
                0 => 2,
                6 => {
                    let Some(&[code, len]) = copy.get(at + 1..at + 3) else { break };
                    let Some(new) = (unsafe { widened(code as usize, len as usize) }) else { break };
                    (copy[at + 1], copy[at + 2]) = (new.as_ptr() as u64, new.len() as u64);
                    let changed = [size, copy.as_ptr() as usize];
                    return unsafe { f(this, &changed, iid, out) };
                }
                9 | 13 | 14 | 16 | 18 | 20 => 1,
                12 | 19 => 3,
                _ => break,
            };
        }
    }
    unsafe { f(this, desc, iid, out) }
}

static VTABLE_LOCK: Mutex<()> = Mutex::new(());
static VTABLE_CORRUPT: AtomicBool = AtomicBool::new(false);

const PAGE_SIZE: usize = 0x1000;
const PAGE_READWRITE: u32 = 0x04;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlotWriteError {
    /// Slot unchanged and every touched page protection restored.
    RolledBack,
    /// Slot contents or page protections could not be completely restored.
    IncompleteRollback,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VtableHookError {
    /// Failed at `slot`, and every slot modified by this call was cleanly restored.
    RolledBack { slot: usize },
    /// Failed at `slot` and rollback itself failed (`failures` unrecovered step(s)).
    IncompleteRollback { slot: usize, failures: usize },
    /// A previous installation attempt left the vtable in an unrecovered partial state.
    Corrupt,
}

unsafe fn write_vtable_slot_with(
    slot: *mut usize,
    value: usize,
    protect: &mut impl FnMut(*mut c_void, usize, u32, *mut u32) -> i32,
) -> Result<(), SlotWriteError> {
    let addr = slot as usize;
    let len = size_of::<usize>();
    let mut pages = Vec::with_capacity(2);
    let mut done = 0usize;
    while done < len {
        let seg_start = addr.wrapping_add(done);
        let page_rem = PAGE_SIZE - (seg_start & (PAGE_SIZE - 1));
        let seg_len = page_rem.min(len - done);
        let mut old_prot = 0u32;
        if protect(seg_start as *mut c_void, seg_len, PAGE_READWRITE, &mut old_prot) == 0 {
            let mut restore_failed = false;
            for &(s, l, p) in pages.iter().rev() {
                if p != PAGE_READWRITE {
                    let mut ignored = 0u32;
                    if protect(s as *mut c_void, l, p, &mut ignored) == 0 {
                        restore_failed = true;
                    }
                }
            }
            return Err(if restore_failed {
                SlotWriteError::IncompleteRollback
            } else {
                SlotWriteError::RolledBack
            });
        }
        pages.push((seg_start, seg_len, old_prot));
        done += seg_len;
    }
    let prev = unsafe { *slot };
    unsafe { *slot = value };
    let mut restore_failed = false;
    for &(seg_start, seg_len, old_prot) in pages.iter().rev() {
        if old_prot != PAGE_READWRITE {
            let mut ignored = 0u32;
            if protect(seg_start as *mut c_void, seg_len, old_prot, &mut ignored) == 0 {
                restore_failed = true;
            }
        }
    }
    if restore_failed {
        // Attempt rollback of the slot itself to `prev` with original per-page protections,
        // and report IncompleteRollback if either the write-back or any protection restore fails.
        let mut unlocked = 0usize;
        let mut rollback_ok = true;
        for &(seg_start, seg_len, _) in &pages {
            let mut ignored = 0u32;
            if protect(seg_start as *mut c_void, seg_len, PAGE_READWRITE, &mut ignored) == 0 {
                rollback_ok = false;
                break;
            }
            unlocked += 1;
        }
        if rollback_ok {
            unsafe { *slot = prev };
        }
        for &(seg_start, seg_len, old_prot) in pages[..unlocked].iter().rev() {
            if old_prot != PAGE_READWRITE {
                let mut ignored = 0u32;
                if protect(seg_start as *mut c_void, seg_len, old_prot, &mut ignored) == 0 {
                    rollback_ok = false;
                }
            }
        }
        return Err(if rollback_ok {
            SlotWriteError::RolledBack
        } else {
            SlotWriteError::IncompleteRollback
        });
    }
    Ok(())
}

/// Idempotently installs compute vtable hooks, rolling back only slots modified by this call on error.
/// Caller must hold `VTABLE_LOCK`. Returns `Ok(true)` when hooks were newly installed, `Ok(false)` when already in place.
/// Once an incomplete rollback marks `corrupt`, subsequent attempts refuse to succeed or report a clean rollback.
unsafe fn install_vtable_hooks_with(
    table: *mut usize,
    original: &OnceLock<[usize; 3]>,
    corrupt: &AtomicBool,
    mine: [usize; 3],
    mut protect: impl FnMut(*mut c_void, usize, u32, *mut u32) -> i32,
) -> Result<bool, VtableHookError> {
    if corrupt.load(Acquire) {
        return Err(VtableHookError::Corrupt);
    }
    let current = SLOTS.map(|s| unsafe { *table.add(s) });
    if current == mine {
        return Ok(false);
    }
    let _ = original.get_or_init(|| current);
    let mut modified: Vec<(*mut usize, usize)> = Vec::new();
    for (idx, (s, new)) in SLOTS.into_iter().zip(mine).enumerate() {
        if current[idx] == new {
            continue;
        }
        let slot = unsafe { table.add(s) };
        if let Err(slot_err) = unsafe { write_vtable_slot_with(slot, new, &mut protect) } {
            let mut rollback_failures = usize::from(slot_err == SlotWriteError::IncompleteRollback);
            for (prev_slot, prev_val) in modified.into_iter().rev() {
                if unsafe { write_vtable_slot_with(prev_slot, prev_val, &mut protect) }.is_err() {
                    rollback_failures += 1;
                }
            }
            return Err(if rollback_failures == 0 {
                VtableHookError::RolledBack { slot: s }
            } else {
                corrupt.store(true, Release);
                VtableHookError::IncompleteRollback { slot: s, failures: rollback_failures }
            });
        }
        modified.push((slot, current[idx]));
    }
    Ok(!modified.is_empty())
}

fn log_stderr(args: std::fmt::Arguments<'_>) {
    let _ = std::io::Write::write_fmt(&mut std::io::stderr(), args);
}

/// Stands in for the game's D3D12XboxCreateDevice: creates the device, then takes over its compute pipeline methods.
pub unsafe extern "system" fn create_device(adapter: usize, params: usize, iid: usize, out: *mut *const *const usize) -> i32 {
    const E_FAIL: i32 = -2147467259i32; // 0x80004005
    let game = GAME.load(Acquire);
    if game == 0 {
        log_stderr(format_args!("uw: lighting past 4096 px: game base unset in create_device\n"));
        return E_FAIL;
    }
    let real: CreateDevice = unsafe { std::mem::transmute(*((game + CREATE_DEVICE_IAT) as *const usize)) };
    let hr = unsafe { real(adapter, params, iid, out) };
    if hr >= 0 && !out.is_null() && !unsafe { *out }.is_null() {
        // object -> vtable
        let table = unsafe { **out } as *mut usize;
        let mine = [compute as *const () as usize, compute_x as *const () as usize, stream as *const () as usize];
        let _guard = VTABLE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        match unsafe {
            install_vtable_hooks_with(table, &ORIGINAL, &VTABLE_CORRUPT, mine, |addr, len, new_prot, old_prot| {
                VirtualProtect(addr, len, new_prot, old_prot)
            })
        } {
            Ok(true) => log_stderr(format_args!("uw: lighting past 4096 px: watching the title's compute shaders\n")),
            Ok(false) => {}
            Err(VtableHookError::RolledBack { slot }) => {
                log_stderr(format_args!(
                    "uw: lighting past 4096 px: VirtualProtect failed on vtable slot {slot}; cleanly rolled back and skipped\n"
                ));
            }
            Err(VtableHookError::IncompleteRollback { slot, failures }) => {
                log_stderr(format_args!(
                    "uw: lighting past 4096 px: VirtualProtect failed on vtable slot {slot} and rollback was incomplete ({failures} failure(s)); failing device creation\n"
                ));
                unsafe { *out = std::ptr::null() };
                return E_FAIL;
            }
            Err(VtableHookError::Corrupt) => {
                log_stderr(format_args!(
                    "uw: lighting past 4096 px: vtable left corrupt by earlier incomplete rollback; failing device creation\n"
                ));
                unsafe { *out = std::ptr::null() };
                return E_FAIL;
            }
        }
    }
    hr
}

#[cfg(test)]
mod tests {
    use super::*;

    const ENDPGM: u32 = 0xbf81_0000;
    fn bfe(d: u32, s: u32, lit: u32) -> [u32; 2] {
        [0x9380_ff00 | d << 16 | s, lit]
    }
    fn padded(mut w: Vec<u32>) -> Vec<u32> {
        w.push(ENDPGM);
        w.extend([CODE_END; 40]);
        w
    }
    fn reader() -> Vec<u32> {
        padded([bfe(8, 7, KEEP_BFE_X), bfe(10, 7, BFE_Y), bfe(9, 7, BFE_FLAGS)].concat())
    }
    /// Where the branch at `at` goes.
    fn target(w: &[u32], at: usize) -> usize {
        assert_eq!(w[at] & 0xffff_0000, 0xbf82_0000, "branch at {at}");
        (at as i64 + 1 + w[at] as u16 as i16 as i64) as usize
    }

    #[test]
    fn tile_readers_take_x_bit_8_from_bit_30() {
        let (old, new) = (reader(), patch_code(&reader()).unwrap());
        assert_eq!(new[1], NOP);
        let at = target(&new, 0);
        assert_eq!(at, 7, "first padding word");
        // s_bfe_u32 s8, s7, 0x80000; s_bitcmp1_b32 s7, 30; s_cbranch_scc0 1; s_bitset1_b32 s8, 8; s_cmp_lg_u32 s8, 0
        assert_eq!(new[at..at + 6], [0x9388_ff07, 0x8_0000, 0xbf0d_9e07, 0xbf84_0001, 0xbe88_1d88, 0xbf07_8008]);
        assert_eq!(target(&new, at + 6), 2);
        assert_eq!(new[2..7], old[2..7], "y, flags and the rest untouched");
    }

    #[test]
    fn only_a_whole_x_y_flags_triple_is_a_tile_entry() {
        // four 8-bit light indices, and x/y alone
        assert_eq!(patch_code(&padded([bfe(8, 79, KEEP_BFE_X), bfe(8, 79, BFE_Y), bfe(8, 79, 0x8_0010)].concat())), None);
        // flags from another register
        assert_eq!(patch_code(&padded([bfe(8, 7, KEEP_BFE_X), bfe(10, 7, BFE_Y), bfe(9, 6, BFE_FLAGS)].concat())), None);
    }

    #[test]
    fn the_tile_writer_stores_x_bit_8_in_bit_30() {
        // v_lshlrev_b32 v2, 8, v2; v_lshlrev_b32 v3, 16, v3; v_or3_b32 v37, v2, v1, v3
        let new = patch_code(&padded(vec![0x3404_0488, 0x3406_0690, 0xd772_0025, 0x040e_0302])).unwrap();
        let at = target(&new, 2);
        // v_bfe_u32 v37, v1, 8, 1; v_lshl_or_b32 v37, v37, 30, v3; v_or_b32 v37, v37, v2; v_and_or_b32 v37, v1, 0xff, v37
        assert_eq!(new[at..at + 8], [0xd548_0025, 0x0205_1101, 0xd76f_0025, 0x040d_3d25, 0x384a_0525, 0xd771_0025, 0x0495_ff01, 0xff]);
        assert_eq!(target(&new, at + 8), 4);
    }

    #[test]
    fn long_programs_jump_through_a_relay() {
        let mut w = [bfe(8, 7, KEEP_BFE_X), bfe(10, 7, BFE_Y), bfe(9, 7, BFE_FLAGS)].concat();
        w.resize(20_000, NOP);
        w.extend(bfe(1, 2, 0x4_0004));
        w.extend(bfe(3, 4, 0x4_0004));
        w.resize(42_000, NOP);
        let new = patch_code(&padded(w.clone())).unwrap();
        let relay = target(&new, 0);
        let stub = target(&new, relay);
        assert!(stub >= 42_001);
        let back = target(&new, stub + 6);
        assert_eq!(target(&new, back), 2, "returns after the replaced instruction");
        for m in [relay - 1, back - 1] {
            let moved = target(&new, m);
            assert_eq!(new[moved..moved + 2], w[m..m + 2], "the relay's own instruction still runs");
            assert_eq!(target(&new, moved + 2), m + 2);
        }
    }

    #[test]
    fn containers_are_rebuilt_around_the_new_program() {
        let code: Vec<u8> = reader().iter().flat_map(|w| w.to_le_bytes()).collect();
        // payload: compute record at 0x68, code after it
        let mut raw = vec![0u8; 16 + 0x80];
        raw[..4].copy_from_slice(b"FSSM");
        raw[16 + COMPUTE_SLOT..][..8].copy_from_slice(&0x68u64.to_le_bytes());
        raw[16 + 0x68..][..8].copy_from_slice(&0x80u64.to_le_bytes());
        raw[16 + 0x70..][..8].copy_from_slice(&(code.len() as u64).to_le_bytes());
        raw.extend(&code);
        let packed = miniz_oxide::deflate::compress_to_vec_zlib(&raw, 6);
        let mut data = vec![0u8; XDAT + 24];
        data[XDAT..XDAT + 4].copy_from_slice(b"XDAT");
        put(&mut data, XDAT + 4, 1);
        put(&mut data, XDAT + 12, KIND_NATIVE);
        put(&mut data, XDAT + 16, XDAT + 24);
        data.extend(b"XBCH");
        data.extend(3u32.to_le_bytes());
        data.extend((packed.len() as u64).to_le_bytes());
        data.extend((raw.len() as u64).to_le_bytes());
        data.extend(&packed);
        let mut dxbc = vec![0u8; 40];
        dxbc[..4].copy_from_slice(b"DXBC");
        put(&mut dxbc, 28, 2);
        for (i, (name, body)) in [(b"DXIL", data), (b"PRIV", vec![7; 12])].into_iter().enumerate() {
            let at = dxbc.len();
            put(&mut dxbc, 32 + 4 * i, at);
            dxbc.extend(name);
            dxbc.extend((body.len() as u32).to_le_bytes());
            dxbc.extend(body);
        }

        let new = widen(&dxbc).unwrap();
        assert_eq!(u32_at(&new, 24), Some(new.len()));
        assert_eq!(&new[u32_at(&new, 36).unwrap()..][..4], b"PRIV");
        assert!(new.ends_with(&[7; 12]));
        let d = &new[u32_at(&new, 32).unwrap() + 8..];
        let blob = &d[u32_at(d, XDAT + 16).unwrap()..][..u32_at(d, XDAT + 20).unwrap()];
        let back = miniz_oxide::inflate::decompress_to_vec_zlib(&blob[24..]).unwrap();
        let want: Vec<u8> = patch_code(&reader()).unwrap().iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!(back[16 + 0x80..], want[..]);
        assert_eq!(widen(&new[..20]), None, "cut short: left alone");
    }

    #[test]
    fn vtable_install_is_idempotent_and_rolls_back_only_current_call_modifications() {
        let len = SLOTS.into_iter().max().unwrap() + 1;
        let mut vtable = vec![0usize; len];
        vtable[SLOTS[0]] = 0x1001;
        vtable[SLOTS[1]] = 0x1002;
        vtable[SLOTS[2]] = 0x1003;
        let mine = [0x2001, 0x2002, 0x2003];
        let orig = OnceLock::new();
        let corrupt = AtomicBool::new(false);

        let installed = unsafe {
            install_vtable_hooks_with(vtable.as_mut_ptr(), &orig, &corrupt, mine, |_, _, _, old| {
                *old = 0x02;
                1
            })
        };
        assert_eq!(installed, Ok(true));
        assert!(!corrupt.load(Acquire));
        assert_eq!(orig.get(), Some(&[0x1001, 0x1002, 0x1003]));
        assert_eq!(SLOTS.map(|s| vtable[s]), mine);

        // Second call on an already-hooked vtable is a no-op with zero VirtualProtect calls.
        let mut calls = 0usize;
        let second = unsafe {
            install_vtable_hooks_with(vtable.as_mut_ptr(), &orig, &corrupt, mine, |_, _, _, _| {
                calls += 1;
                0
            })
        };
        assert_eq!(second, Ok(false));
        assert_eq!(calls, 0);
        assert_eq!(SLOTS.map(|s| vtable[s]), mine);

        // Partial vtable (slot 0 already hooked, slots 1 & 2 not yet): failure on slot 2
        // rolls back slot 1 only, preserving slot 0's prior hook.
        let mut partial = vec![0usize; len];
        partial[SLOTS[0]] = mine[0];
        partial[SLOTS[1]] = 0x3002;
        partial[SLOTS[2]] = 0x3003;
        let mut pcalls = 0usize;
        let err = unsafe {
            install_vtable_hooks_with(partial.as_mut_ptr(), &orig, &corrupt, mine, |_, _, _, old| {
                pcalls += 1;
                if pcalls == 3 {
                    return 0; // slot 1 unlock+restore = calls 1..=2; fail slot 2 unlock
                }
                *old = 0x02;
                1
            })
        };
        assert_eq!(err, Err(VtableHookError::RolledBack { slot: SLOTS[2] }));
        assert!(!corrupt.load(Acquire));
        assert_eq!(partial[SLOTS[0]], mine[0], "prior hook must not be undone");
        assert_eq!(partial[SLOTS[1]], 0x3002, "slot modified by this call must roll back");
        assert_eq!(partial[SLOTS[2]], 0x3003);

        // Restore failure with clean self-rollback reports RolledBack.
        let mut vt2 = vec![0usize; len];
        vt2[SLOTS[0]] = 0x4001;
        vt2[SLOTS[1]] = 0x4002;
        vt2[SLOTS[2]] = 0x4003;
        let orig2 = OnceLock::new();
        let corrupt2 = AtomicBool::new(false);
        let mut rcalls = 0usize;
        let err2 = unsafe {
            install_vtable_hooks_with(vt2.as_mut_ptr(), &orig2, &corrupt2, mine, |_, _, _, old| {
                rcalls += 1;
                if rcalls == 2 {
                    return 0; // fail restore of slot 0; self-rollback unlock+restore succeed
                }
                *old = 0x02;
                1
            })
        };
        assert_eq!(err2, Err(VtableHookError::RolledBack { slot: SLOTS[0] }));
        assert!(!corrupt2.load(Acquire));
        assert_eq!(vt2[SLOTS[0]], 0x4001);

        // Failure on slot 1 + failure rolling back slot 0 reports IncompleteRollback and latches corrupt.
        let mut vt3 = vec![0usize; len];
        vt3[SLOTS[0]] = 0x5001;
        vt3[SLOTS[1]] = 0x5002;
        vt3[SLOTS[2]] = 0x5003;
        let orig3 = OnceLock::new();
        let corrupt3 = AtomicBool::new(false);
        let mut icalls = 0usize;
        let err3 = unsafe {
            install_vtable_hooks_with(vt3.as_mut_ptr(), &orig3, &corrupt3, mine, |_, _, _, old| {
                icalls += 1;
                // slot 0 unlock+restore = calls 1..=2; fail slot 1 unlock (call 3) AND rollback unlock of slot 0 (call 4).
                if icalls == 3 || icalls == 4 {
                    return 0;
                }
                *old = 0x02;
                1
            })
        };
        assert_eq!(err3, Err(VtableHookError::IncompleteRollback { slot: SLOTS[1], failures: 1 }));
        assert!(corrupt3.load(Acquire));
        // Retrying after IncompleteRollback must refuse to pass or report RolledBack.
        let retry = unsafe {
            install_vtable_hooks_with(vt3.as_mut_ptr(), &orig3, &corrupt3, mine, |_, _, _, _| 0)
        };
        assert_eq!(retry, Err(VtableHookError::Corrupt));

        // Restore failure whose self-rollback restore ALSO fails reports IncompleteRollback.
        let mut vt4 = vec![0usize; len];
        vt4[SLOTS[0]] = 0x6001;
        vt4[SLOTS[1]] = 0x6002;
        vt4[SLOTS[2]] = 0x6003;
        let orig4 = OnceLock::new();
        let corrupt4 = AtomicBool::new(false);
        let mut r2calls = 0usize;
        let err4 = unsafe {
            install_vtable_hooks_with(vt4.as_mut_ptr(), &orig4, &corrupt4, mine, |_, _, _, old| {
                r2calls += 1;
                // call 1: unlock ok; call 2: restore fails; call 3: self-rollback unlock ok; call 4: self-rollback restore fails.
                if r2calls == 2 || r2calls == 4 {
                    return 0;
                }
                *old = 0x02;
                1
            })
        };
        assert_eq!(err4, Err(VtableHookError::IncompleteRollback { slot: SLOTS[0], failures: 1 }));
        assert!(corrupt4.load(Acquire));
    }
}
