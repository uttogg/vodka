//! Which of the host's processors the title runs on.
//!
//! The console is uniform: eight cores of one kind with two hardware
//! threads each, seven of them the title's, which are the fourteen
//! processors its masks count. The title places its threads by those
//! numbers with `SetThreadGroupAffinity`, its only placement call (the five
//! recording threads share 8 to 12). On the console that only keeps groups
//! of threads apart; it says nothing about which of a host's cores are the
//! better ones, and a host has kinds: cores with a larger shared cache, or
//! cores of a faster class.
//!
//! `LARP_CORES` says what is done:
//! - `fast`, the default: the threads that run the title are bound to the
//!   host's better cores ([`better`]), with the layer's threads that do a
//!   frame's work beside them, and the title's masks are not passed on: the
//!   host's scheduler spreads those threads over those cores. Every other
//!   thread runs on all the processors the process was started with, so
//!   that compiles and writes do not take processors from the title's
//!   threads while the others idle: the layer's pipeline workers, its
//!   writers and watchers, the emulated console units (storage, XMA), and
//!   the host libraries' threads (the host D3D12's, the card driver's, the
//!   host's thread pool). The process itself is not bound: a thread's mask
//!   must lie inside its process's. A new thread starts with its process's
//!   mask, not its creator's (on Windows; Wine's server does the same), so
//!   each thread is bound by itself, before it runs anything of its own:
//!   - the title's main thread first thing (`spawn_main`'s start, [`title_thread`]);
//!   - every thread a title image creates: the title's `CreateThread` is
//!     this module's, which creates it suspended and binds it ([`CreateThread`]);
//!   - the layer's threads that run title code (the task queues' workers,
//!     delayed deliveries and completions, input callbacks, suspend
//!     routines) as each starts ([`title_thread`]);
//!   - the layer's frame threads as each starts (`larp_gpu::on_frame_thread`).
//!
//!   A mask a title image gives a thread with `SetThreadAffinityMask` (the
//!   video library's, for its own threads: one console processor) is not
//!   passed on either ([`SetThreadAffinityMask`]): it would take the thread
//!   off those cores, or put it on one processor of them.
//!
//!   A thread the card driver starts from the host's own side under Proton
//!   is not a Windows thread: it takes its creator's mask (Linux), which is
//!   all of the process's processors unless a bound thread created it. A host
//!   whose cores are all alike to the process binds nothing.
//! - `title`: the process is not bound, and a mask of console processors is
//!   translated: each console processor is one host core, taken in the
//!   host's order, and the thread may run on every hardware thread of the
//!   cores its mask names. (The call as it was put the five recording
//!   threads on two cores and a half on Windows, which numbers a core's two
//!   hardware threads next to each other: the other hardware thread of a
//!   recording thread's core busy for 76 to 84% of its running time, kernel
//!   traces.) A host that cannot give each console processor
//!   a core of its own gets no placement.
//! - `free`: nothing is bound and no mask is passed on.
#![allow(non_snake_case)]
// Title code calls this through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Mutex, OnceLock};

use crate::modules::files::host;
use crate::{HleModule, hle_export};

/// `GROUP_AFFINITY`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GroupAffinity {
    mask: usize,
    group: u16,
    reserved: [u16; 3],
}

/// Processors the console gives a title, numbered from 0.
const CONSOLE_PROCESSORS: usize = 14;

/// Why the host has no core for each console processor.
#[derive(Clone, Copy)]
enum NoCores {
    /// The host would not describe its cores.
    NotTold,
    /// Its processors are in more than one group: a thread's mask names
    /// processors of one group only.
    Groups,
    /// It has this many cores of its fastest kind, fewer than the console
    /// has processors.
    Few(usize),
}

/// The host's cores of its fastest kind in the host's order, as the mask of
/// each core's processors: the first [`CONSOLE_PROCESSORS`] of them, one
/// for each console processor.
fn cores() -> &'static Result<[u64; CONSOLE_PROCESSORS], NoCores> {
    static CORES: OnceLock<Result<[u64; CONSOLE_PROCESSORS], NoCores>> = OnceLock::new();
    CORES.get_or_init(|| {
        let cores = host_cores();
        match &cores {
            Ok(cores) => tracing::info!(
                "thread placement: a console processor is a host core; console processors 0 to {} are the host's \
                 processors {}",
                CONSOLE_PROCESSORS - 1,
                cores.iter().map(|&core| listed(core)).collect::<Vec<_>>().join(", ")
            ),
            Err(why) => tracing::info!(
                "thread placement: the host has no core for each of the console's {CONSOLE_PROCESSORS} processors \
                 ({}); the title's placement of its threads is not passed on",
                match why {
                    NoCores::NotTold => "it would not describe its cores".to_owned(),
                    NoCores::Groups => "its processors are in more than one group".to_owned(),
                    NoCores::Few(cores) => format!("it has {cores} cores of its fastest kind"),
                }
            ),
        }
        cores
    })
}

/// `RelationProcessorCore`.
const CORE: u32 = 0;
/// `RelationCache`.
const CACHE: u32 = 2;

/// The host's description of itself by `relation`
/// (`GetLogicalProcessorInformationEx`): of each entry, its bytes.
fn described(relation: u32) -> Option<Vec<Vec<u8>>> {
    let describe = host!("kernel32.dll", "GetLogicalProcessorInformationEx": extern "system" fn(u32, *mut u8, *mut u32) -> i32);
    let mut len = 0u32;
    describe(relation, std::ptr::null_mut(), &mut len);
    // (In 8-byte words: the entries hold 8-byte masks.)
    let mut words = vec![0u64; (len as usize).div_ceil(8)];
    if len == 0 || describe(relation, words.as_mut_ptr().cast(), &mut len) == 0 {
        return None;
    }
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).take(len as usize).collect();
    let mut entries = Vec::new();
    let mut at = 0;
    while at + 8 <= bytes.len() {
        let size = word(&bytes, at + 4, 4) as usize;
        if size < 8 || at + size > bytes.len() {
            return None;
        }
        if word(&bytes, at, 4) as u32 == relation {
            entries.push(bytes[at..at + size].to_vec());
        }
        at += size;
    }
    Some(entries)
}

/// The `n` bytes of `bytes` at `at` as a number.
fn word(bytes: &[u8], at: usize, n: usize) -> u64 {
    bytes[at..at + n].iter().rev().fold(0u64, |v, &b| v << 8 | u64::from(b))
}

/// The host's cores: of each, its efficiency class and its processors.
fn classed_cores() -> Result<Vec<(u8, u64)>, NoCores> {
    /// A `SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX` of a core with one group:
    /// relationship and size, flags, efficiency class, 20 reserved bytes,
    /// the group count at 30, the group's mask at 32 and its number at 40.
    const ENTRY: usize = 48;
    let mut found = Vec::new();
    for entry in described(CORE).ok_or(NoCores::NotTold)? {
        if entry.len() < ENTRY {
            return Err(NoCores::NotTold);
        }
        if word(&entry, 30, 2) != 1 || word(&entry, 40, 2) != 0 {
            return Err(NoCores::Groups);
        }
        found.push((entry[9], word(&entry, 32, 8)));
    }
    Ok(found)
}

/// The processors under the largest L3 cache(s), restricted to the fastest core class.
///
/// On symmetric multi-CCD CPUs, equally sized L3 domains would otherwise be
/// unioned and disable `fast` placement. Pick the lowest-numbered domain only
/// when it can provide all console processors; otherwise preserve the union.
fn largest_cache_mask(caches: &[(u64, u64)], fast: u64) -> u64 {
    let largest = caches
        .iter()
        .filter(|(_, mask)| *mask & fast != 0)
        .map(|(size, _)| *size)
        .max();
    let Some(largest) = largest else {
        return 0;
    };
    let mut masks: Vec<u64> = caches
        .iter()
        .filter(|(size, mask)| *size == largest && *mask & fast != 0)
        .map(|(_, mask)| *mask & fast)
        .collect();
    masks.sort_unstable();
    masks.dedup();
    masks.sort_unstable_by_key(|mask| mask.trailing_zeros());
    if masks.len() > 1
        && let Some(mask) = masks
            .iter()
            .copied()
            .find(|mask| mask.count_ones() >= CONSOLE_PROCESSORS as u32)
    {
        return mask;
    }
    masks.into_iter().fold(0, |all, mask| all | mask)
}

/// The host's better cores, as a mask of their processors: of its cores of
/// the fastest class, those under the largest third-level cache where cache
/// sizes differ, or one sufficiently large domain when equal-sized L3 caches
/// span multiple CCDs; otherwise all of that class. `None` where the host
/// does not describe its cores or has several processor groups.
fn better() -> Option<(u64, u64)> {
    /// A cache's entry: its level at 8, its size at 12, its processors'
    /// mask at 40 and their group at 48.
    const ENTRY: usize = 56;
    let cores = classed_cores().ok()?;
    let fastest = cores.iter().map(|core| core.0).max()?;
    let fast = cores.iter().filter(|core| core.0 == fastest).fold(0, |all, core| all | core.1);
    // (size, the processors under it) of each third-level cache over them.
    let caches: Vec<(u64, u64)> = described(CACHE)
        .unwrap_or_default()
        .iter()
        .filter(|entry| entry.len() >= ENTRY && entry[8] == 3 && word(entry, 48, 2) == 0)
        .map(|entry| (word(entry, 12, 4), word(entry, 40, 8)))
        .filter(|cache| cache.1 & fast != 0)
        .collect();
    let under = largest_cache_mask(&caches, fast);
    let preferred = if under & fast != 0 { under & fast } else { fast };
    // A second equal-class cache domain is not an efficiency core.
    Some((preferred, fast))
}

/// What `LARP_CORES` asks for (the module's text).
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Fast,
    Title,
    Free,
}

/// The mode, read when first asked ([`start`]).
fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var("LARP_CORES").as_deref().map(str::trim) {
            Ok("title") => Mode::Title,
            Ok("free") => Mode::Free,
            Ok("fast") | Err(_) => Mode::Fast,
            Ok(other) => {
                tracing::warn!("thread placement: LARP_CORES={other} is none of fast, title and free; fast is used");
                Mode::Fast
            }
        };
        if mode == Mode::Free {
            tracing::info!("thread placement: LARP_CORES=free; nothing is bound");
        }
        mode
    })
}

/// Reads the mode and, in [`Mode::Fast`], which processors threads are
/// bound to, and has the layer's frame threads bound as they start. Called
/// once, before any title code runs.
pub fn start() {
    if let Some(mask) = bound_to() {
        larp_gpu::set_frame_threads(mask.count_ones() as usize);
        larp_gpu::on_frame_thread(frame_thread);
        let bg_count = background_ecores_count();
        larp_gpu::set_background_ecores(bg_count);
        if background_ecores_mask().is_some() {
            larp_gpu::on_background_thread(bind_background_ecores);
            larp_gpu::on_translator_thread(prefer_translator_ecores);
        }
        #[cfg(feature = "diagnostics")]
        larp_gpu::on_report(report);
    }
}

/// Policy for `LARP_HYBRID_SOFT_PCORES`: whether narrow P-core hybrid pools
/// (such as 6P/6T SMT-off + 8E Alder Lake) use Windows 10/11 soft CpuSet
/// preference (`SetThreadSelectedCpuSets`) instead of hard affinity, letting
/// Windows Thread Director keep hot title/render threads on P-cores while
/// overflowing excess runnable threads onto shared-L3 E-cores rather than
/// starving in the P-core ready queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SoftPcoreMode {
    Auto,
    On,
    Off,
}

impl SoftPcoreMode {
    fn parse(raw: Option<&str>) -> Self {
        match raw.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
            Some("1" | "on" | "true") => Self::On,
            Some("0" | "off" | "false" | "hard") => Self::Off,
            None | Some("" | "auto") => Self::Auto,
            Some(other) => {
                tracing::warn!("thread placement: LARP_HYBRID_SOFT_PCORES={other} is unrecognized; using auto");
                Self::Auto
            }
        }
    }
}

fn should_use_soft_pcores(bound_count: u32, spare_count: u32, mode: SoftPcoreMode) -> bool {
    match mode {
        SoftPcoreMode::On => bound_count > 0 && spare_count > 0,
        SoftPcoreMode::Off => false,
        // Hard-pinning ~20+ title & frame threads onto <=8 logical P-cores
        // (e.g. 6P/6T SMT-off + 8E) causes severe P-core ready-queue starvation
        // while >=4 physical E-cores on the same L3 sit idle.
        SoftPcoreMode::Auto => bound_count > 0 && bound_count <= 8 && spare_count >= 4,
    }
}

fn soft_pcore_mode() -> SoftPcoreMode {
    static MODE: OnceLock<SoftPcoreMode> = OnceLock::new();
    *MODE.get_or_init(|| SoftPcoreMode::parse(std::env::var("LARP_HYBRID_SOFT_PCORES").ok().as_deref()))
}

/// Parses `SYSTEM_CPU_SET_INFORMATION` entries into `(logical_processor_index, id)`
/// pairs for processor group 0.
fn parse_cpu_sets(bytes: &[u8]) -> Vec<(u8, u32)> {
    const TYPE_CPU_SET: u32 = 0;
    const MIN_ENTRY: usize = 16;
    let mut out = Vec::new();
    let mut at = 0usize;
    while at + 8 <= bytes.len() {
        let size = word(bytes, at, 4) as usize;
        if size < MIN_ENTRY || at + size > bytes.len() {
            break;
        }
        let kind = word(bytes, at + 4, 4) as u32;
        if kind == TYPE_CPU_SET {
            let id = word(bytes, at + 8, 4) as u32;
            let group = word(bytes, at + 12, 2);
            let lp = bytes[at + 14];
            if group == 0 && lp < 64 {
                out.push((lp, id));
            }
        }
        at += size;
    }
    out
}

/// Maps a group-0 logical processor bitmask to its Windows `CpuSetId` list.
fn cpu_set_ids_for_mask(sets: &[(u8, u32)], mask: u64) -> Vec<u32> {
    let mut ids: Vec<(u8, u32)> = sets
        .iter()
        .copied()
        .filter(|&(lp, _)| lp < 64 && (mask >> lp) & 1 == 1)
        .collect();
    ids.sort_unstable_by_key(|&(lp, _)| lp);
    ids.into_iter().map(|(_, id)| id).collect()
}

/// Queries the host's group-0 `SYSTEM_CPU_SET_INFORMATION` once (`None` on hosts
/// without `GetSystemCpuSetInformation` or `SetThreadSelectedCpuSets`).
fn system_cpu_sets() -> &'static [(u8, u32)] {
    static SETS: OnceLock<Vec<(u8, u32)>> = OnceLock::new();
    SETS.get_or_init(|| {
        type GetCpuSetsFn = extern "system" fn(*mut u8, u32, *mut u32, *mut c_void, u32) -> i32;
        let Some(addr) = crate::host::function("kernel32.dll", "GetSystemCpuSetInformation") else {
            return Vec::new();
        };
        // SAFETY: `kernel32.dll!GetSystemCpuSetInformation` has this signature.
        let query: GetCpuSetsFn = unsafe { std::mem::transmute::<usize, GetCpuSetsFn>(addr) };
        let mut needed = 0u32;
        query(std::ptr::null_mut(), 0, &mut needed, std::ptr::null_mut(), 0);
        if needed == 0 {
            return Vec::new();
        }
        let mut buf = vec![0u8; needed as usize];
        if query(buf.as_mut_ptr(), needed, &mut needed, std::ptr::null_mut(), 0) == 0 {
            return Vec::new();
        }
        buf.truncate(needed as usize);
        parse_cpu_sets(&buf)
    })
}

/// Applies Windows 10/11 soft `CpuSet` preference (`SetThreadSelectedCpuSets`) to `thread`.
fn set_thread_selected_cpu_sets(thread: *mut c_void, ids: &[u32]) -> bool {
    if ids.is_empty() {
        return false;
    }
    type SetCpuSetsFn = extern "system" fn(*mut c_void, *const u32, u32) -> i32;
    static FN: OnceLock<Option<usize>> = OnceLock::new();
    let Some(addr) = *FN.get_or_init(|| crate::host::function("kernel32.dll", "SetThreadSelectedCpuSets")) else {
        return false;
    };
    // SAFETY: `kernel32.dll!SetThreadSelectedCpuSets` has this signature; `ids` is valid for `ids.len()`.
    let set: SetCpuSetsFn = unsafe { std::mem::transmute::<usize, SetCpuSetsFn>(addr) };
    set(thread, ids.as_ptr(), ids.len() as u32) != 0
}

static PCORE_CPU_SETS: OnceLock<Vec<u32>> = OnceLock::new();
static ECORE_CPU_SETS: OnceLock<Vec<u32>> = OnceLock::new();

fn pcore_soft_cpu_sets() -> Option<&'static [u32]> {
    PCORE_CPU_SETS.get().filter(|ids| !ids.is_empty()).map(Vec::as_slice)
}

fn ecore_soft_cpu_sets() -> Option<&'static [u32]> {
    ECORE_CPU_SETS.get().filter(|ids| !ids.is_empty()).map(Vec::as_slice)
}

/// Softly steers deferred command-list translator threads onto E-cores via
/// `SetThreadSelectedCpuSets`: keeps them off P-cores while title threads are
/// recording, while still letting Windows overflow boosted translators onto
/// idle P-cores once submission waits on them.
pub(crate) fn prefer_translator_ecores() {
    let Some(ids) = ecore_soft_cpu_sets() else { return };
    if !set_thread_selected_cpu_sets(current_thread(), ids) {
        tracing::debug!("thread placement: soft E-core CpuSet request for translator declined");
        return;
    }
    static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !LOGGED.swap(true, Relaxed) {
        let mask = BACKGROUND_MASK.load(Relaxed);
        tracing::info!(
            ecores = listed(mask),
            count = ids.len(),
            "thread placement: deferred list translators prefer E-cores via soft CpuSets (overflow to idle P-cores allowed)"
        );
    }
}

static BACKGROUND_MASK: AtomicU64 = AtomicU64::new(0);
fn spare_cores(allowed: u64, fast: u64) -> u64 {
    let slow = allowed & !fast;
    if slow.count_ones() >= 4 && (allowed & fast).count_ones() >= 4 { slow } else { 0 }
}

fn background_ecores_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_BG_ECORES").ok().as_deref().map(str::trim),
            Some("0" | "off" | "false" | "OFF" | "FALSE")
        )
    })
}

fn background_ecores_mask() -> Option<usize> {
    if !background_ecores_enabled() {
        return None;
    }
    let bg = BACKGROUND_MASK.load(Relaxed);
    if bg.count_ones() >= 4 {
        Some(bg as usize)
    } else {
        None
    }
}

/// Number of background E-cores available for offload (0 when disabled or non-hybrid).
pub(crate) fn background_ecores_count() -> usize {
    background_ecores_mask().map_or(0, |m| m.count_ones() as usize)
}

/// Binds (`ecores_only = true`) or unbinds (`false`) the current background worker
/// thread onto non-frame E-cores so background decompression/compiles never preempt
/// P-core title/render threads on hybrid CPUs (e.g. i5-14600KF 6P+8E).
pub(crate) fn bind_background_ecores(ecores_only: bool) {
    let Some(bg_mask) = background_ecores_mask() else { return };
    // Restore the worker's original affinity on bulk loads. Its inherited
    // mask may be narrower than the process-wide mask.
    thread_local! { static OLD: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }
    let previous = OLD.get();
    if ecores_only == (previous != 0) { return; }
    let set = host!("kernel32.dll", "SetThreadAffinityMask": extern "system" fn(*mut c_void, usize) -> usize);
    let old = set(current_thread(), if ecores_only { bg_mask } else { previous });
    if old == 0 {
        tracing::debug!("thread placement: background affinity request declined");
        return;
    }
    OLD.set(if ecores_only { old } else { 0 });
    static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if ecores_only && !LOGGED.swap(true, Relaxed) {
        tracing::info!(
            ecores = listed(bg_mask as u64),
            count = bg_mask.count_ones(),
            "thread placement: background decompression & in-world pipeline workers offloaded to E-cores (LARP_BG_ECORES=1)"
        );
    }
}

/// The processors the title's threads and the layer's frame threads are
/// bound to (the module's text): in [`Mode::Fast`] the host's better cores
/// within the process's processors, where they are fewer than those;
/// otherwise none, and nothing is bound.
fn bound_to() -> Option<usize> {
    static BOUND: OnceLock<Option<usize>> = OnceLock::new();
    *BOUND.get_or_init(|| if mode() == Mode::Fast { chosen() } else { None })
}

fn chosen() -> Option<usize> {
    let process = host!("kernel32.dll", "GetCurrentProcess": extern "system" fn() -> *mut c_void)();
    let get = host!("kernel32.dll", "GetProcessAffinityMask": extern "system" fn(*mut c_void, *mut usize, *mut usize) -> i32);
    let (mut allowed, mut system) = (0usize, 0usize);
    if get(process, &mut allowed, &mut system) == 0 {
        tracing::warn!("thread placement: the host would not say the process's processors; nothing is bound");
        return None;
    }
    let Some((better, fast)) = better() else {
        tracing::info!("thread placement: the host does not describe its cores in one group; nothing is bound");
        return None;
    };
    // (Inside what the process was started with.)
    let wanted = better & allowed as u64;
    if wanted == 0 || wanted == allowed as u64 {
        tracing::info!(
            processors = listed(allowed as u64),
            "thread placement: the host's cores are all alike to the process; nothing is bound"
        );
        return None;
    }
    let spare = spare_cores(allowed as u64, fast);
    BACKGROUND_MASK.store(spare, Relaxed);
    let sets = system_cpu_sets();
    if !sets.is_empty() {
        if spare.count_ones() >= 4 {
            let eids = cpu_set_ids_for_mask(sets, spare);
            if !eids.is_empty() {
                let _ = ECORE_CPU_SETS.set(eids);
            }
        }
        if should_use_soft_pcores(wanted.count_ones(), spare.count_ones(), soft_pcore_mode()) {
            let pids = cpu_set_ids_for_mask(sets, wanted);
            if !pids.is_empty() {
                let _ = PCORE_CPU_SETS.set(pids);
            }
        }
    }
    let strategy = if pcore_soft_cpu_sets().is_some() { "soft-cpusets" } else { "hard-affinity" };
    tracing::info!(
        bound = listed(wanted),
        free = listed(allowed as u64),
        background = ?background_ecores_mask().map(|m| listed(m as u64)),
        strategy,
        "thread placement: selected title and background processors"
    );
    Some(wanted as usize)
}

/// Whose a bound thread is.
#[derive(Clone, Copy)]
enum Side {
    Title,
    Layer,
}

/// Threads bound so far: the title's, the layer's frame threads; and binds
/// the host refused.
static BOUND_THREADS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Binds `thread` to [`bound_to`]'s processors, if any. On narrow hybrid P-core
/// pools (`<=8` logical P-cores + `>=4` E-cores, unless `LARP_HYBRID_SOFT_PCORES=0`),
/// uses soft Windows `SetThreadSelectedCpuSets` so hot threads run on P-cores
/// while excess runnable threads spill onto shared-L3 E-cores instead of starving.
fn bind(thread: *mut c_void, side: Side) {
    let Some(mask) = bound_to() else { return };
    if let Some(ids) = pcore_soft_cpu_sets()
        && set_thread_selected_cpu_sets(thread, ids)
    {
        BOUND_THREADS[side as usize].fetch_add(1, Relaxed);
        return;
    }
    let set = host!("kernel32.dll", "SetThreadAffinityMask": extern "system" fn(*mut c_void, usize) -> usize);
    if set(thread, mask) == 0 {
        if BOUND_THREADS[2].fetch_add(1, Relaxed) == 0 {
            tracing::warn!(
                error = %std::io::Error::last_os_error(),
                "thread placement: the host refused to bind a thread; it runs on all of the process's processors"
            );
        }
        return;
    }
    BOUND_THREADS[side as usize].fetch_add(1, Relaxed);
}

fn current_thread() -> *mut c_void {
    host!("kernel32.dll", "GetCurrentThread": extern "system" fn() -> *mut c_void)()
}

/// Binds the calling thread, one that runs title code, where the title's
/// threads run and sets the console's floating-point mode. Called first by such a thread.
pub fn title_thread() {
    console_float_mode();
    bind(current_thread(), Side::Title);
}

/// MXCSR's flush-to-zero (results) and denormals-are-zero (inputs) bits.
#[cfg(target_arch = "x86_64")]
const FTZ_DAZ: u32 = 0x8000 | 0x0040;

/// Whether title threads get [`FTZ_DAZ`]: on unless `LARP_DENORMALS=keep`.
fn flush_denormals() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let keep = std::env::var("LARP_DENORMALS").is_ok_and(|v| v.trim().eq_ignore_ascii_case("keep"));
        tracing::info!(
            flush = !keep,
            "title threads: denormal floats flushed to zero as on the console (LARP_DENORMALS=keep turns it off)"
        );
        !keep
    })
}

/// Enables the console's denormal handling to avoid slow subnormal arithmetic
/// in the title's mixer and the XMA decoder.
pub(crate) fn console_float_mode() {
    if !flush_denormals() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        let mut csr = 0u32;
        // SAFETY: reads and writes this thread's SSE control word; only the
        // two denormal bits change.
        unsafe {
            std::arch::asm!("stmxcsr [{}]", in(reg) &raw mut csr, options(nostack));
            csr |= FTZ_DAZ;
            std::arch::asm!("ldmxcsr [{}]", in(reg) &raw const csr, options(nostack));
        }
    }
}

/// A title thread's start routine and its parameter, for [`title_start`].
struct Start {
    start: extern "system" fn(*mut c_void) -> u32,
    parameter: *mut c_void,
}

/// Where a title image's new thread starts: the console's floating point
/// mode first, then the title's own start routine.
extern "system" fn title_start(start: *mut c_void) -> u32 {
    // SAFETY: made by `CreateThread` below with `Box::into_raw`, for this
    // thread alone.
    let Start { start, parameter } = *unsafe { Box::from_raw(start.cast::<Start>()) };
    console_float_mode();
    start(parameter)
}

/// Binds a thread of the layer's that does a frame's work (`larp_gpu::on_frame_thread`).
fn frame_thread() {
    bind(current_thread(), Side::Layer);
}

/// The report's line, when threads were bound since the last one.
#[cfg(feature = "diagnostics")]
fn report() {
    static SAID: Mutex<[u64; 3]> = Mutex::new([0; 3]);
    let now: [u64; 3] = std::array::from_fn(|i| BOUND_THREADS[i].load(Relaxed));
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if *said == now {
        return;
    }
    *said = now;
    tracing::debug!(
        "thread placement: bound to the better cores so far: {} title threads, {} of the layer's frame threads; \
         {} binds refused",
        now[0],
        now[1],
        now[2]
    );
}

/// `CREATE_SUSPENDED`.
const CREATE_SUSPENDED: u32 = 4;

/// A title image's new thread, bound where the title's threads run (the
/// module's text) before it runs: created suspended, bound, then let go
/// unless the title asked for it suspended.
pub extern "system" fn CreateThread(
    attributes: *const c_void,
    stack: usize,
    start: *const c_void,
    parameter: *mut c_void,
    flags: u32,
    id: *mut u32,
) -> *mut c_void {
    let create = host!("kernel32.dll", "CreateThread": extern "system" fn(*const c_void, usize, *const c_void, *mut c_void, u32, *mut u32) -> *mut c_void);
    let (start, parameter, wrapped) = if !start.is_null() && flush_denormals() {
        // SAFETY: the title passes a thread start routine with this signature.
        let routine = unsafe { std::mem::transmute::<*const c_void, extern "system" fn(*mut c_void) -> u32>(start) };
        let wrapped = Box::into_raw(Box::new(Start { start: routine, parameter }));
        (title_start as *const c_void, wrapped.cast::<c_void>(), Some(wrapped))
    } else {
        (start, parameter, None)
    };
    let bind_before_start = bound_to().is_some();
    let host_flags = if bind_before_start { flags | CREATE_SUSPENDED } else { flags };
    let thread = create(attributes, stack, start, parameter, host_flags, id);
    if thread.is_null() {
        if let Some(wrapped) = wrapped {
            // SAFETY: Windows did not create a thread to take ownership.
            drop(unsafe { Box::from_raw(wrapped) });
        }
    } else if bind_before_start {
        bind(thread, Side::Title);
        if flags & CREATE_SUSPENDED == 0 {
            host!("kernel32.dll", "ResumeThread": extern "system" fn(*mut c_void) -> u32)(thread);
        }
    }
    thread
}

/// A title image's mask for a thread: in [`Mode::Fast`] not passed on (the
/// module's text; the answer is the mask the thread is taken to have, the
/// better cores); in the other modes the host's call as it is.
pub extern "system" fn SetThreadAffinityMask(thread: *mut c_void, mask: usize) -> usize {
    static SAID: std::sync::Once = std::sync::Once::new();
    match bound_to() {
        Some(bound) => {
            SAID.call_once(|| {
                tracing::debug!(
                    asked = listed(mask as u64),
                    "thread placement: a title image places a thread with SetThreadAffinityMask; not passed on"
                )
            });
            bound
        }
        None => host!("kernel32.dll", "SetThreadAffinityMask": extern "system" fn(*mut c_void, usize) -> usize)(thread, mask),
    }
}

fn host_cores() -> Result<[u64; CONSOLE_PROCESSORS], NoCores> {
    // (efficiency class, the core's processors)
    let found = classed_cores()?;
    // On a host with two kinds of core, the faster kind (the higher class).
    let fastest = found.iter().map(|core| core.0).max().ok_or(NoCores::NotTold)?;
    let mut masks: Vec<u64> = found.iter().filter(|core| core.0 == fastest && core.1 != 0).map(|core| core.1).collect();
    masks.sort_unstable_by_key(|mask| mask.trailing_zeros());
    if masks.len() < CONSOLE_PROCESSORS {
        return Err(NoCores::Few(masks.len()));
    }
    Ok(std::array::from_fn(|k| masks[k]))
}

/// The processors of `mask` as text: "8-12", "0-7, 13".
fn listed(mask: u64) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut n = 0;
    while n < 64 {
        if mask >> n & 1 == 0 {
            n += 1;
            continue;
        }
        let first = n;
        while n < 64 && mask >> n & 1 == 1 {
            n += 1;
        }
        out.push(if n - 1 == first { format!("{first}") } else { format!("{first}-{}", n - 1) });
    }
    out.join(", ")
}

/// What the layer does with a mask the title places a thread with, in
/// [`Mode::Title`].
enum Placed {
    /// A mask of console processors: these host processors.
    Host(u64),
    /// A mask of console processors on a host with no core for each: the
    /// thread is not placed.
    Dropped,
    /// Not console processors (no processor, or one past the console's:
    /// the title's mask of "all", which it makes from the host's own
    /// count): to the host as it is.
    AsItIs,
}

fn placed(mask: u64) -> Placed {
    if mask == 0 || mask >> CONSOLE_PROCESSORS != 0 {
        return Placed::AsItIs;
    }
    match cores() {
        Ok(cores) => Placed::Host(
            (0..CONSOLE_PROCESSORS).filter(|k| mask >> k & 1 == 1).fold(0, |host, k| host | cores[k]),
        ),
        Err(_) => Placed::Dropped,
    }
}

/// Says each mask of console processors the title places threads with once,
/// with what became of it.
fn said(mask: u64, host: Option<u64>, done: bool) {
    static SAID: Mutex<Vec<u64>> = Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.contains(&mask) {
        return;
    }
    said.push(mask);
    match host {
        Some(host) => tracing::debug!(
            console = listed(mask),
            host = listed(host),
            accepted = done,
            "thread placement: the title places a thread on console processors; it runs on the host's"
        ),
        None => tracing::debug!(console = listed(mask), "thread placement: the title places a thread on console processors; not passed on"),
    }
}

/// The title's placement of a thread: not passed on, or translated from the
/// console's processors to the host's, by the mode (the module's text).
pub extern "system" fn SetThreadGroupAffinity(
    thread: *mut c_void,
    affinity: *const GroupAffinity,
    previous: *mut GroupAffinity,
) -> i32 {
    let set = host!("kernel32.dll", "SetThreadGroupAffinity": extern "system" fn(*mut c_void, *const GroupAffinity, *mut GroupAffinity) -> i32);
    if affinity.is_null() {
        return set(thread, affinity, previous);
    }
    // SAFETY: the title passes a `GROUP_AFFINITY`.
    let asked = unsafe { affinity.read_unaligned() };
    let placed = if mode() == Mode::Title { placed(asked.mask as u64) } else { Placed::Dropped };
    match placed {
        Placed::AsItIs => set(thread, affinity, previous),
        Placed::Host(mask) => {
            // (The group as the title has it: it reads the thread's own
            // first, and the cores are all of group 0.)
            let host = GroupAffinity { mask: mask as usize, ..asked };
            let done = set(thread, &host, previous);
            said(asked.mask as u64, Some(mask), done != 0);
            done
        }
        Placed::Dropped => {
            said(asked.mask as u64, None, true);
            if previous.is_null() {
                return 1;
            }
            // What the thread has, as the call would have told it.
            let get = host!("kernel32.dll", "GetThreadGroupAffinity": extern "system" fn(*mut c_void, *mut GroupAffinity) -> i32);
            get(thread, previous)
        }
    }
}

/// Effective logical processor count available to title and frame threads
/// (the bound P-core / L3-domain pool when `LARP_CORES=fast` binds, else total
/// logical processors).
pub fn effective_frame_threads() -> usize {
    bound_to()
        .map(|m| m.count_ones() as usize)
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(8, |n| n.get()))
}

/// Caps title thread priority requests on 6-core/12-thread and smaller CPUs
/// (`LARP_TITLE_PRIORITY_MAX`, default `1` = `THREAD_PRIORITY_ABOVE_NORMAL` on
/// <=12 logical processors, unclamped on larger CPUs; MiniXS #501).
fn title_priority_max() -> Option<i32> {
    static MAX: OnceLock<Option<i32>> = OnceLock::new();
    *MAX.get_or_init(|| {
        if let Ok(raw) = std::env::var("LARP_TITLE_PRIORITY_MAX") {
            let s = raw.trim();
            if s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("none") {
                return None;
            }
            if let Ok(v) = s.parse::<i32>() {
                tracing::info!(max_priority = v, "title thread priority cap set via LARP_TITLE_PRIORITY_MAX");
                return Some(v.clamp(-2, 15));
            }
        }
        let logical = effective_frame_threads();
        if logical <= 12 {
            tracing::info!(
                max_priority = 1,
                logical,
                "title thread priority capped at ABOVE_NORMAL (+1) on <=12T bound/logical pool (MiniXS #501; LARP_TITLE_PRIORITY_MAX=off disables)"
            );
            Some(1)
        } else {
            None
        }
    })
}

fn recording_opt_in(value: Option<&str>) -> bool {
    value.is_some_and(|s| {
        let s = s.trim();
        s == "1" || s.eq_ignore_ascii_case("on") || s.eq_ignore_ascii_case("true")
    })
}

/// Opt-in pending timing on this runtime. Adapted from ka1qux/clancy-larp
/// 9be9ccf (GPL-3.0-or-later). Here list resets can be replayed by helpers,
/// so the runner scopes the boost to the title's actual render phases.
pub fn recording_priority_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| recording_opt_in(std::env::var("LARP_RECORD_PRIORITY").ok().as_deref()))
}

/// Preserve the title's priority cap and any priority change during a phase.
/// In particular, a serial phase can run on a thread with other duties.
pub fn with_recording_priority<T>(record: impl FnOnce() -> T) -> T {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadPriority, SetThreadPriority};
    if !recording_priority_enabled() {
        return record();
    }
    // SAFETY: the pseudo-handle is used synchronously on the calling thread.
    let thread = unsafe { GetCurrentThread() };
    record_at_priority(
        title_priority_max(),
        || unsafe { GetThreadPriority(thread) },
        |priority| unsafe { SetThreadPriority(thread, priority) != 0 },
        record,
    )
}

fn record_at_priority<T>(
    cap: Option<i32>,
    get: impl Fn() -> i32,
    set: impl Fn(i32) -> bool,
    record: impl FnOnce() -> T,
) -> T {
    use windows_sys::Win32::System::Threading::THREAD_PRIORITY_HIGHEST;
    let target = cap.map_or(THREAD_PRIORITY_HIGHEST, |max| max.min(THREAD_PRIORITY_HIGHEST));
    let before = get();
    // GetThreadPriority returns i32::MAX on failure, which also skips the raise.
    if before >= target || !set(target) {
        return record();
    }
    struct Restore<F: Fn()>(F);
    impl<F: Fn()> Drop for Restore<F> {
        fn drop(&mut self) {
            (self.0)();
        }
    }
    let _restore = Restore(|| {
        if get() == target && !set(before) {
            static WARNED: OnceLock<()> = OnceLock::new();
            WARNED.get_or_init(|| tracing::warn!("thread placement: could not restore priority after recording"));
        }
    });
    record()
}

/// Clamps non-realtime title `SetThreadPriority` requests to [`title_priority_max`]
/// so high-priority Xbox worker threads cannot starve D3D12/submit threads on 6C/12T,
/// while ALWAYS preserving `THREAD_PRIORITY_TIME_CRITICAL` (`>= 15`) so the title's
/// real-time audio mixer never drops below audio priority (fixes v0.5.0 audio crackle).
pub extern "system" fn SetThreadPriority(thread: *mut c_void, priority: i32) -> i32 {
    const THREAD_PRIORITY_TIME_CRITICAL: i32 = 15;
    let clamped = if priority >= THREAD_PRIORITY_TIME_CRITICAL {
        priority
    } else {
        match title_priority_max() {
            Some(max_p) if priority > max_p => max_p,
            _ => priority,
        }
    };
    host!("kernel32.dll", "SetThreadPriority": extern "system" fn(*mut c_void, i32) -> i32)(thread, clamped)
}

/// Keeps Windows wake boosts active when the title tries to disable them.
pub extern "system" fn SetProcessPriorityBoost(process: *mut c_void, disable: i32) -> i32 {
    static KEEP: OnceLock<bool> = OnceLock::new();
    let keep = *KEEP.get_or_init(|| {
        !std::env::var("LARP_PRIORITY_BOOST")
            .is_ok_and(|value| value.trim() == "0" || value.trim().eq_ignore_ascii_case("allow"))
    });
    if keep && disable != 0 {
        tracing::debug!("priority boost: kept Windows wake boosts enabled");
        return 1;
    }
    host!("kernel32.dll", "SetProcessPriorityBoost": extern "system" fn(*mut c_void, i32) -> i32)(process, disable)
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "placement",
        dlls: &[
            "kernel32.dll",
            "kernelbase.dll",
            "api-ms-win-core-processtopology-*",
            "api-ms-win-core-processthreads-*",
        ],
        exports: vec![
            hle_export!(SetThreadGroupAffinity),
            hle_export!(SetThreadAffinityMask),
            hle_export!(CreateThread),
            hle_export!(SetThreadPriority),
            hle_export!(SetProcessPriorityBoost),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::{CONSOLE_PROCESSORS, largest_cache_mask};

    #[test]
    fn recording_priority_requires_explicit_opt_in() {
        for value in [None, Some("0"), Some("off"), Some("false"), Some("other")] {
            assert!(!super::recording_opt_in(value));
        }
        for value in [" 1 ", "ON", "true"] {
            assert!(super::recording_opt_in(Some(value)));
        }
    }

    #[test]
    fn recording_priority_respects_title_cap_and_restores_after_nested_phases() {
        use std::cell::Cell;
        for (cap, expected) in [(None, 2), (Some(15), 2), (Some(1), 1), (Some(0), 0), (Some(-2), -2)] {
            let priority = Cell::new(-2);
            let writes = Cell::new(0);
            let get = || priority.get();
            let set = |p| {
                priority.set(p);
                writes.set(writes.get() + 1);
                true
            };
            let result = super::record_at_priority(cap, get, set, || {
                assert_eq!(get(), expected);
                let nested = super::record_at_priority(cap, get, set, get);
                assert_eq!(get(), expected);
                nested
            });
            assert_eq!(result, expected);
            assert_eq!(get(), -2);
            assert_eq!(writes.get(), if expected == -2 { 0 } else { 2 });
        }
    }

    #[test]
    fn recording_priority_leaves_higher_priorities_and_failed_calls_alone() {
        for existing in [2, 15, i32::MAX] {
            let result = super::record_at_priority(None, || existing, |_| panic!("unexpected write"), || 42);
            assert_eq!(result, 42);
        }
        let result = super::record_at_priority(
            None,
            || 0,
            |p| {
                assert_eq!(p, 2);
                false
            },
            || 42,
        );
        assert_eq!(result, 42);
    }

    #[test]
    fn recording_priority_preserves_a_change_during_the_phase() {
        use std::cell::Cell;
        for changed in [-1, 1, 15, i32::MAX] {
            let priority = Cell::new(0);
            super::record_at_priority(
                None,
                || priority.get(),
                |p| {
                    priority.set(p);
                    true
                },
                || {
                    assert_eq!(priority.get(), 2);
                    priority.set(changed);
                },
            );
            assert_eq!(priority.get(), changed);
        }
    }

    #[test]
    fn background_affinity_respects_classes_and_process_restrictions() {
        assert_eq!(super::spare_cores(0xffff, 0x0fff), 0xf000);
        assert_eq!(super::spare_cores(0x7fff, 0x0fff), 0);
        assert_eq!(super::spare_cores(0xffff, 0xffff), 0);
        assert_eq!(super::spare_cores(0xf001, 0x0fff), 0);
    }

    #[test]
    fn symmetric_l3_domains_choose_one_console_sized_domain() {
        let first = 0xffff;
        let second = 0xffff_0000;
        assert_eq!(
            largest_cache_mask(&[(32, second), (32, first)], first | second),
            first
        );
    }

    #[test]
    fn symmetric_l3_domains_smaller_than_console_keep_the_union() {
        let first = 0x0fff;
        let second = 0x0fff_0000;
        assert_eq!(
            largest_cache_mask(&[(32, first), (32, second)], first | second),
            first | second
        );
    }

    #[test]
    fn symmetric_l3_tie_uses_the_exact_console_processor_threshold() {
        let fourteen = (1u64 << CONSOLE_PROCESSORS) - 1;
        let second_fourteen = fourteen << 16;
        assert_eq!(
            largest_cache_mask(
                &[(32, second_fourteen), (32, fourteen)],
                fourteen | second_fourteen
            ),
            fourteen
        );

        let thirteen = (1u64 << (CONSOLE_PROCESSORS - 1)) - 1;
        let second_thirteen = thirteen << 16;
        assert_eq!(
            largest_cache_mask(
                &[(32, second_thirteen), (32, thirteen)],
                thirteen | second_thirteen
            ),
            thirteen | second_thirteen
        );
    }

    #[test]
    fn unequal_l3_sizes_keep_the_largest_domain() {
        let first = 0xffff;
        let second = 0xffff_0000;
        assert_eq!(
            largest_cache_mask(&[(32, first), (96, second)], first | second),
            second
        );
    }

    #[test]
    fn a_single_largest_l3_domain_keeps_existing_selection() {
        let larger_cache = 0x0fff;
        let smaller_cache = 0xffff_0000;
        assert_eq!(
            largest_cache_mask(
                &[(96, larger_cache), (32, smaller_cache)],
                larger_cache | smaller_cache
            ),
            larger_cache
        );
    }

    #[test]
    fn selected_l3_mask_is_limited_to_the_fastest_class() {
        let first = 0xffff;
        let fastest = 0x00ff;
        assert_eq!(largest_cache_mask(&[(96, first)], fastest), fastest);
    }

    #[test]
    fn no_l3_cache_data_returns_an_empty_mask() {
        assert_eq!(largest_cache_mask(&[], u64::MAX), 0);
    }

    #[test]
    fn hybrid_soft_pcores_activates_on_narrow_pcore_pools_and_honors_overrides() {
        use super::{SoftPcoreMode, should_use_soft_pcores};
        // 6P/6T SMT-off + 8E (i7-12700H): auto enables soft P-core preference.
        assert!(should_use_soft_pcores(6, 8, SoftPcoreMode::Auto));
        // 8P/8T SMT-off + 8E: auto enables soft P-core preference.
        assert!(should_use_soft_pcores(8, 8, SoftPcoreMode::Auto));
        // 6P/12T SMT-on + 8E: auto keeps hard affinity (12 P-threads fit title pool).
        assert!(!should_use_soft_pcores(12, 8, SoftPcoreMode::Auto));
        // Fewer than 4 spare E-cores: stay hard.
        assert!(!should_use_soft_pcores(6, 2, SoftPcoreMode::Auto));
        // Explicit overrides.
        assert!(!should_use_soft_pcores(6, 8, SoftPcoreMode::Off));
        assert!(should_use_soft_pcores(12, 8, SoftPcoreMode::On));
        assert!(!should_use_soft_pcores(6, 0, SoftPcoreMode::On));
        assert_eq!(SoftPcoreMode::parse(None), SoftPcoreMode::Auto);
        assert_eq!(SoftPcoreMode::parse(Some("auto")), SoftPcoreMode::Auto);
        assert_eq!(SoftPcoreMode::parse(Some("1")), SoftPcoreMode::On);
        assert_eq!(SoftPcoreMode::parse(Some("off")), SoftPcoreMode::Off);
        assert_eq!(SoftPcoreMode::parse(Some("hard")), SoftPcoreMode::Off);
    }

    #[test]
    fn cpu_set_parser_extracts_group0_ids_and_filters_by_mask() {
        let mut buf = Vec::new();
        let push = |out: &mut Vec<u8>, kind: u32, id: u32, group: u16, lp: u8| {
            let mut entry = [0u8; 32];
            entry[0..4].copy_from_slice(&32u32.to_le_bytes());
            entry[4..8].copy_from_slice(&kind.to_le_bytes());
            entry[8..12].copy_from_slice(&id.to_le_bytes());
            entry[12..14].copy_from_slice(&group.to_le_bytes());
            entry[14] = lp;
            out.extend_from_slice(&entry);
        };
        push(&mut buf, 0, 0x102, 0, 2);
        push(&mut buf, 0, 0x100, 0, 0);
        push(&mut buf, 0, 0x106, 0, 6);
        push(&mut buf, 0, 0x200, 1, 0); // group 1 ignored
        push(&mut buf, 1, 0x300, 0, 1); // non-CpuSet ignored
        let parsed = super::parse_cpu_sets(&buf);
        assert_eq!(parsed, vec![(2, 0x102), (0, 0x100), (6, 0x106)]);
        // P-cores 0..5 -> sorted by logical processor index.
        assert_eq!(super::cpu_set_ids_for_mask(&parsed, 0x3f), vec![0x100, 0x102]);
        // E-cores 6..13.
        assert_eq!(super::cpu_set_ids_for_mask(&parsed, 0x3fc0), vec![0x106]);
    }

    #[cfg(windows)]
    #[test]
    fn windows_system_cpu_sets_apply_cleanly_to_a_worker_thread() {
        let sets = super::system_cpu_sets();
        if sets.is_empty() {
            return;
        }
        let first_id = sets[0].1;
        let ok = std::thread::spawn(move || {
            super::set_thread_selected_cpu_sets(super::current_thread(), &[first_id])
        })
        .join()
        .unwrap();
        assert!(ok, "SetThreadSelectedCpuSets should succeed on Windows 10/11");
    }
}
