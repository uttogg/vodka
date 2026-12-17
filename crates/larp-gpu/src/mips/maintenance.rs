//! Adapted from MrHumanRebel's VODKA #947 (LarpCity #5698, 660b25f9,
//! f886c7f6). An optional worker places destinations without publishing. A loaded
//! handle can expose its resource directly to a title object, so keep the
//! switch and the drain together in Host::mips_send. No extra GPU queue.

use super::*;

static LAST_REQUEST: AtomicU64 = AtomicU64::new(u64::MAX);
static LAST_TRIM: AtomicU64 = AtomicU64::new(u64::MAX);
static READY: Mutex<Vec<Placement>> = Mutex::new(Vec::new());

#[derive(Clone, Copy, Debug)]
enum Caller {
    Worker,
    Submission,
}

impl Caller {
    // Only the worker may wait behind storage. It takes no other locks
    // into this wait, and never skips a whole frame on a busy wakeup.
    fn acquire_read(
        self,
        lock: &RwLock<Option<Mips>>,
    ) -> Option<std::sync::RwLockReadGuard<'_, Option<Mips>>> {
        match self {
            Self::Worker => Some(lock.read().unwrap_or_else(|e| e.into_inner())),
            Self::Submission => match lock.try_read() {
                Ok(g) => Some(g),
                Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
                Err(std::sync::TryLockError::WouldBlock) => None,
            },
        }
    }

    fn acquire_write(
        self,
        lock: &RwLock<Option<Mips>>,
    ) -> Option<std::sync::RwLockWriteGuard<'_, Option<Mips>>> {
        match self {
            Self::Worker => Some(lock.write().unwrap_or_else(|e| e.into_inner())),
            Self::Submission => match lock.try_write() {
                Ok(g) => Some(g),
                Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
                Err(std::sync::TryLockError::WouldBlock) => None,
            },
        }
    }
}

/// At most one pending wake and one batch of unsubmitted destinations.
/// A slow worker samples the current frame, never a backlog of old budgets.
/// Worker placement is the default so D3D12MA/CreatePlacedResource work never
/// blocks the frame submission thread; `LARP_COMPACT_TEXTURES=sync` restores
/// inline submission-thread placement with a tight per-frame time budget.
pub(super) fn submit(frame: u64) {
    static WORKER: OnceLock<Option<Ahead<()>>> = OnceLock::new();
    if LAST_REQUEST.load(Relaxed) == frame {
        return;
    }
    let mode = current_compaction_mode();
    if mode == CompactionMode::Off {
        if try_trim(&MIPS, &LAST_TRIM, frame) {
            LAST_REQUEST.store(frame, Relaxed);
        }
        return;
    }
    if !publish_ready(&READY, &MIPS) {
        return;
    }
    if mode == CompactionMode::Worker {
        let worker = WORKER.get_or_init(|| {
            let lowered = std::sync::Once::new();
            Ahead::start("larp-mip-compaction", 1, move |()| {
                lowered.call_once(|| {
                    // SAFETY: lowers only this background compaction worker's
                    // priority so relocation never preempts title or list threads.
                    unsafe {
                        use windows::Win32::System::Threading::{
                            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
                        };
                        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
                    }
                });
                let frame = crate::frame::current();
                if LAST_TRIM.load(Relaxed) == frame {
                    return;
                }
                if KEPT_BYTES.load(Relaxed) != 0 {
                    let Some(mut guard) = Caller::Worker.acquire_write(&MIPS) else {
                        return;
                    };
                    if LAST_TRIM.swap(frame, Relaxed) == frame {
                        return;
                    }
                    if let Some(m) = guard.as_mut() {
                        m.store.trim();
                        sync_kept_bytes(m);
                    }
                } else if LAST_TRIM.swap(frame, Relaxed) == frame {
                    return;
                }
                prepare(Caller::Worker);
            })
        });
        if let Some(worker) = worker {
            // A full queue already has a wake pending.
            if LAST_REQUEST.swap(frame, Relaxed) == frame || worker.give(()) != Given::Stopped {
                return;
            }
        }
    }
    if try_trim(&MIPS, &LAST_TRIM, frame) {
        prepare(Caller::Submission);
        if publish_ready(&READY, &MIPS) {
            LAST_REQUEST.store(frame, Relaxed);
        }
    }
}

// Optimized replay builds filter debug messages. Avoid timing and logging
// each batch in scored runs, and omit this instrumentation from releases.
#[cfg(feature = "replay")]
fn timing() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("LARP_COMPACT_TIMING").as_deref() == Ok("1"))
}

fn prepare(caller: Caller) {
    #[cfg(feature = "replay")]
    let start = timing().then(std::time::Instant::now);
    if !READY.lock().unwrap_or_else(|e| e.into_inner()).is_empty() {
        return;
    }
    let Some(sparse) = sparse_heaps() else { return };
    let Some(host) = crate::host::host() else {
        return;
    };
    let Some(order) = candidates(&MIPS, &sparse.ids, caller) else {
        return;
    };
    #[cfg(feature = "replay")]
    let allocating = start.map(|_| std::time::Instant::now());
    // Neither the handles lock nor the ready batch is held during driver
    // calls. A racing submit can leave the next pass to the active caller.
    static HISTORY: OnceLock<Mutex<Refusals>> = OnceLock::new();
    let Ok(mut history) = HISTORY.get_or_init(Default::default).try_lock() else { return };
    let limits = Limits::for_pass(caller, sparse.pressure);
    let placed = history.place_limited(order, &sparse, crate::frame::current(), limits, |source| {
        let Some(old) = source.made() else {
            return Ok(Attempt::Skip);
        };
        let Some(count) = single_plane_subresources(source.desc()) else {
            return Ok(Attempt::Skip);
        };
        let Some((texture, bytes)) = crate::texheap::relocate(host, old) else {
            COMPACTED[3].fetch_add(1, Relaxed);
            // SAFETY: synchronous result of this thread's relocation.
            return Err(match unsafe { larp_d3d12ma_last_refusal() } {
                1 => Refusal::NoFit,
                2 => Refusal::Rejected,
                _ => Refusal::Driver,
            });
        };
        Ok(Attempt::Placed(source.moved(texture, bytes), count, bytes))
    });
    drop(history);
    #[cfg(feature = "replay")]
    if let (Some(start), Some(allocating)) = (start, allocating) {
        let end = std::time::Instant::now();
        tracing::info!(
            ?caller,
            prepared = placed.len(),
            allocation_us = end.duration_since(allocating).as_micros() as u64,
            preparation_us = end.duration_since(start).as_micros() as u64,
            "mip relocation prepared"
        );
    }
    if !placed.is_empty() {
        *READY.lock().unwrap_or_else(|e| e.into_inner()) = placed;
    }
}

struct Group {
    rank: usize,
    hosted: Arc<Hosted>,
    name: Option<Name>,
    handles: Vec<Member>,
}

struct Member {
    handle: u64,
    // Reject a change that opened and closed while placing, even if it
    // found the same texture again, and a transient loaded object.
    next_change: u64,
    row_epoch: Option<u64>,
}

struct Placement {
    source: Group,
    destination: Arc<Hosted>,
    count: u32,
    bytes: u64,
}

fn movable(r: &Record, hosted: &Arc<Hosted>) -> bool {
    r.changes.is_empty()
        && hosted.settled()
        && r.loaded
            .as_ref()
            .is_none_or(|l| l.objects == 0 && l.landing.is_none() && l.readback.on_card(hosted))
}

fn users_all_shown(store: &Store, g: &Group) -> bool {
    match g.name {
        Some(name) => store.by_name.get(&name).is_some_and(|s| {
            Arc::ptr_eq(&s.hosted, &g.hosted) && s.users as usize == g.handles.len()
        }),
        None => g.handles.len() == 1,
    }
}

fn candidates(lock: &RwLock<Option<Mips>>, sparse: &[u64], caller: Caller) -> Option<Vec<Group>> {
    let rank = |heap: u64| sparse.iter().position(|&h| h == heap);
    let mut guard = caller.acquire_read(lock)?;
    let has_sparse_kept = guard.as_ref().is_some_and(|m| {
        !m.store.kept.is_empty()
            && m.store
                .kept
                .values()
                .any(|name| m.store.by_name.get(name).is_some_and(|s| rank(s.hosted.heap()).is_some()))
    });
    if has_sparse_kept {
        drop(guard);
        let mut write = caller.acquire_write(lock)?;
        if let Some(m) = write.as_mut() {
            let dropped = m
                .store
                .drop_where(crate::frame::current(), |s| rank(s.hosted.heap()).is_some());
            COMPACTED[2].fetch_add(dropped, Relaxed);
            if std::ptr::eq(lock, &MIPS) {
                sync_kept_bytes(m);
            }
        }
        drop(write);
        guard = caller.acquire_read(lock)?;
    }
    let m = guard.as_ref()?;
    let mut groups: HashMap<*const Hosted, Group> = HashMap::new();
    let mut blocked = HashSet::new();
    for (index, slot) in m.slots.iter().enumerate() {
        let Some(r) = slot.record.as_ref() else {
            continue;
        };
        let Some((_, _, hosted)) = r.shown.as_ref() else {
            continue;
        };
        let Some(at) = rank(hosted.heap()) else {
            continue;
        };
        let key = Arc::as_ptr(hosted);
        if !movable(r, hosted) {
            blocked.insert(key);
            continue;
        }
        let group = groups.entry(key).or_insert_with(|| Group {
            rank: at,
            hosted: hosted.clone(),
            name: r.shown_name,
            handles: Vec::new(),
        });
        if group.name != r.shown_name {
            blocked.insert(key);
        }
        group.handles.push(Member {
            handle: handle_of(index as u32, slot.generation),
            next_change: r.next_change,
            row_epoch: r.loaded.as_ref().map(|l| l.row_epoch),
        });
    }
    let mut order: Vec<_> = groups
        .into_iter()
        .filter(|(key, group)| !blocked.contains(key) && users_all_shown(&m.store, group))
        .map(|(_, group)| group)
        .collect();
    drop(guard);
    // Keep the continuation after a full refusal budget stable even
    // though the map groups aliases in arbitrary iteration order.
    order.sort_unstable_by_key(|group| (group.rank, group.handles[0].handle));
    Some(order)
}

enum Attempt {
    Skip,
    Refused,
    Placed(Arc<Hosted>, u32, u64),
}

// HailLucifer666 #1678 and hodenbaer #1580: skip individual refusals,
// never the whole pass. No entry holds a GPU resource alive.
#[derive(Clone, Copy)]
enum Refusal {
    NoFit,
    Rejected,
    Driver,
}

impl Refusal {
    fn retry_after(self) -> u64 {
        match self {
            Self::NoFit => 16,
            Self::Rejected => 8,
            Self::Driver => 0,
        }
    }
}

/// Base frames and maximum exponential shift for page-level quiet cooldown once
/// an entire sparse-heap page completes a full sweep with zero placements and
/// zero driver errors while `(ids, revisions, pressure)` remain unchanged
/// (`16 -> 32 -> 64 -> 128 -> 256 -> 512` frames). Any pool mutation, sparse
/// heap membership change, pressure change, placement, or driver error
/// immediately clears the cooldown.
const COMPACT_QUIET_BASE: u64 = 16;
const COMPACT_QUIET_MAX_SHIFT: u8 = 5;

struct PageQuiet {
    ids: Vec<u64>,
    revisions: [u64; COMPACT_HEAPS],
    order_len: usize,
    order_digest: u128,
    cycled: bool,
    cycle_tried: usize,
    retry_at: u64,
    streak: u8,
}

impl PageQuiet {
    fn for_sparse(sparse: &SparseHeaps, order_len: usize, order_digest: u128) -> Self {
        Self {
            ids: sparse.ids.clone(),
            revisions: sparse.revisions,
            order_len,
            order_digest,
            cycled: false,
            cycle_tried: 0,
            retry_at: 0,
            streak: 0,
        }
    }

    fn matches(&self, sparse: &SparseHeaps, order_len: usize, order_digest: u128) -> bool {
        let len = self.ids.len().min(COMPACT_HEAPS);
        self.ids.len() == sparse.ids.len()
            && self.ids == sparse.ids
            && self.revisions[..len] == sparse.revisions[..len]
            && self.order_len == order_len
            && self.order_digest == order_digest
    }
}

/// Stable continuation cursor for a sparse-heap page. Matches the exact last
/// refused `(heap, hosted)` identity when still present; if that candidate
/// disappeared while the rest of the page stayed refused, advances past its
/// `(rank, first_handle)` sort key (or original index when handles are absent
/// in unit tests) so alternating prefix churn cannot starve the tail.
#[derive(Clone, Copy)]
struct ResumeCursor {
    key: (u64, usize),
    sort_key: Option<(usize, u64)>,
    next_index: usize,
}

fn group_identity(group: &Group) -> (u64, usize) {
    (group.hosted.heap(), Arc::as_ptr(&group.hosted) as usize)
}

fn group_sort_key(group: &Group) -> Option<(usize, u64)> {
    group.handles.first().map(|m| (group.rank, m.handle))
}

fn order_digest(order: &[Group]) -> u128 {
    // Two independent 64-bit FNV-1a lanes over the exact candidate sequence
    // (heap, hosted identity, rank, first handle) so any membership or order
    // change invalidates page-level quiet cooldown immediately.
    let mut h1: u64 = 0xcbf29ce484222325;
    let mut h2: u64 = 0xaf63dc4c8601ec8c;
    for group in order {
        let (heap, ptr) = group_identity(group);
        let (rank, handle) = group_sort_key(group).unwrap_or((group.rank, 0));
        for word in [heap, ptr as u64, rank as u64, handle] {
            h1 ^= word;
            h1 = h1.wrapping_mul(0x100000001b3);
            h2 ^= word.rotate_left(17);
            h2 = h2.wrapping_mul(0x9e3779b97f4a7c15);
        }
    }
    u128::from(h1) | (u128::from(h2) << 64)
}

#[derive(Default)]
struct Refusals {
    pressure: Pressure,
    // (heap, hosted identity) -> (pool revision, retry frame). At most
    // four additions per frame, retained for at most sixteen frames.
    seen: HashMap<(u64, usize), (u64, u64)>,
    // A visit to another allocator page must not erase the continuation
    // for this one. Each cursor holds only numeric identities.
    resume_after: Vec<Option<ResumeCursor>>,
    // Per-page quiet backoff when an entire page stalls at unchanged revisions
    // and candidate sequence.
    page_quiet: Vec<Option<PageQuiet>>,
}

/// Per-pass compaction work slice. When VRAM is healthy (`!over_target` and
/// `level == 0`), keep slices smaller so `Host::mips_send` does not absorb a
/// 48-texture / 32 MiB copy & descriptor-remake burst in a single frame.
/// Synchronous submission-thread passes also carry a tight wall-clock deadline.
const COMPACT_SYNC_CALM_US: u64 = 1_000;
const COMPACT_SYNC_PRESSURE_US: u64 = 3_000;

#[derive(Clone, Copy)]
struct Limits {
    max_textures: usize,
    max_bytes: u64,
    deadline: Option<std::time::Instant>,
}

impl Limits {
    #[cfg(test)]
    const fn full() -> Self {
        Self {
            max_textures: COMPACT_MOST_TEXTURES,
            max_bytes: COMPACT_MOST_BYTES,
            deadline: None,
        }
    }

    fn for_pass(caller: Caller, pressure: Pressure) -> Self {
        let under_pressure = pressure.over_target || pressure.at_budget || pressure.level > 0;
        let (max_textures, max_bytes) = if pressure.at_budget {
            (COMPACT_BUDGET_TEXTURES, COMPACT_BUDGET_BYTES)
        } else if under_pressure {
            (COMPACT_PRESSURE_TEXTURES, COMPACT_PRESSURE_BYTES)
        } else {
            (COMPACT_CALM_TEXTURES, COMPACT_CALM_BYTES)
        };
        let deadline = matches!(caller, Caller::Submission).then(|| {
            let budget_us = if under_pressure {
                COMPACT_SYNC_PRESSURE_US
            } else {
                COMPACT_SYNC_CALM_US
            };
            std::time::Instant::now() + std::time::Duration::from_micros(budget_us)
        });
        Self {
            max_textures,
            max_bytes,
            deadline,
        }
    }
}

impl Refusals {
    #[cfg(test)]
    fn place(
        &mut self,
        order: Vec<Group>,
        sparse: &SparseHeaps,
        frame: u64,
        relocate: impl FnMut(&Hosted) -> Result<Attempt, Refusal>,
    ) -> Vec<Placement> {
        self.place_limited(order, sparse, frame, Limits::full(), relocate)
    }

    fn place_limited(
        &mut self,
        mut order: Vec<Group>,
        sparse: &SparseHeaps,
        frame: u64,
        limits: Limits,
        mut relocate: impl FnMut(&Hosted) -> Result<Attempt, Refusal>,
    ) -> Vec<Placement> {
        if self.pressure != sparse.pressure {
            self.seen.clear();
            self.resume_after.clear();
            self.page_quiet.clear();
            self.pressure = sparse.pressure;
        }
        self.seen.retain(|_, &mut (_, retry)| retry > frame);
        let order_len = order.len();
        let digest = order_digest(&order);
        if self.page_quiet.len() <= sparse.page {
            self.page_quiet.resize_with(sparse.page + 1, || None);
        }
        if let Some(quiet) = self.page_quiet[sparse.page].as_ref() {
            if !quiet.matches(sparse, order_len, digest) {
                self.page_quiet[sparse.page] = None;
            } else if quiet.cycled && frame < quiet.retry_at {
                return Vec::new();
            }
        }
        // If the prefix is larger than the retry window (or mutates
        // every frame), expiring the oldest refusals could starve the tail.
        if self.resume_after.len() <= sparse.page {
            self.resume_after.resize(sparse.page + 1, None);
        }
        let cursor = &mut self.resume_after[sparse.page];
        let mut rot = 0usize;
        if order_len != 0
            && let Some(last) = cursor.take()
        {
            rot = if let Some(i) = order
                .iter()
                .position(|group| group_identity(group) == last.key && group_sort_key(group) == last.sort_key)
            {
                (i + 1) % order_len
            } else if let Some(last_sk) = last.sort_key {
                order
                    .iter()
                    .position(|group| group_sort_key(group).is_some_and(|sk| sk > last_sk))
                    .unwrap_or(0)
            } else {
                last.next_index % order_len
            };
            if rot != 0 {
                order.rotate_left(rot);
            }
        }
        let mut failures = 0;
        let mut driver_failures = 0;
        let mut seen_deferred = 0usize;
        let mut last_refused = None;
        let placed = place_limited_indexed(order, limits, |idx, group| {
            let orig_index = (idx + rot) % order_len;
            let key = group_identity(group);
            let revision = sparse.revisions[group.rank];
            if self.seen.get(&key).is_some_and(|&(old, _)| old == revision) {
                seen_deferred += 1;
                return Attempt::Skip;
            }
            match relocate(&group.hosted) {
                Ok(attempt) => attempt,
                Err(reason) => {
                    failures += 1;
                    let next_cursor = ResumeCursor {
                        key,
                        sort_key: group_sort_key(group),
                        next_index: (orig_index + 1) % order_len,
                    };
                    last_refused = Some(next_cursor);
                    if failures == COMPACT_MOST_REFUSED {
                        *cursor = Some(next_cursor);
                    }
                    let delay = reason.retry_after();
                    if delay != 0 {
                        self.seen.insert(key, (revision, frame.saturating_add(delay)));
                    } else {
                        driver_failures += 1;
                    }
                    Attempt::Refused
                }
            }
        });
        let deadline_hit = limits.deadline.is_some_and(|deadline| std::time::Instant::now() >= deadline);
        if let Some(next_cursor) = last_refused && deadline_hit {
            *cursor = Some(next_cursor);
        }
        if !placed.is_empty() || driver_failures != 0 {
            self.page_quiet[sparse.page] = None;
        } else if order_len != 0 && (failures != 0 || (!deadline_hit && seen_deferred == 0)) {
            let quiet = self.page_quiet[sparse.page]
                .get_or_insert_with(|| PageQuiet::for_sparse(sparse, order_len, digest));
            if failures != 0 {
                quiet.cycle_tried = quiet.cycle_tried.saturating_add(failures as usize);
            }
            let finished_sweep = quiet.cycled
                || failures == 0
                || quiet.cycle_tried >= order_len
                || (failures < COMPACT_MOST_REFUSED && !deadline_hit);
            if finished_sweep {
                let shift = quiet.streak.min(COMPACT_QUIET_MAX_SHIFT);
                let delay = COMPACT_QUIET_BASE.checked_shl(u32::from(shift)).unwrap_or(u64::MAX);
                quiet.cycled = true;
                quiet.retry_at = frame.saturating_add(delay);
                quiet.streak = quiet.streak.saturating_add(1).min(COMPACT_QUIET_MAX_SHIFT);
            }
        }
        placed
    }
}

#[cfg(test)]
fn place(order: Vec<Group>, relocate: impl FnMut(&Group) -> Attempt) -> Vec<Placement> {
    place_limited(order, Limits::full(), relocate)
}

#[cfg(test)]
fn place_limited(
    order: Vec<Group>,
    limits: Limits,
    mut relocate: impl FnMut(&Group) -> Attempt,
) -> Vec<Placement> {
    place_limited_indexed(order, limits, |_, group| relocate(group))
}

fn place_limited_indexed(
    order: Vec<Group>,
    limits: Limits,
    mut relocate: impl FnMut(usize, &Group) -> Attempt,
) -> Vec<Placement> {
    let mut placed = Vec::new();
    let (mut total, mut refused) = (0, 0);
    let mut attempted = false;
    for (idx, source) in order.into_iter().enumerate() {
        if placed.len() >= limits.max_textures
            || total >= limits.max_bytes
            || refused >= COMPACT_MOST_REFUSED
        {
            break;
        }
        if attempted
            && limits.deadline.is_some_and(|deadline| std::time::Instant::now() >= deadline)
        {
            break;
        }
        let remaining = limits.max_bytes - total;
        if source.hosted.bytes().is_some_and(|bytes| bytes > remaining) {
            continue;
        }
        // A failed driver call can consume the entire synchronous slice.
        attempted = true;
        match relocate(idx, &source) {
            Attempt::Skip => continue,
            Attempt::Refused => refused += 1,
            Attempt::Placed(destination, count, bytes) => {
                if bytes > remaining {
                    continue;
                }
                total += bytes;
                placed.push(Placement {
                    source,
                    destination,
                    count,
                    bytes,
                });
            }
        }
    }
    placed
}

fn still_movable(m: &mut Mips, g: &Group) -> bool {
    users_all_shown(&m.store, g)
        && g.handles.iter().all(|member| {
            record(m, member.handle).is_ok_and(|r| {
                r.next_change == member.next_change
                    && r.loaded.as_ref().map(|l| l.row_epoch) == member.row_epoch
                    && r.shown_name == g.name
                    && r.shown
                        .as_ref()
                        .is_some_and(|(_, _, h)| Arc::ptr_eq(h, &g.hosted))
                    && movable(r, &g.hosted)
            })
        })
}

/// If a storage worker is publishing, leave the batch for the next split.
/// Never wait for placement or a title read. Drop stale destinations after
/// releasing both locks so their retirement cannot delay a storage worker.
fn publish_ready(ready: &Mutex<Vec<Placement>>, lock: &RwLock<Option<Mips>>) -> bool {
    #[cfg(feature = "replay")]
    let timed = timing();
    let Ok(mut batch) = ready.try_lock() else {
        return false;
    };
    if batch.is_empty() {
        return true;
    }
    let Ok(mut guard) = lock.try_write() else {
        return false;
    };
    let placed = std::mem::take(&mut *batch);
    drop(batch);
    #[cfg(feature = "replay")]
    let start = timed.then(std::time::Instant::now);
    let mut moved = 0;
    let mut bytes = 0;
    if let Some(m) = guard.as_mut() {
        for p in &placed {
            if still_movable(m, &p.source) {
                publish(m, p, exchange);
                moved += 1;
                bytes += p.bytes;
            }
        }
        if std::ptr::eq(lock, &MIPS) {
            sync_kept_bytes(m);
        }
    }
    drop(guard);
    COMPACTED[0].fetch_add(moved, Relaxed);
    COMPACTED[1].fetch_add(bytes, Relaxed);
    #[cfg(feature = "replay")]
    if let Some(start) = start {
        tracing::info!(
            moved,
            rejected = placed.len() as u64 - moved,
            bytes,
            publication_us = start.elapsed().as_micros() as u64,
            "mip relocation released"
        );
    }
    true
}

/// Revalidation and all exchanges are one critical section. Each alias
/// switches to the same destination, after a single copy for the group.
fn publish(
    m: &mut Mips,
    p: &Placement,
    mut show: impl FnMut(u64, &Record, u32, Arc<Shape>, Arc<Hosted>, Vec<Op>),
) {
    let g = &p.source;
    let new = &p.destination;
    let mut ops = vec![Op::Copy {
        from: g.hosted.clone(),
        into: new.clone(),
        subresources: (0..p.count).map(|i| (i, i)).collect(),
    }];
    for member in &g.handles {
        let r = record(m, member.handle).expect("validated compaction handle");
        let (first, shape, _) = r.shown.clone().expect("validated compaction source");
        show(
            member.handle,
            r,
            first,
            shape.clone(),
            new.clone(),
            std::mem::take(&mut ops),
        );
        r.shown = Some((first, shape, new.clone()));
    }
    if let Some(name) = g.name {
        m.store
            .by_name
            .get_mut(&name)
            .expect("validated compaction entry")
            .hosted = new.clone();
    }
}

#[cfg(test)]
mod refusal_tests {
    use super::*;

    fn snapshot(ids: &[u64]) -> SparseHeaps {
        SparseHeaps {
            ids: ids.to_vec(),
            page: 0,
            revisions: [1; COMPACT_HEAPS],
            pressure: Pressure::default(),
        }
    }

    fn groups(sources: &[Arc<Hosted>]) -> Vec<Group> {
        sources.iter().enumerate().map(|(rank, hosted)| Group {
            rank,
            hosted: hosted.clone(),
            name: None,
            handles: Vec::new(),
        }).collect()
    }

    #[test]
    fn expired_deadline_stops_after_one_failed_relocation() {
        let sources = [1, 2, 3, 4].map(Hosted::for_compaction_test);
        let limits = Limits { deadline: Some(std::time::Instant::now()), ..Limits::full() };
        let mut attempts = 0;
        let placed = place_limited(groups(&sources), limits, |_| {
            attempts += 1;
            Attempt::Refused
        });
        assert!(placed.is_empty());
        assert_eq!(attempts, 1);
    }

    #[test]
    fn four_stuck_heaps_do_not_hide_the_next_texture() {
        let mut history = Refusals::default();
        let sparse = snapshot(&[1, 2, 3, 4, 5]);
        let sources = sparse.ids.iter().copied().map(Hosted::for_compaction_test).collect::<Vec<_>>();
        let attempt = |h: &Hosted| match h.heap() {
            5 => Ok(Attempt::Placed(Hosted::for_compaction_test(6), 1, 4096)),
            4 => Err(Refusal::Rejected),
            _ => Err(Refusal::NoFit),
        };
        assert!(history.place(groups(&sources), &sparse, 1, attempt).is_empty());
        assert_eq!(history.seen.len(), COMPACT_MOST_REFUSED as usize);
        let placed = history.place(groups(&sources), &sparse, 2, attempt);
        assert_eq!(placed.len(), 1);
        assert_eq!(placed[0].source.hosted.heap(), 5);
    }

    #[test]
    fn allocator_pages_reach_the_only_movable_heap_after_a_blocked_prefix() {
        // Two full pages, then a single candidate. Exercise both empty
        // handle lists and perpetual driver refusals on the earlier pages.
        let ids: Vec<_> = (1..=2 * COMPACT_HEAPS as u64 + 1).collect();
        let sources = ids.iter().copied().map(Hosted::for_compaction_test).collect::<Vec<_>>();
        for missing in [true, false] {
            let mut history = Refusals::default();
            let mut tried = Vec::new();
            let mut moved = Vec::new();
            for scan in 0..4 {
                // SAFETY: the allocator's page selector takes only scalar values.
                let page = unsafe { larp_d3d12ma_sparse_page(scan, ids.len() as u64, COMPACT_HEAPS as u64) } as usize;
                let start = page * COMPACT_HEAPS;
                let end = (start + COMPACT_HEAPS).min(ids.len());
                let mut sparse = snapshot(&ids[start..end]);
                sparse.page = page;
                let order = if missing && page < 2 { Vec::new() } else { groups(&sources[start..end]) };
                moved.extend(history.place(order, &sparse, scan, |h| {
                    tried.push(h.heap());
                    if h.heap() == *ids.last().unwrap() {
                        Ok(Attempt::Placed(Hosted::for_compaction_test(200), 1, 4096))
                    } else {
                        Err(Refusal::Driver)
                    }
                }));
            }
            assert_eq!(moved.len(), 1);
            assert_eq!(moved[0].source.hosted.heap(), *ids.last().unwrap());
            if !missing {
                assert_eq!(&tried[tried.len() - 4..], &[5, 6, 7, 8]);
            }
        }
    }

    #[test]
    fn expired_heads_cannot_starve_a_tail_longer_than_the_retry_window() {
        let mut history = Refusals::default();
        let sparse = snapshot(&(1..=41).collect::<Vec<_>>());
        let sources = sparse.ids.iter().copied().map(Hosted::for_compaction_test).collect::<Vec<_>>();
        let mut tried = Vec::new();
        for frame in 0..=10 {
            history.place(groups(&sources), &sparse, frame, |h| {
                tried.push(h.heap());
                Err(Refusal::Rejected)
            });
        }
        assert_eq!(&tried[..41], sparse.ids);
    }

    #[test]
    fn refusal_expiry_is_per_texture_and_driver_errors_are_never_cached() {
        let mut history = Refusals::default();
        let sparse = snapshot(&[1, 2, 3]);
        let sources = sparse.ids.iter().copied().map(Hosted::for_compaction_test).collect::<Vec<_>>();
        let mut visits = [Vec::new(), Vec::new(), Vec::new()];
        for frame in 0..=16 {
            history.place(groups(&sources), &sparse, frame, |h| {
                let i = h.heap() as usize - 1;
                visits[i].push(frame);
                Err([Refusal::NoFit, Refusal::Rejected, Refusal::Driver][i])
            });
        }
        assert_eq!(visits[0], [0, 16]);
        assert_eq!(visits[1], [0, 8, 16]);
        assert_eq!(visits[2].len(), 17);
    }

    #[test]
    fn stable_revision_page_backs_off_exponentially_even_with_thousands_of_candidates() {
        let mut history = Refusals::default();
        // 2,052 textures across 2 sparse heaps (Astra's large-page counterexample):
        // every candidate gets tried once during the initial sweep, then the whole
        // page backs off exponentially (16 -> 32 -> 64 -> 128 -> 256 -> 512 frames)
        // instead of spinning at 4 refusals/frame forever.
        let mut sparse = snapshot(&[1, 2]);
        let sources: Vec<Arc<Hosted>> = (0..2052)
            .map(|i| Hosted::for_compaction_test(if i < 1026 { 1 } else { 2 }))
            .collect();
        let make_order = || {
            sources
                .iter()
                .enumerate()
                .map(|(i, hosted)| Group {
                    rank: usize::from(i >= 1026),
                    hosted: hosted.clone(),
                    name: None,
                    handles: Vec::new(),
                })
                .collect::<Vec<_>>()
        };

        let mut tried_unique = HashSet::new();
        let mut total_attempts = 0u64;
        // Initial sweep: 2052 / 4 = 513 frames (frames 0..=512).
        for frame in 0..=512 {
            history.place(make_order(), &sparse, frame, |h| {
                tried_unique.insert(h as *const Hosted as usize);
                total_attempts += 1;
                Err(Refusal::NoFit)
            });
        }
        assert_eq!(tried_unique.len(), 2052, "every tail candidate must be tried once before quiet cooldown");
        assert_eq!(total_attempts, 2052);

        // Next 2,000 idle frames at unchanged revisions: exponential quiet probes
        // at +16 (528), +32 (560), +64 (624), +128 (752), +256 (1008), +512 (1520), +512 (2032)
        // -> only 7 probe passes * 4 attempts = 28 attempts across 2,000 frames (vs 8,000 without quiet!).
        let mut idle_attempts = 0u64;
        let mut probe_frames = Vec::new();
        for frame in 513..=2512 {
            let before = idle_attempts;
            history.place(make_order(), &sparse, frame, |_| {
                idle_attempts += 1;
                Err(Refusal::NoFit)
            });
            if idle_attempts != before {
                probe_frames.push(frame);
            }
        }
        assert_eq!(probe_frames, [528, 560, 624, 752, 1008, 1520, 2032]);
        assert_eq!(idle_attempts, 28);
        assert!(history.seen.len() <= 64, "per-texture seen map stays strictly bounded");

        // Any pool mutation immediately breaks quiet cooldown on the very next frame.
        sparse.revisions[0] += 1;
        let mut reopened = 0u64;
        history.place(make_order(), &sparse, 2513, |_| {
            reopened += 1;
            Err(Refusal::NoFit)
        });
        assert_eq!(reopened, COMPACT_MOST_REFUSED as u64);
    }

    #[test]
    fn alternating_candidate_churn_breaks_quiet_and_advances_cursor_to_tail() {
        let mut history = Refusals::default();
        let sparse = snapshot(&[1]);
        let [a, b, c, d, e, t] = [1, 1, 1, 1, 1, 1].map(Hosted::for_compaction_test);
        let mk = |items: &[(&Arc<Hosted>, u64)]| -> Vec<Group> {
            items
                .iter()
                .map(|&(hosted, handle)| Group {
                    rank: 0,
                    hosted: hosted.clone(),
                    name: None,
                    handles: vec![Member { handle, next_change: 0, row_epoch: None }],
                })
                .collect()
        };
        let t_ptr = Arc::as_ptr(&t) as usize;
        let relocate = |h: &Hosted| {
            if (h as *const Hosted as usize) == t_ptr {
                Ok(Attempt::Placed(Hosted::for_compaction_test(2), 1, 4096))
            } else {
                Err(Refusal::NoFit)
            }
        };

        // Frame 0: ABCD all fail -> PageQuiet arms for 16 frames.
        assert!(history.place(mk(&[(&a, 10), (&b, 20), (&c, 30), (&d, 40)]), &sparse, 0, relocate).is_empty());
        // Frame 1 (still inside quiet window, unchanged revision): candidate set changes to ABCET.
        // PageQuiet must invalidate immediately; A/B/C are skipped via `seen`, E fails, and T is reached and placed!
        let placed_immediate = history.place(
            mk(&[(&a, 10), (&b, 20), (&c, 30), (&e, 50), (&t, 60)]),
            &sparse,
            1,
            relocate,
        );
        assert_eq!(placed_immediate.len(), 1);
        assert_eq!(Arc::as_ptr(&placed_immediate[0].source.hosted) as usize, t_ptr);

        // Even when `seen` has expired between alternating sets (ABCD -> frame 100 ABCET -> frame 200 ABCDT),
        // missing cursor target `E` advances via sort_key `(0, 50)` straight to `T` `(0, 60)` instead of resetting to `A`.
        let mut history2 = Refusals::default();
        assert!(history2.place(mk(&[(&a, 10), (&b, 20), (&c, 30), (&d, 40)]), &sparse, 0, relocate).is_empty());
        // Frame 100 (`seen` expired, D vanished, E & T present): D's sort_key (0, 40) advances straight to E, then T!
        let placed_sorted = history2.place(
            mk(&[(&a, 10), (&b, 20), (&c, 30), (&e, 50), (&t, 60)]),
            &sparse,
            100,
            relocate,
        );
        assert_eq!(placed_sorted.len(), 1);
        assert_eq!(Arc::as_ptr(&placed_sorted[0].source.hosted) as usize, t_ptr);

        // Same scenario when cursor landed on E (0, 50) in ABCET and next frame (after expiry) switches to ABCDT
        // where E disappeared (leaving D at 40 and T at 60): sort_key > (0, 50) jumps directly to T!
        let mut history3 = Refusals::default();
        assert!(
            history3
                .place(mk(&[(&a, 10), (&b, 20), (&c, 30), (&e, 50), (&t, 60)]), &sparse, 0, |_| Err(Refusal::NoFit))
                .is_empty()
        );
        let placed_after_e_gone = history3.place(
            mk(&[(&a, 10), (&b, 20), (&c, 30), (&d, 40), (&t, 60)]),
            &sparse,
            100,
            relocate,
        );
        assert_eq!(placed_after_e_gone.len(), 1);
        assert_eq!(Arc::as_ptr(&placed_after_e_gone[0].source.hosted) as usize, t_ptr);

        // If cursor candidate `x` keeps the same identity but its first alias handle shifts
        // earlier (`ABCXYT` -> `XABCYT`), exact match must reject the stale sort key and
        // advance past the saved sort_key `(0, 40)` directly to `Y(50)` and `T(60)`.
        let mut history4 = Refusals::default();
        assert!(
            history4
                .place(
                    mk(&[(&a, 10), (&b, 20), (&c, 30), (&d, 40), (&e, 50), (&t, 60)]),
                    &sparse,
                    0,
                    |_| Err(Refusal::NoFit),
                )
                .is_empty()
        );
        let placed_after_rekey = history4.place(
            mk(&[(&d, 5), (&a, 10), (&b, 20), (&c, 30), (&e, 50), (&t, 60)]),
            &sparse,
            100,
            relocate,
        );
        assert_eq!(placed_after_rekey.len(), 1);
        assert_eq!(Arc::as_ptr(&placed_after_rekey[0].source.hosted) as usize, t_ptr);
    }

    #[test]
    fn pool_mutations_invalidate_only_affected_refusals_and_pressure_reopens_all() {
        let mut history = Refusals::default();
        let mut sparse = snapshot(&[1, 2]);
        let sources = [Hosted::for_compaction_test(1), Hosted::for_compaction_test(2)];
        let mut probe = |sparse: &SparseHeaps, frame| {
            let mut tried = Vec::new();
            history.place(groups(&sources), sparse, frame, |h| {
                tried.push(h.heap());
                Err(Refusal::NoFit)
            });
            tried
        };
        assert_eq!(probe(&sparse, 0), [1, 2]);
        assert!(probe(&sparse, 1).is_empty());
        // Allocation, placement of a move and release all advance the
        // affected pool's revision, even if total bytes stay the same.
        for frame in 2..=4 {
            sparse.revisions[0] += 1;
            assert_eq!(probe(&sparse, frame), [1]);
        }
        sparse.pressure.level += 1;
        assert_eq!(probe(&sparse, 5), [1, 2]);
        sparse.pressure.over_target = true;
        assert_eq!(probe(&sparse, 6), [1, 2]);
        sparse.pressure.at_budget = true;
        assert_eq!(probe(&sparse, 7), [1, 2]);
    }

    #[test]
    fn zero_attempt_sweep_backs_off_in_page_quiet_and_wakes_on_pressure_or_revision_change() {
        let mut history = Refusals::default();
        let mut sparse = snapshot(&[1, 2]);
        let sources = [Hosted::for_compaction_test(1), Hosted::for_compaction_test(2)];
        let mut calls = 0usize;
        let mut run_skip = |sparse: &SparseHeaps, frame: u64| {
            let before = calls;
            let placed = history.place_limited(groups(&sources), sparse, frame, Limits::full(), |_| {
                calls += 1;
                Ok(Attempt::Skip)
            });
            assert!(placed.is_empty());
            calls - before
        };

        // First full sweep skips all candidates (0 failures, 0 seen_deferred) and arms PageQuiet (16 frames).
        assert_eq!(run_skip(&sparse, 0), 2);
        for frame in 1..COMPACT_QUIET_BASE {
            assert_eq!(run_skip(&sparse, frame), 0, "must stay quiet on frame {frame}");
        }
        // Frame 16 probes once, doubles cooldown to 32 frames (quiet through frame 47).
        assert_eq!(run_skip(&sparse, COMPACT_QUIET_BASE), 2);
        assert_eq!(run_skip(&sparse, COMPACT_QUIET_BASE + 1), 0);
        assert_eq!(run_skip(&sparse, COMPACT_QUIET_BASE + COMPACT_QUIET_BASE * 2 - 1), 0);
        assert_eq!(run_skip(&sparse, COMPACT_QUIET_BASE + COMPACT_QUIET_BASE * 2), 2);

        // Raising pressure immediately clears PageQuiet so larger per-pass limits run right away.
        sparse.pressure.over_target = true;
        assert_eq!(run_skip(&sparse, COMPACT_QUIET_BASE + COMPACT_QUIET_BASE * 2 + 1), 2);
        assert_eq!(run_skip(&sparse, COMPACT_QUIET_BASE + COMPACT_QUIET_BASE * 2 + 2), 0);

        // Pool mutation (revision bump) also immediately wakes the quiet page.
        sparse.revisions[0] += 1;
        assert_eq!(run_skip(&sparse, COMPACT_QUIET_BASE + COMPACT_QUIET_BASE * 2 + 3), 2);
    }
}

#[cfg(test)]
mod tests;
