//! Host copies of memory the GPU owns outside the title's alias pool
//! (`crate::shadow`'s owned copies), placed in heaps shared by many.
//!
//! Each such copy was a committed buffer of its own. Making one is a call
//! into the kernel, 1 to 3 ms on an RTX 5060, on the title's render thread
//! that binds the view asking for it. A frame reset made about 210 of them
//! in one frame (190 to 370 ms of the reset's stall), and the world's entry
//! 2,320 (640 ms). Placing a buffer in a heap made already takes
//! microseconds.
//!
//! A copy is placed at the next free offset of the heap made last, and a
//! range is never placed twice: a heap is zeroed when it is made, so a copy
//! starts with zeroed bytes, as a committed buffer did. When a copy does not
//! fit, a new heap is made and the last one is let go here: each placed copy
//! holds its heap (`crate::poolheap::hold`), so a heap goes with the last
//! copy in it, after the card is done with that copy. A copy larger than
//! [`LARGEST`] is committed as before, and so is one whose heap or placement
//! the host refuses.
//!
//! **What heaps keep.** A copy that lives on keeps its whole heap, with the
//! ranges of copies gone before it. So the bytes of the copies alive
//! (`Counts::live`) and of the heaps they keep (`Counts::kept`) are
//! counted, and a heap is made only while the heaps kept, with it, stay
//! within twice the copies alive and [`SLACK`] ([`may_grow`]). Past that a
//! copy is committed on its own until copies are let go. So the heaps
//! kept never pass twice the most bytes of copies alive at once, the slack
//! and the heap being filled; a committed buffer each kept the bytes alive.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, ID3D12Heap,
};

/// The bytes of a standard heap (8 GB+ VRAM cards and shared PC-RAM slabs).
const HEAP: u64 = 16 << 20;
/// Smaller card VRAM slab size on 6 GB-class budgets (`< 6.5 GiB` DXGI budget):
/// still fits 4–64 copies per heap (keeping committed-buffer driver calls rare)
/// while cutting worst-case slab stranding by 4x when a small long-lived copy
/// pins an otherwise emptied heap.
const HEAP_SMALL: u64 = 4 << 20;
/// The largest copy placed: one standard heap holds 16 of them, a small heap 4.
const LARGEST: u64 = 1 << 20;
/// A buffer's placement alignment.
const ALIGN: u64 = 1 << 16;
/// What the heaps kept may hold past twice the copies alive.
const SLACK: u64 = 64 << 20;
/// Tighter slack for VRAM slabs on 8 GB tight-budget cards (1.5x live + 32 MiB).
const SLACK_TIGHT: u64 = 32 << 20;
/// Tightest slack for VRAM slabs on 6 GB small-budget cards (1.25x live + 16 MiB).
const SLACK_SMALL: u64 = 16 << 20;

/// Slab heap sizing and retention policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sizing {
    /// 16 MiB slabs, `2.0x live + 64 MiB` cap (10+ GB VRAM cards & shared PC RAM).
    Normal,
    /// 16 MiB slabs, `1.5x live + 32 MiB` cap (8 GB tight-budget VRAM cards).
    Tight,
    /// 4 MiB slabs, `1.25x live + 16 MiB` cap (6 GB small-budget VRAM cards).
    Small,
}

impl Sizing {
    fn for_card(tight: bool, small: bool) -> Self {
        if small {
            Self::Small
        } else if tight {
            Self::Tight
        } else {
            Self::Normal
        }
    }

    const fn heap_bytes(self) -> u64 {
        match self {
            Self::Small => HEAP_SMALL,
            Self::Normal | Self::Tight => HEAP,
        }
    }
}

/// The bytes of copies placed and alive, and of the heaps that hold them
/// (with the one placed in now).
#[derive(Default)]
struct Counts {
    live: AtomicU64,
    kept: AtomicU64,
}

static COUNTS: Counts = Counts {
    live: AtomicU64::new(0),
    kept: AtomicU64::new(0),
};

/// Live and kept bytes of card-side copy slabs (for `cardmem::summary`).
pub(crate) fn card_counts() -> [u64; 2] {
    [COUNTS.live.load(Relaxed), COUNTS.kept.load(Relaxed)]
}

/// A heap's share of `Counts::kept`, given back when the last copy in it
/// and the heap's turn as the one placed in are over. Stores `heap_bytes`
/// explicitly so slabs created before `small_budget()` latches still subtract
/// their exact size on drop.
struct Book {
    counts: &'static Counts,
    heap_bytes: u64,
}

impl Drop for Book {
    fn drop(&mut self) {
        self.counts.kept.fetch_sub(self.heap_bytes, Relaxed);
    }
}

/// A copy's place: kept with the copy, it counts the copy's bytes as alive
/// and its heap as kept until the copy is let go.
pub(crate) struct Placed {
    book: Arc<Book>,
    bytes: u64,
}

impl Drop for Placed {
    fn drop(&mut self) {
        self.book.counts.live.fetch_sub(self.bytes, Relaxed);
    }
}

/// Where in a heap of `capacity` bytes whose next free offset is `next` a
/// buffer of `size` bytes goes (the offset, and the next free one after it);
/// `None` if it does not fit.
fn fit_in(next: u64, size: u64, capacity: u64) -> Option<(u64, u64)> {
    let at = next.checked_next_multiple_of(ALIGN)?;
    let end = at.checked_add(size.checked_next_multiple_of(ALIGN)?)?;
    (end <= capacity).then_some((at, end))
}

#[cfg(test)]
fn fit(next: u64, size: u64) -> Option<(u64, u64)> {
    fit_in(next, size, HEAP)
}

/// Whether one more heap of `sizing.heap_bytes()` may be made for a copy of
/// `size` bytes, with `live` bytes of copies alive and `kept` bytes of heaps
/// kept.
fn may_grow_for(live: u64, kept: u64, size: u64, sizing: Sizing) -> bool {
    let next_live = live.saturating_add(size);
    let cap = match sizing {
        Sizing::Small => next_live.saturating_add(next_live / 4).saturating_add(SLACK_SMALL),
        Sizing::Tight => next_live.saturating_add(next_live / 2).saturating_add(SLACK_TIGHT),
        Sizing::Normal => next_live.saturating_mul(2).saturating_add(SLACK),
    };
    kept.saturating_add(sizing.heap_bytes()) <= cap
}

/// The heap placed in now, its capacity, and its next free offset.
struct Now<H> {
    heap: H,
    capacity: u64,
    next: u64,
    book: Arc<Book>,
}

/// The heaps copies are placed in, of `H` (a host heap; a stand-in in the
/// tests).
struct Slabs<H> {
    counts: &'static Counts,
    now: Option<Now<H>>,
}

/// Adapted from VODKA #1644 (larpcity/larp #6276, VictoryX-dev/Revive #110).
/// The old heap may call into the driver on final release, even if growth failed.
struct Placing<H> {
    placed: Option<(H, u64, Placed)>,
    gone: Option<H>,
}

impl<H: Clone> Slabs<H> {
    #[cfg(test)]
    fn place(&mut self, size: u64, make: impl FnOnce() -> Option<H>) -> Option<(H, u64, Placed)> {
        self.place_with_gone(size, Sizing::Normal, |_| make()).placed
    }

    /// A heap and an offset in it, never placed before, for a buffer of
    /// `size` bytes, made by `make(heap_bytes)` if the last does not hold it;
    /// `None` for a copy to commit on its own.
    fn place_with_gone(
        &mut self,
        size: u64,
        sizing: Sizing,
        make: impl FnOnce(u64) -> Option<H>,
    ) -> Placing<H> {
        let mut out = Placing { placed: None, gone: None };
        if size == 0 || size > LARGEST {
            return out;
        }
        let bytes = size.next_multiple_of(ALIGN);
        let counts = self.counts;
        if let Some(n) = self.now.as_mut()
            && let Some((at, end)) = fit_in(n.next, bytes, n.capacity)
        {
            n.next = end;
            counts.live.fetch_add(bytes, Relaxed);
            let placed = Placed {
                book: n.book.clone(),
                bytes,
            };
            out.placed = Some((n.heap.clone(), at, placed));
            return out;
        }
        // Release the book before checking the budget. The last placed
        // copy, if any, still keeps its share of the accounting alive.
        out.gone = self.now.take().map(|n| n.heap);
        if !may_grow_for(counts.live.load(Relaxed), counts.kept.load(Relaxed), bytes, sizing) {
            return out;
        }
        let heap_bytes = sizing.heap_bytes();
        let Some((at, end)) = fit_in(0, bytes, heap_bytes) else { return out };
        let Some(heap) = make(heap_bytes) else { return out };
        counts.kept.fetch_add(heap_bytes, Relaxed);
        let book = Arc::new(Book { counts, heap_bytes });
        counts.live.fetch_add(bytes, Relaxed);
        let placed = Placed {
            book: book.clone(),
            bytes,
        };
        self.now = Some(Now {
            heap: heap.clone(),
            capacity: heap_bytes,
            next: end,
            book,
        });
        out.placed = Some((heap, at, placed));
        out
    }
}

// The two heap types have different budgets and mapping requirements.
// Do not let system memory occupancy prevent a VRAM allocation or vice
// versa. A slab never reuses a range, so a partial copy still starts zeroed.
static SHARED_COUNTS: Counts = Counts {
    live: AtomicU64::new(0),
    kept: AtomicU64::new(0),
};
static SLABS: Mutex<Slabs<ID3D12Heap>> = Mutex::new(Slabs { counts: &COUNTS, now: None });
static SHARED: Mutex<Slabs<ID3D12Heap>> = Mutex::new(Slabs { counts: &SHARED_COUNTS, now: None });

/// Owned-copy slab placement defaults on (VGLALALA, vodka#1634).
fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    crate::perf_flags::env_bool(&ON, "LARP_COPY_SLAB", "owned-copy slab heaps")
}

/// A fresh range for an owned copy, or None to commit on its own.
pub(crate) fn place(size: u64) -> Option<(ID3D12Heap, u64, Placed)> {
    let sizing = Sizing::for_card(crate::cardmem::tight_budget(), crate::cardmem::small_budget());
    place_owned(&SLABS, size, enabled(), sizing, |heap_bytes| make(false, heap_bytes))
}

fn place_owned<H: Clone>(
    slabs: &Mutex<Slabs<H>>,
    size: u64,
    enabled: bool,
    sizing: Sizing,
    make: impl FnOnce(u64) -> Option<H>,
) -> Option<(H, u64, Placed)> {
    if !enabled {
        return None;
    }
    let out = slabs.lock().unwrap_or_else(|e| e.into_inner()).place_with_gone(size, sizing, make);
    drop(out.gone);
    out.placed
}

/// Adapted from larpcity/larp#5400. Retain the heap on the resource
/// itself before publishing it, including when it is a staging buffer
/// whose lifetime can extend past the shadow's.
pub(crate) fn shadow_buffer(size: u64, shared: bool) -> Option<(windows::Win32::Graphics::Direct3D12::ID3D12Resource, Placed)> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if size == 0 || size > LARGEST || !crate::perf_flags::env_bool(&ON, "LARP_SHADOW_SLABS", "pool small shadow buffers") {
        return None;
    }
    let (heap, offset, placed) = if shared {
        place_owned(&SHARED, size, true, Sizing::Normal, |heap_bytes| make(true, heap_bytes))?
    } else {
        place(size)?
    };
    let buffer = crate::host::host()?.uav_buffer_from(&heap, offset, size)?;
    if !crate::poolheap::hold(&buffer, &heap) {
        return None;
    }
    crate::host::note_buffer(if shared { "shared" } else { "unordered access" }, &buffer, size);
    Some((buffer, placed))
}

fn properties(shared: bool) -> D3D12_HEAP_PROPERTIES {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, D3D12_HEAP_TYPE_CUSTOM, D3D12_MEMORY_POOL_L0,
    };
    if shared {
        D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        }
    } else {
        D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }
    }
}

fn make(shared: bool, heap_bytes: u64) -> Option<ID3D12Heap> {
    let host = crate::host::host()?;
    // A card-side heap is new VRAM: reserve its `heap_bytes` against the active
    // cardmem sample so multiple slabs in one frame cannot bypass `target()`,
    // automatically rolling back if `CreateHeap` fails. Shared RAM slabs do
    // not consume card VRAM. (skuza-oss/vodka #975.)
    let reservation = if shared {
        None
    } else {
        Some(crate::cardmem::reserve_card_slab(heap_bytes)?)
    };
    let counts = if shared { &SHARED_COUNTS } else { &COUNTS };
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: heap_bytes,
        Properties: properties(shared),
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    let made = unsafe { host.device.CreateHeap(&desc, &mut heap) };
    let Some(heap) = made.as_ref().ok().and(heap) else {
        static SAID: [std::sync::Once; 2] = [const { std::sync::Once::new() }; 2];
        SAID[usize::from(shared)].call_once(|| {
            tracing::warn!(error = ?made.err(), shared, "host copies: no heap to place them in: each is made on its own (said once)")
        });
        return None;
    };
    if let Some(res) = reservation {
        res.commit();
    }
    crate::hostmem::heap(crate::hostmem::Pool::Copies, &heap);
    crate::host::name(&heap, || if shared { "shared buffer copies".to_owned() } else { "GPU buffer copies".to_owned() });
    tracing::debug!(
        shared,
        heap_mb = heap_bytes >> 20,
        live_mb = counts.live.load(Relaxed) >> 20,
        kept_mb = (counts.kept.load(Relaxed) + heap_bytes) >> 20,
        "host copies: a heap made for buffer copies"
    );
    Some(heap)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counts() -> &'static Counts {
        Box::leak(Box::default())
    }

    #[test]
    fn replaced_heap_releases_after_unlock_even_when_growth_fails() {
        use std::sync::Weak;

        struct Probe(Weak<Mutex<Slabs<Arc<Probe>>>>, Arc<AtomicU64>);
        impl Drop for Probe {
            fn drop(&mut self) {
                if let Some(slabs) = self.0.upgrade() {
                    assert!(slabs.try_lock().is_ok(), "heap released under the placement lock");
                    self.1.fetch_add(1, Relaxed);
                }
            }
        }

        for grow in [true, false] {
            let c = counts();
            let slabs = Arc::new(Mutex::new(Slabs { counts: c, now: None }));
            let released = Arc::new(AtomicU64::new(0));
            let make = |_| Arc::new(Probe(Arc::downgrade(&slabs), released.clone()));
            drop(place_owned(&slabs, ALIGN, true, Sizing::Normal, |b| Some(make(b))).unwrap());
            slabs.lock().unwrap().now.as_mut().unwrap().next = HEAP;
            let next = place_owned(&slabs, ALIGN, true, Sizing::Normal, |b| grow.then(|| make(b)));
            assert_eq!(released.load(Relaxed), 1);
            assert_eq!(next.is_some(), grow);
            assert_eq!(slabs.lock().unwrap().now.is_some(), grow);
            assert_eq!(c.kept.load(Relaxed), if grow { HEAP } else { 0 });
            assert_eq!(c.live.load(Relaxed), if grow { ALIGN } else { 0 });
        }
    }

    #[test]
    fn failed_growth_preserves_outstanding_placements_and_allows_retry() {
        let c = counts();
        let slabs = Mutex::new(Slabs { counts: c, now: None });
        let old = place_owned(&slabs, ALIGN, true, Sizing::Normal, |_| Some(1)).unwrap();
        slabs.lock().unwrap().now.as_mut().unwrap().next = HEAP;
        assert!(place_owned(&slabs, ALIGN, true, Sizing::Normal, |_| None).is_none());
        assert_eq!((c.kept.load(Relaxed), c.live.load(Relaxed)), (HEAP, ALIGN));
        let new = place_owned(&slabs, ALIGN, true, Sizing::Normal, |_| Some(2)).unwrap();
        assert_eq!((new.0, new.1), (2, 0));
        assert_eq!(c.kept.load(Relaxed), 2 * HEAP);
        drop(old);
        assert_eq!((c.kept.load(Relaxed), c.live.load(Relaxed)), (HEAP, ALIGN));
    }

    #[test]
    fn disabled_copy_slabs_fall_back_without_allocating_or_consuming_a_range() {
        let c = counts();
        let slabs = Mutex::new(Slabs { counts: c, now: None });
        assert!(place_owned(&slabs, ALIGN, false, Sizing::Normal, |_| unreachable!()).is_none());
        assert!(place_owned(&slabs, ALIGN, true, Sizing::Normal, |_| None).is_none());
        let a = place_owned(&slabs, ALIGN, true, Sizing::Normal, |_| Some(1u32)).unwrap();
        assert!(place_owned(&slabs, ALIGN, false, Sizing::Normal, |_| unreachable!()).is_none());
        let b = place_owned(&slabs, ALIGN, true, Sizing::Normal, |_| unreachable!()).unwrap();
        assert_eq!((a.0, a.1, b.0, b.1), (1, 0, 1, ALIGN));
        assert_eq!((c.live.load(Relaxed), c.kept.load(Relaxed)), (2 * ALIGN, HEAP));
    }

    #[test]
    fn shared_placements_match_the_committed_buffer_mapping_and_have_their_own_budget() {
        use windows::Win32::Graphics::Direct3D12::*;
        let shared = properties(true);
        assert_eq!(shared.Type, D3D12_HEAP_TYPE_CUSTOM);
        assert_eq!(shared.CPUPageProperty, D3D12_CPU_PAGE_PROPERTY_WRITE_BACK);
        assert_eq!(shared.MemoryPoolPreference, D3D12_MEMORY_POOL_L0);
        assert_eq!(properties(false).Type, D3D12_HEAP_TYPE_DEFAULT);
        assert!(!std::ptr::eq(&COUNTS, &SHARED_COUNTS));
        assert!(shadow_buffer(0, true).is_none());
        assert!(shadow_buffer(LARGEST + 1, false).is_none());
    }

    #[test]
    fn copies_are_placed_one_after_another_on_64_kib() {
        assert_eq!(fit(0, 1), Some((0, ALIGN)));
        assert_eq!(fit(ALIGN, 3 * ALIGN), Some((ALIGN, 4 * ALIGN)));
        assert_eq!(fit(ALIGN + 1, ALIGN), Some((2 * ALIGN, 3 * ALIGN)));
    }

    #[test]
    fn a_copy_that_does_not_fit_asks_for_a_new_heap() {
        assert_eq!(fit(HEAP - ALIGN, ALIGN), Some((HEAP - ALIGN, HEAP)));
        assert_eq!(fit(HEAP - ALIGN, ALIGN + 1), None);
        assert_eq!(fit(HEAP, 1), None);
        assert_eq!(fit(u64::MAX - 1, ALIGN), None);
    }

    #[test]
    fn the_largest_copy_fits_a_fresh_heap_many_times() {
        const { assert!(LARGEST <= HEAP / 16) };
        assert_eq!(fit(0, LARGEST), Some((0, LARGEST)));
    }

    #[test]
    fn copies_and_heaps_are_counted_until_let_go() {
        let c = counts();
        let mut slabs = Slabs::<u32> {
            counts: c,
            now: None,
        };
        let a = slabs.place(1, || Some(1)).unwrap();
        let b = slabs.place(ALIGN + 1, || unreachable!()).unwrap();
        assert_eq!((a.0, a.1, b.0, b.1), (1, 0, 1, ALIGN));
        assert_eq!(
            (c.live.load(Relaxed), c.kept.load(Relaxed)),
            (3 * ALIGN, HEAP)
        );
        assert!(slabs.place(LARGEST + 1, || unreachable!()).is_none());
        drop((a, b));
        assert_eq!(c.live.load(Relaxed), 0);
        // The heap placed in now is still kept.
        assert_eq!(c.kept.load(Relaxed), HEAP);
        slabs.now = None;
        assert_eq!(c.kept.load(Relaxed), 0);
    }

    /// Places 200,000 copies of 64 KiB, the `n`th let go `life(n)` copies
    /// later (never for `None`), and checks after each that the heaps kept
    /// stay within twice the most copies alive so far, the slack and the
    /// heap being filled. Returns the copies placed, those left to commit,
    /// and the bytes of copies alive and of heaps kept at the end.
    fn churn(life: impl Fn(u32) -> Option<u32>) -> (u32, u32, u64, u64) {
        let c = counts();
        let mut slabs = Slabs::<u32> {
            counts: c,
            now: None,
        };
        let mut alive: std::collections::BTreeMap<u32, Vec<Placed>> = Default::default();
        let mut forever = Vec::new();
        let (mut placed, mut committed, mut most) = (0, 0, 0);
        for n in 0..200_000u32 {
            alive.remove(&n);
            match slabs.place(ALIGN, || Some(n)) {
                Some((_, _, p)) => {
                    placed += 1;
                    match life(n) {
                        Some(l) => alive.entry(n + l.max(1)).or_default().push(p),
                        None => forever.push(p),
                    }
                }
                None => committed += 1,
            }
            let (live, kept) = (c.live.load(Relaxed), c.kept.load(Relaxed));
            most = most.max(live);
            assert!(
                kept <= 2 * most + SLACK + HEAP,
                "kept {kept} most alive {most} at {n}"
            );
        }
        (
            placed,
            committed,
            c.live.load(Relaxed),
            c.kept.load(Relaxed),
        )
    }

    /// Copies let go after a few hundred others, as a frame's are: all are
    /// placed.
    #[test]
    fn short_lived_copies_are_all_placed() {
        let (placed, committed, _, kept) = churn(|n| Some(200 + n % 300));
        assert_eq!((placed, committed), (200_000, 0));
        // The copies of about two heaps alive at the end.
        assert!(kept <= 3 * HEAP, "kept {kept}");
    }

    /// Lifetimes from one copy to about 100,000, spread: the heaps kept stay
    /// within the bound, and every copy is placed or committed.
    #[test]
    fn staggered_lifetimes_stay_within_the_bound() {
        let (placed, committed, _, _) = churn(|n| Some(n.wrapping_mul(2_654_435_761) % 100_000));
        assert_eq!(placed + committed, 200_000);
    }

    #[test]
    fn tight_and_small_budgets_cap_vram_slab_overhead_and_use_4_mib_heaps_on_six_gb() {
        assert_eq!(Sizing::for_card(false, false), Sizing::Normal);
        assert_eq!(Sizing::for_card(true, false), Sizing::Tight);
        assert_eq!(Sizing::for_card(true, true), Sizing::Small);
        assert_eq!(Sizing::for_card(false, true), Sizing::Small);

        let live = 64 << 20;
        // Normal budget: 16 MiB slabs, cap 2x live + 64 MiB = 192 MiB.
        assert!(may_grow_for(live, 176 << 20, 0, Sizing::Normal));
        assert!(!may_grow_for(live, 192 << 20, 0, Sizing::Normal));
        // Tight (8 GB) budget: 16 MiB slabs, cap 1.5x live + 32 MiB = 128 MiB.
        assert!(may_grow_for(live, 112 << 20, 0, Sizing::Tight));
        assert!(!may_grow_for(live, 128 << 20, 0, Sizing::Tight));
        // Small (6 GB) budget: 4 MiB slabs, cap 1.25x live + 16 MiB = 96 MiB.
        assert!(may_grow_for(live, 92 << 20, 0, Sizing::Small));
        assert!(!may_grow_for(live, 96 << 20, 0, Sizing::Small));

        // Transitioning from Normal (16 MiB pre-latch) to Small (4 MiB post-latch)
        // must subtract each slab's exact original size on drop with zero drift.
        let c = counts();
        let slabs = Mutex::new(Slabs { counts: c, now: None });
        let mut sizes = Vec::new();
        // Fill the pre-latch 16 MiB slab with 16 x 1 MiB live copies.
        let mut pre = Vec::new();
        for _ in 0..(HEAP / LARGEST) {
            let p = place_owned(&slabs, LARGEST, true, Sizing::Normal, |b| {
                sizes.push(b);
                Some(1u32)
            })
            .unwrap();
            pre.push(p);
        }
        assert_eq!((c.live.load(Relaxed), c.kept.load(Relaxed)), (HEAP, HEAP));
        // Now Small latches: next 1 MiB copy opens a 4 MiB slab.
        let post = place_owned(&slabs, LARGEST, true, Sizing::Small, |b| {
            sizes.push(b);
            Some(2u32)
        })
        .unwrap();
        assert_eq!(sizes, [HEAP, HEAP_SMALL]);
        assert_eq!((c.live.load(Relaxed), c.kept.load(Relaxed)), (HEAP + LARGEST, HEAP + HEAP_SMALL));
        // Four 1 MiB copies fill the 4 MiB Small slab exactly; the 5th opens another 4 MiB slab.
        let p2 = place_owned(&slabs, LARGEST, true, Sizing::Small, |_| unreachable!()).unwrap();
        let p3 = place_owned(&slabs, LARGEST, true, Sizing::Small, |_| unreachable!()).unwrap();
        let p4 = place_owned(&slabs, LARGEST, true, Sizing::Small, |_| unreachable!()).unwrap();
        let p5 = place_owned(&slabs, LARGEST, true, Sizing::Small, |b| {
            sizes.push(b);
            Some(3u32)
        })
        .unwrap();
        assert_eq!(sizes, [HEAP, HEAP_SMALL, HEAP_SMALL]);
        assert_eq!(c.kept.load(Relaxed), HEAP + 2 * HEAP_SMALL);
        drop(pre);
        assert_eq!(c.kept.load(Relaxed), 2 * HEAP_SMALL);
        drop((post, p2, p3, p4, p5));
        slabs.lock().unwrap().now = None;
        assert_eq!((c.live.load(Relaxed), c.kept.load(Relaxed)), (0, 0));
    }

    /// One copy in seven kept for good pins every heap: past the bound the
    /// rest are committed on their own, and the heaps kept stay within it.
    #[test]
    fn copies_kept_for_good_fall_back_to_their_own_buffers() {
        let (placed, committed, _, _) = churn(|n| (n % 7 != 0).then_some(300));
        assert!(
            placed > 0 && committed > 0,
            "placed {placed} committed {committed}"
        );
    }
}
