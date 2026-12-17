//! Helpers for the heap buffer views pass (`crate::draw`'s `heap_buffers`).
//!
//! The pass runs once a frame under one lock, and every other thread that
//! records a draw with a shader that picks buffers from the heap by index
//! waits for it. When the title writes thousands of buffer views at once
//! (a weapon raised: its model and the arms'), the pass makes each of them
//! in turn, about 0.35 ms apiece: 2,522 of them held every translating
//! thread for a second in one capture.
//!
//! [`premake`] makes the named slots ahead of the pass's own loop on a few
//! threads of ours that stay (a thread that makes views keeps state of its
//! own that is never let go, `crate::descriptor::stage`'s `MINE`, so the
//! threads are made once), with the pass's thread taking its share. The
//! pass's loop then finds them made. It changes nothing the pass decides:
//! the same slots are made the same way, before the loop rather than in
//! it, and the pass still publishes its frame only after its own loop.
//!
//! `LARP_HEAP_PASS_HELPERS=0` turns it off; a number sets the threads.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

/// Below this many named slots the pass makes them itself.
pub(crate) const MIN_SLOTS: usize = 64;
/// Slots a thread takes at a time.
const CHUNK: usize = 8;

/// One pass's slots to make, for the helpers and the pass's thread.
struct Job {
    /// Per-slot work callback invoked with `(arg0, arg1, slot)`.
    run: fn(usize, usize, u32),
    /// Borrowed context pointer 0, kept live until [`PublishedJob`] drops.
    arg0: usize,
    /// Borrowed context pointer 1, kept live until [`PublishedJob`] drops.
    arg1: usize,
    slots: Box<[u32]>,
    /// The next slot not yet taken.
    next: AtomicUsize,
    /// Active helper leases currently borrowing `arg0`/`arg1`.
    in_flight: AtomicUsize,
}

impl Job {
    /// Takes chunks and makes their slots until none is left (or cancelled).
    fn work(&self) {
        loop {
            if self.next.load(Ordering::Acquire) >= self.slots.len() {
                return;
            }
            let start = self.next.fetch_add(CHUNK, Ordering::AcqRel);
            if start >= self.slots.len() {
                return;
            }
            let end = (start + CHUNK).min(self.slots.len());
            for &index in &self.slots[start..end] {
                (self.run)(self.arg0, self.arg1, index);
            }
        }
    }
}

/// Active helper thread lease on a published [`Job`]. Acquired only under
/// `Pool::lock` while `Some(job)` is published; releasing the last lease
/// wakes [`PublishedJob::drop`], even if the helper unwinds.
struct HelperLease {
    pool: &'static Pool,
    job: Arc<Job>,
}

impl Drop for HelperLease {
    fn drop(&mut self) {
        if self.job.in_flight.fetch_sub(1, Ordering::AcqRel) == 1 {
            let _g = self.pool.lock.lock().unwrap_or_else(|e| e.into_inner());
            self.pool.finished.notify_all();
        }
    }
}

/// Scoped owner of a published [`Job`]. Both on normal exit and on caller
/// panic unwind, stops helpers from claiming new chunks, unpublishes the job
/// under `Pool::lock` so no idle helper can acquire a new lease, and waits
/// until every active [`HelperLease`] exits before borrowed pointers expire.
struct PublishedJob {
    pool: &'static Pool,
    job: Arc<Job>,
}

impl Drop for PublishedJob {
    fn drop(&mut self) {
        self.job.next.store(self.job.slots.len(), Ordering::Release);
        let mut g = self.pool.lock.lock().unwrap_or_else(|e| e.into_inner());
        *g = None;
        while self.job.in_flight.load(Ordering::Acquire) != 0 {
            g = self
                .pool
                .finished
                .wait_timeout(g, std::time::Duration::from_millis(2))
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }
}

struct Pool {
    /// Serializes callers so a concurrent call cannot overwrite an active job.
    serial: Mutex<()>,
    lock: Mutex<Option<Arc<Job>>>,
    /// A job was put up.
    posted: Condvar,
    /// The last active [`HelperLease`] dropped.
    finished: Condvar,
    threads: usize,
}

impl Pool {
    fn new(threads: usize) -> Self {
        Self {
            serial: Mutex::new(()),
            lock: Mutex::new(None),
            posted: Condvar::new(),
            finished: Condvar::new(),
            threads,
        }
    }

    fn helper_loop(&'static self) {
        loop {
            let lease = {
                let mut g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if let Some(job) = g.as_ref()
                        && job.next.load(Ordering::Acquire) < job.slots.len()
                    {
                        // Acquire the lease while still holding `self.lock` so
                        // `PublishedJob::drop` sees either `None` or `in_flight > 0`.
                        job.in_flight.fetch_add(1, Ordering::AcqRel);
                        break HelperLease { pool: self, job: job.clone() };
                    }
                    g = self.posted.wait(g).unwrap_or_else(|e| e.into_inner());
                }
            };
            let _zone = larp_tracy::zone!("heap pass helper: make slots");
            lease.job.work();
            drop(lease);
        }
    }

    fn run_job(&'static self, run: fn(usize, usize, u32), arg0: usize, arg1: usize, slots: &[u32]) {
        let _serial = self.serial.lock().unwrap_or_else(|e| e.into_inner());
        let job = Arc::new(Job {
            run,
            arg0,
            arg1,
            slots: slots.into(),
            next: AtomicUsize::new(0),
            in_flight: AtomicUsize::new(0),
        });
        {
            let mut g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            *g = Some(job.clone());
            self.posted.notify_all();
        }
        let _published = PublishedJob { pool: self, job: job.clone() };
        job.work();
    }
}

fn run_heap_slot(heap: usize, host: usize, index: u32) {
    // SAFETY: `PublishedJob` keeps both `heap` and `host` live until the job is
    // unpublished under `pool.lock` and every active `HelperLease` has dropped
    // (on both normal return and unwind).
    let (heap, host) = unsafe {
        (
            &*(heap as *const crate::descriptor::Heap),
            &*(host as *const crate::descriptor::host::HostHeap),
        )
    };
    // Made as the pass's loop would make it; the loop asks again and takes what
    // is made (a held slot is held then too).
    if let Some(handle) = heap.handle(index) {
        let _ = host.mirror_for_heap_pass(index, handle);
    }
}

fn parse_helpers(asked: Option<&str>, cpus: usize) -> usize {
    match asked.map(str::trim) {
        Some("0" | "off" | "OFF" | "false" | "FALSE" | "no" | "NO") => 0,
        Some(n) if n.parse::<usize>().is_ok() => n.parse::<usize>().unwrap_or(0).min(16),
        _ => (cpus / 2).clamp(2, 6),
    }
}

fn helpers() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        let asked = std::env::var("LARP_HEAP_PASS_HELPERS").ok();
        let cpus = std::thread::available_parallelism().map_or(8, |n| n.get());
        parse_helpers(asked.as_deref(), cpus)
    })
}

fn pool() -> &'static Pool {
    static POOL: OnceLock<Pool> = OnceLock::new();
    POOL.get_or_init(|| {
        let threads = helpers();
        tracing::info!(
            threads,
            "heap buffer views pass: helper threads (LARP_HEAP_PASS_HELPERS)"
        );
        Pool::new(threads)
    })
}

fn start_helpers() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let pool = pool();
        for n in 0..pool.threads {
            let spawned = std::thread::Builder::new().name(format!("heap pass helper {n}")).spawn(move || {
                larp_tracy::thread_name("heap pass helper");
                crate::host::disable_thread_power_throttling();
                pool.helper_loop();
            });
            if let Err(e) = spawned {
                tracing::warn!(error = %e, "heap buffer views pass: a helper thread could not start");
            }
        }
    });
}

/// Makes the buffer views of `slots` of `host` (the host side of `heap`)
/// on the helpers and this thread, and returns once all are made.
pub(crate) fn premake(
    heap: &crate::descriptor::Heap,
    host: &crate::descriptor::host::HostHeap,
    slots: &[u32],
) {
    if slots.len() < MIN_SLOTS || helpers() == 0 {
        return;
    }
    let _zone = larp_tracy::zone!("draw: heap pass premake", "{} slots", slots.len());
    start_helpers();
    pool().run_job(
        run_heap_slot,
        std::ptr::from_ref(heap) as usize,
        std::ptr::from_ref(host) as usize,
        slots,
    );
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize};

    use super::*;

    fn test_pool(threads: usize) -> &'static Pool {
        let pool: &'static Pool = Box::leak(Box::new(Pool::new(threads)));
        for _ in 0..threads {
            std::thread::spawn(move || pool.helper_loop());
        }
        pool
    }

    #[test]
    fn helper_count_scales_with_cpus_and_honors_overrides() {
        assert_eq!(parse_helpers(None, 2), 2);
        assert_eq!(parse_helpers(None, 8), 4);
        assert_eq!(parse_helpers(None, 14), 6);
        assert_eq!(parse_helpers(None, 32), 6);
        for off in ["0", "off", "OFF", "false", "FALSE", "no", "NO", " 0 "] {
            assert_eq!(parse_helpers(Some(off), 16), 0, "{off:?}");
        }
        assert_eq!(parse_helpers(Some("3"), 16), 3);
        assert_eq!(parse_helpers(Some(" 99 "), 16), 16);
        assert_eq!(parse_helpers(Some("bogus"), 12), 6);
    }

    #[test]
    fn parallel_run_completes_every_slot_and_drains_helpers_on_caller_panic() {
        let pool = test_pool(2);

        // 1. Normal completion: every slot is visited exactly once before return.
        let hits: Vec<AtomicUsize> = (0..128).map(|_| AtomicUsize::new(0)).collect();
        let slots: Vec<u32> = (0..128).collect();
        fn count_slot(hits_ptr: usize, _unused: usize, slot: u32) {
            // SAFETY: `hits` lives across `run_job`.
            let hit = unsafe { &*(hits_ptr as *const AtomicUsize).add(slot as usize) };
            hit.fetch_add(1, Ordering::Relaxed);
        }
        pool.run_job(count_slot, hits.as_ptr() as usize, 0, &slots);
        assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));

        // 2. Caller panic unwind: helpers actively running a chunk MUST finish
        //    and release their leases before `run_job` unwinds, so borrowed state
        //    is never observed after unwind.
        struct PanicCtx {
            caller_tid: std::thread::ThreadId,
            helper_entered: AtomicBool,
            unwound: AtomicBool,
            saw_unwound: AtomicBool,
        }
        let ctx = PanicCtx {
            caller_tid: std::thread::current().id(),
            helper_entered: AtomicBool::new(false),
            unwound: AtomicBool::new(false),
            saw_unwound: AtomicBool::new(false),
        };
        fn panic_or_wait(ctx_ptr: usize, _unused: usize, _slot: u32) {
            // SAFETY: `PublishedJob::drop` must wait for all helpers before unwind completes.
            let ctx = unsafe { &*(ctx_ptr as *const PanicCtx) };
            if std::thread::current().id() == ctx.caller_tid {
                // Give a helper a moment to enter a chunk, then panic on the caller.
                let start = std::time::Instant::now();
                while !ctx.helper_entered.load(Ordering::Acquire)
                    && start.elapsed() < std::time::Duration::from_millis(200)
                {
                    std::thread::yield_now();
                }
                panic!("simulated caller panic");
            } else {
                ctx.helper_entered.store(true, Ordering::Release);
                std::thread::sleep(std::time::Duration::from_millis(20));
                if ctx.unwound.load(Ordering::Acquire) {
                    ctx.saw_unwound.store(true, Ordering::Release);
                }
            }
        }
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.run_job(panic_or_wait, std::ptr::from_ref(&ctx) as usize, 0, &slots);
        }));
        assert!(res.is_err());
        // Mark `unwound` right after `run_job` finishes unwinding; no helper may still be inside.
        ctx.unwound.store(true, Ordering::Release);
        std::thread::sleep(std::time::Duration::from_millis(40));
        assert!(!ctx.saw_unwound.load(Ordering::Acquire));
        assert!(pool.lock.lock().unwrap_or_else(|e| e.into_inner()).is_none());
    }
}
