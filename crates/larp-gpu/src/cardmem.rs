//! The card's memory as one budget for the whole layer: what the system
//! allows, what the layer aims to stay under, and what each pool may be
//! asked to give up for it.
//!
//! The system accounts a budget of the card's own memory to the process and
//! does not refuse what goes past it: it moves the excess to the PC's
//! memory, the card then reads it from there, and frames take seconds until
//! the device is removed (two release runs on a card with a budget of
//! 7.1 GB, as a Series S: 11.8 and 13.6 GB in use at the removal). Nothing
//! of the title's sizes itself by the host's card (its budgets are constants
//! by console), so the bound is the layer's to keep. `crate::hostmem` is
//! the account of what each pool holds; this module is what is done with it.
//!
//! **The figures.** The system's budget and use ([`figures`]) are asked once
//! a frame and held: every reader in a frame goes by the same figures, and
//! a copy made on a title thread costs no call into the system. The launch
//! may name a lower budget (`larp run --card-budget`, [`ask`]): for a
//! card other programs share, and for a run on a large card that is to
//! behave as a small one.
//!
//! **The target** is the budget less a margin ([`Figures::target`]): the
//! system's budget moves by hundreds of MB while a title runs, and what no
//! pool names (the runtime's and the driver's own) grows with it. The layer
//! aims to keep the use at or under the target.
//!
//! **The classes.** A pool is of one class ([`Class`]), which says what is
//! done with it when the use nears the target, in this order:
//! - a cache is dropped (the kept mip textures, `crate::mips` `Store::trim`;
//!   free space of the layer's heaps);
//! - what can be placed in the PC's memory instead is placed there
//!   ([`may_place`], asked when a copy is made);
//! - the title's own demand is left to the title, which bounds it by its
//!   stream budget: that budget stepped down while the world ran had the
//!   title retry refused loads tens of thousands of times a frame and shed
//!   slowly, so nothing here moves it; the player can ask for coarser
//!   streamed textures (the texture detail, [`ask_texture_drop`]), and the
//!   streaming pressure ([`Pressure`]) thins far textures first while the
//!   pool refuses or the card is past its target, which the title then
//!   streams by its own level choice;
//! - the rest is required and is never refused.
//!
//! What was given up is counted in every build and said with the account's
//! line ([`line`]).

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use crate::hostmem::Pool;

pub(crate) mod placeline;

/// What may be done with a pool's memory when the use nears the target
/// (module comment), in the order it is done.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Class {
    /// Held to save work, made again from what the title or the layer still
    /// has: dropped first.
    Cache = 0,
    /// On the card for speed, with a variant in the PC's memory.
    Placeable,
    /// What the title streams, bounded by its own stream budget.
    TitleDemand,
    /// What the title's frame cannot do without.
    Required,
}

/// Every class, in [`Class`]'s order, with its name in the line.
pub(crate) const CLASSES: [(Class, &str); 4] = [
    (Class::Cache, "cache"),
    (Class::Placeable, "placeable"),
    (Class::TitleDemand, "the title's streaming"),
    (Class::Required, "required"),
];

/// The class of `pool`'s memory on the card. The streamed textures are two
/// classes in one pool: the kept ones are a cache, counted apart by the
/// caller (`crate::mips::kept_bytes`).
pub(crate) fn class(pool: Pool) -> Class {
    match pool {
        Pool::Streamed | Pool::Geometry => Class::TitleDemand,
        Pool::Copies | Pool::Bind => Class::Placeable,
        Pool::Textures
        | Pool::FedHeap
        | Pool::RayTracing
        | Pool::FrameGen
        | Pool::Sharpen
        | Pool::RayReconstruction
        | Pool::Upload
        | Pool::ReadBack
        | Pool::Diagnostics
        | Pool::AliasPool => Class::Required,
    }
}

/// The budget the launch asked for, in bytes; 0: the system's.
static ASKED: AtomicU64 = AtomicU64::new(0);

/// The launch names a budget of the card's memory (`larp run
/// --card-budget`), in bytes: it takes the place of the system's where it
/// is lower. Call before the title runs.
pub fn ask(budget: Option<u64>) {
    ASKED.store(budget.unwrap_or(0), Relaxed);
    if let Some(b) = budget {
        tracing::info!("card memory: budget {} MB (--card-budget); the lower of it and the system's holds", b >> 20);
    }
}

/// The card's memory as the layer goes by it, in bytes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Figures {
    /// The budget: the system's, or the launch's where that is lower.
    pub(crate) budget: u64,
    /// The system's own budget.
    pub(crate) system: u64,
    /// The card's own memory in use, by the system's count.
    pub(crate) used: u64,
}

impl Figures {
    /// What the layer aims to stay under: the budget less a margin. On a
    /// tight-budget card (under [`SHARE_UNDER`]) the margin is a twelfth of
    /// the budget, at least [`MARGIN_TIGHT`]: what no pool names (the
    /// runtime's and the driver's own) grows into a thin margin there, and
    /// past the budget the system pages until the device is removed, so the
    /// gated pools stop that much earlier. Larger cards keep a
    /// thirty-second, at least [`MARGIN_LEAST`].
    /// (LarpCity PR #5691; tight margin adapted from skuza-oss/vodka #547.)
    pub(crate) fn target(&self) -> u64 {
        let margin = if self.budget < SHARE_UNDER {
            (self.budget / 12).max(MARGIN_TIGHT)
        } else {
            (self.budget / 32).max(MARGIN_LEAST)
        };
        self.budget.saturating_sub(margin)
    }

    /// Respect a lower launch budget. A zero DXGI budget gives no usable limit.
    pub(crate) fn over_budget(&self) -> bool {
        self.budget != 0 && self.used > self.budget
    }

    /// Adapted from Testgithub-cpu's VODKA #1377. Keep the nearest band
    /// whole within the margin. Past the budget, allow both near-band
    /// drops as in VGLALALA's vodka-rdna 9cd83d07, even without refusals -
    /// graduated on a tight-budget card ([`over_budget_policy`]), where mild
    /// overruns hold [`CARD_OVER_MOST`] (#2766) while deeper physical-VRAM
    /// overruns step to level 3 / 4 (`+384 / +640 MiB` on `< 6.5 GiB`
    /// 6 GB-class budgets; `+512 / +1024 MiB` on larger tight budgets).
    fn pressure_floor(&self) -> u32 {
        self.pressure_floor_with(over_budget_policy(self.budget))
    }

    fn pressure_floor_with(&self, policy: OverBudgetPolicy) -> u32 {
        if self.over_budget() {
            match policy {
                OverBudgetPolicy::Uncapped => MOST_PRESSURE,
                OverBudgetPolicy::Capped => CARD_OVER_MOST,
                OverBudgetPolicy::Graduated => {
                    let excess = self.used.saturating_sub(self.budget);
                    let (l3, l4) = severe_over_thresholds(self.budget);
                    if excess > l4 {
                        MOST_PRESSURE
                    } else if excess > l3 {
                        3
                    } else {
                        CARD_OVER_MOST
                    }
                }
            }
        } else if self.budget != 0 && self.used > self.target() {
            CARD_OVER_MOST
        } else {
            0
        }
    }

    /// [`Self::pressure_floor`] with a fixed over-budget ceiling (`#[cfg(test)]`).
    #[cfg(test)]
    fn pressure_floor_capped(&self, over_budget: u32) -> u32 {
        if self.over_budget() {
            over_budget
        } else if self.budget != 0 && self.used > self.target() {
            CARD_OVER_MOST
        } else {
            0
        }
    }

    /// The free space the streamed textures' heaps are held at while the
    /// use is near the target (`crate::mips` `Store::trim`): what the
    /// textures of the next frames take with no heap made. On a
    /// tight-budget card just [`RESERVE_TIGHT`], so evicted textures give
    /// their heaps' space back sooner; elsewhere a sixteenth of the budget,
    /// between [`RESERVE_LEAST`] and [`RESERVE_MOST`].
    pub(crate) fn reserve(&self) -> u64 {
        if self.budget < SHARE_UNDER {
            RESERVE_TIGHT
        } else {
            (self.budget / 16).clamp(RESERVE_LEAST, RESERVE_MOST)
        }
    }
}

/// The least margin between the budget and the target. (A sixteenth of the
/// budget, at least 256 MB, held a 6 GB card at 4.7-4.8 GB of a budget of
/// 5226 MB that never moved, with streamed textures thinned for want of
/// room.)
/// (LarpCity PR #5691.)
const MARGIN_LEAST: u64 = 160 << 20;
/// The least margin on a tight-budget card ([`Figures::target`]): a twelfth
/// of the budget there is usually the wider term; this binds small budgets.
/// (Adapted from skuza-oss/vodka #547.)
const MARGIN_TIGHT: u64 = 384 << 20;
/// The bounds of [`Figures::reserve`], and its tight-budget value.
const RESERVE_LEAST: u64 = 256 << 20;
const RESERVE_MOST: u64 = 1 << 30;
const RESERVE_TIGHT: u64 = 128 << 20;

/// How long figures are held when no frame begins (a load).
const HELD: Duration = Duration::from_millis(50);

/// The last look at the system: the frame and the time of it, what it
/// gave, and the published texture and copy heap bytes then.
#[derive(Clone, Copy, Default)]
struct Look {
    frame: u64,
    at: Option<Instant>,
    figures: Option<Figures>,
    heaps: u64,
    slabs: u64,
    placed: u64,
    /// Standalone card-side copy bytes (`crate::shadow::uploaded_copy`) whose
    /// `CreateCommittedResource` is still in flight (not yet reflected in DXGI
    /// `figures.used`). Survives `refresh_look` until commit or rollback.
    slabs_pending: u64,
    /// Standalone card-side copy bytes committed within the active `LOOK`
    /// sample (cleared when `refresh_look` reads fresh DXGI figures).
    slabs_committed: u64,
    over_since: Option<u64>,
}

impl Look {
    fn slab_bytes(&self) -> u64 {
        self.slabs_pending.saturating_add(self.slabs_committed)
    }

    #[cfg(test)]
    fn reset_sample(&mut self, figures: Option<Figures>, heaps: u64) {
        self.figures = figures;
        self.heaps = heaps;
        self.placed = 0;
        self.slabs_committed = 0;
    }
}

static LOOK: Mutex<Look> = Mutex::new(Look {
    frame: 0,
    at: None,
    figures: None,
    heaps: 0,
    slabs: 0,
    placed: 0,
    slabs_pending: 0,
    slabs_committed: 0,
    over_since: None,
});

/// The figures of this frame and the streamed textures' heaps' bytes at the
/// look that gave them, plus copies admitted since. Ask the system on the
/// first call of a frame and after [`HELD`] where none begins.
fn look() -> Look {
    let mut l = LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    refresh_look(&mut l);
    *l
}

fn refresh_look(l: &mut Look) {
    let frame = crate::frame::current();
    if l.at.is_some_and(|at| l.frame == frame && at.elapsed() < HELD) {
        return;
    }
    // Only published slabs may be absorbed by this sample. Reservations
    // still in CreateHeap remain charged across a frame boundary.
    l.slabs = crate::ownedslab::stats().1;
    l.record(frame, fresh_figures());
    l.heaps = crate::texheap::bytes().map_or(0, |[heaps, _]| heaps);
    l.placed = 0;
    l.slabs_committed = 0;
    l.at = Some(Instant::now());
    add(LOOKS, 1);
    if pressure_figures(l.figures).is_some_and(|f| f.used > f.target()) {
        add(LOOKS_OVER, 1);
    }
}

/// A zero budget gives no pressure signal. Keep the raw sample for accounting.
fn pressure_figures(card: Option<Figures>) -> Option<Figures> {
    card.filter(|f| f.budget != 0)
}

/// Sample after a large allocation without resetting this frame's placement accounting.
pub(crate) fn fresh_figures() -> Option<Figures> {
    let asked = ASKED.load(Relaxed);
    crate::host::host().and_then(|h| h.video_memory()).map(|[system, used, ..]| Figures {
        budget: if asked == 0 { system } else { system.min(asked) },
        system,
        used,
    })
}

/// The card's memory as the layer goes by it this frame; `None`: the
/// system reports no figures.
pub(crate) fn figures() -> Option<Figures> {
    look().figures
}

/// The texture detail the player asked for (`larp_game` `settings.rs`
/// `Target::TextureDetail`): how many levels below the title's choice every
/// streamed texture is asked for, 0 to 2. The title's own band choice is
/// replaced whole by one that takes this many bands off its answer
/// (`apps/larp` `hooks.rs` `stream_band`); the title then drops the
/// levels through its own jobs and sets its own views. Textures loaded
/// whole with their resource have no bands and keep every level.
static TEXTURE_DROP: AtomicU64 = AtomicU64::new(0);

/// Whether the title's band choice is the layer's (`stream_band` placed).
static TEXTURE_DROP_PLACED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The player's texture detail: `levels` below the title's choice.
pub fn ask_texture_drop(levels: u32) {
    let levels = levels.min(MOST_TEXTURE_DROP);
    if TEXTURE_DROP.swap(u64::from(levels), Relaxed) != u64::from(levels) {
        tracing::info!("card memory: streamed textures {levels} levels below the title's choice");
    }
}

/// The most levels [`ask_texture_drop`] takes: the bands are four, and the
/// coarsest stays.
const MOST_TEXTURE_DROP: u32 = 2;

/// The levels below the title's choice; read at every band the title
/// chooses.
pub fn texture_drop() -> u32 {
    TEXTURE_DROP.load(Relaxed) as u32
}

/// The levels below the title's choice for a texture the title put in
/// `band` (0 the coarsest, 3 the finest and nearest): the player's texture
/// detail, or the streaming pressure's where that asks for more
/// ([`Pressure`]). Called at every band the title chooses; the pressure is
/// stepped by the frame ([`pressure_tick`]), not here: the title chooses
/// bands only when it looks at a texture again, which may be seldom.
/// (LarpCity PR #5691.)
pub fn band_drop(band: u32) -> u32 {
    BAND_CALLS.fetch_add(1, Relaxed);
    texture_drop().max(adaptive_drop(PRESSURE_LEVEL.load(Relaxed) as u32, band))
}

/// Bands chosen since the start, for the pressure's periodic line.
static BAND_CALLS: AtomicU64 = AtomicU64::new(0);

/// The levels the streaming pressure `level` takes off a texture in `band`:
/// the farthest bands first, the nearest last, so what is in front of the
/// camera keeps its detail longest.
///
/// | level | bands 0-1 (far) | band 2 | band 3 (near) |
/// |-------|-----------------|--------|---------------|
/// | 0     | 0               | 0      | 0             |
/// | 1     | 1               | 0      | 0             |
/// | 2     | 1               | 1      | 0             |
/// | 3     | 2               | 1      | 1             |
/// | 4     | 2               | 2      | 2             |
/// (LarpCity PR #5691.)
pub(crate) fn adaptive_drop(level: u32, band: u32) -> u32 {
    let far = band <= 1;
    match level {
        0 => 0,
        1 => u32::from(far),
        2 => u32::from(band <= 2),
        3 => 1 + u32::from(far),
        _ => MOST_TEXTURE_DROP,
    }
}

/// The streaming pressure: how far the streamed textures are thinned below
/// the title's choice, by distance ([`adaptive_drop`]), so the title's
/// streamed pool and the card hold what is near and needed now.
///
/// The title's streaming is sized for a console's memory. On a small card
/// its pool fills, and the title then retries the loads refused at the
/// pool's budget without end: tens of millions of refusals a minute, each
/// under its pager's lock, the CPU spent on them and the refused models
/// (roads, faces) and their lighting left out (#3080). Thinning far textures
/// gives that room back to what is near, which the title then streams by its
/// own jobs; its own priorities and prefetch by motion stay its own.
///
/// Stepped once a frame: up one level after [`RAISE_FRAMES`] frames in a row
/// with refusals the elastic budget cannot absorb or below the card's
/// [pressure floor](Figures::pressure_floor). Down one after a calm of
/// [`LOWER_FRAMES`] frames (no refusals, the pool under nine tenths of its
/// budget, pressure above the card's floor), the calm
/// asked for doubling each time a lowering is undone soon after
/// ([`BOUNCE_FRAMES`]), up to [`MOST_BOUNCES`] doublings. A card with room
/// stays at level 0: nothing changes there.
/// (LarpCity PR #5691.)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Pressure {
    pub(crate) level: u32,
    /// Frames in a row under pressure, and calm.
    hot: u32,
    calm: u32,
    /// Lowerings undone soon after, which lengthen the calm asked for.
    bounces: u32,
    /// Frames since the last lowering (saturating).
    since_lower: u32,
    /// The highest level refusals raised to (lowered with the level). Only
    /// these levels are held by a full pool: levels 3 and 4 raised by the
    /// card past its budget alone thin the nearest textures, and a full
    /// pool is the title's normal state, so holding them there left those
    /// textures blurred for the rest of the session (#2503, #2654).
    /// (Adapted from skuza-oss/vodka #2669.)
    refused_level: u32,
}

/// One frame's figures for [`Pressure::step`].
/// (LarpCity PR #5691.)
#[derive(Debug, Clone, Copy)]
pub(crate) struct Sample {
    /// Refusals remaining after accounting for an increase in the pool budget.
    pub(crate) refused: u64,
    /// The pool's use in thousandths of its budget.
    pub(crate) pool_milli: u64,
    /// The level the card alone asks for, or zero without a usable budget.
    pub(crate) card_floor: u32,
}

pub(crate) const MOST_PRESSURE: u32 = 4;
/// The most the card past its target but within budget asks for (far and middle
/// bands thinned, the nearest whole).
const CARD_OVER_MOST: u32 = 2;

/// Policy for card-only streaming pressure past the hard DXGI budget
/// (`LARP_NEAR_THIN_OVER_BUDGET`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OverBudgetPolicy {
    /// Always raise to [`MOST_PRESSURE`] once `used > budget` (large cards,
    /// or explicit `LARP_NEAR_THIN_OVER_BUDGET=1`).
    Uncapped,
    /// Strictly cap card-only pressure at [`CARD_OVER_MOST`] (`2`), even on
    /// severe overruns (explicit `LARP_NEAR_THIN_OVER_BUDGET=0`).
    Capped,
    /// Default on tight-budget cards (`< SHARE_UNDER`): hold [`CARD_OVER_MOST`]
    /// (`2`) for mild overruns (`<= 512 MiB` past budget, preserving #2766
    /// crisp near textures), step to `3` once `> 512 MiB` past budget, and
    /// unlock [`MOST_PRESSURE`] (`4`) once `> 1024 MiB` past budget to relieve
    /// severe physical-VRAM thrashing. Unwinds cleanly via [`Pressure::step`]
    /// once VRAM returns under the thresholds.
    Graduated,
}

/// Over-budget excess thresholds for [`OverBudgetPolicy::Graduated`].
const SEVERE_OVER_L3: u64 = 512 << 20;
const SEVERE_OVER_L4: u64 = 1024 << 20;
/// Earlier graduated over-budget thresholds on 6 GB-class budgets (`< 6.5 GiB`
/// DXGI budget, e.g. RTX 3060 6 GB with ~5226 MiB DXGI budget / 5994 MiB
/// physical VRAM): step to level 3 past `+384 MiB` (avoiding premature 2-level
/// distant-texture blur on mild driving spikes) and level 4 past `+640 MiB`
/// before physical VRAM saturates into WDDM paging.
const SEVERE_OVER_L3_SMALL: u64 = 384 << 20;
const SEVERE_OVER_L4_SMALL: u64 = 640 << 20;

fn severe_over_thresholds(budget: u64) -> (u64, u64) {
    if is_small_budget(budget) {
        (SEVERE_OVER_L3_SMALL, SEVERE_OVER_L4_SMALL)
    } else {
        (SEVERE_OVER_L3, SEVERE_OVER_L4)
    }
}

/// The over-budget pressure policy for the run (`LARP_NEAR_THIN_OVER_BUDGET`).
/// Since v0.7.2 (#1905) crossing the hard budget may raise card-only pressure
/// to [`MOST_PRESSURE`]; #2807 capped tight-budget cards (`< SHARE_UNDER`) at
/// [`CARD_OVER_MOST`] so mild overruns keep the nearest band sharp (#2766).
/// When unset on tight cards, [`OverBudgetPolicy::Graduated`] keeps level 2
/// for mild overruns while adding a graduated escape valve (level 3 / 4 past
/// `+384 / +640 MiB` on `< 6.5 GiB` budgets or `+512 / +1024 MiB` on larger
/// tight cards) if VRAM overflows deeply into WDDM paging.
/// `LARP_NEAR_THIN_OVER_BUDGET=1` requests [`OverBudgetPolicy::Uncapped`],
/// `=0` strictly caps at level 2 anywhere; pool refusals still reach
/// [`MOST_PRESSURE`] either way.
fn over_budget_policy(budget: u64) -> OverBudgetPolicy {
    static VALUE: std::sync::LazyLock<Option<String>> =
        std::sync::LazyLock::new(|| std::env::var("LARP_NEAR_THIN_OVER_BUDGET").ok());
    let policy = over_budget_policy_for(VALUE.as_deref(), budget < SHARE_UNDER);
    if policy != OverBudgetPolicy::Uncapped {
        static SAID: std::sync::Once = std::sync::Once::new();
        let (l3, l4) = severe_over_thresholds(budget);
        SAID.call_once(|| match policy {
            OverBudgetPolicy::Capped => tracing::info!(
                level = CARD_OVER_MOST,
                "streaming pressure: a card past its budget alone thins no nearer than level {CARD_OVER_MOST} \
                 (LARP_NEAR_THIN_OVER_BUDGET=0); pool refusals still reach {MOST_PRESSURE}"
            ),
            OverBudgetPolicy::Graduated => tracing::info!(
                mild_level = CARD_OVER_MOST,
                severe_l3_mb = l3 >> 20,
                severe_l4_mb = l4 >> 20,
                "streaming pressure: tight card holds level {CARD_OVER_MOST} for mild overruns and graduates \
                 to 3/{MOST_PRESSURE} past +{}/+{} MiB over budget (LARP_NEAR_THIN_OVER_BUDGET overrides)",
                l3 >> 20,
                l4 >> 20
            ),
            OverBudgetPolicy::Uncapped => {}
        });
    }
    policy
}

fn over_budget_policy_for(value: Option<&str>, tight: bool) -> OverBudgetPolicy {
    match value.map(str::trim) {
        Some(v)
            if v.eq_ignore_ascii_case("1")
                || v.eq_ignore_ascii_case("on")
                || v.eq_ignore_ascii_case("true")
                || v.eq_ignore_ascii_case("yes") =>
        {
            OverBudgetPolicy::Uncapped
        }
        Some(v)
            if v.eq_ignore_ascii_case("0")
                || v.eq_ignore_ascii_case("off")
                || v.eq_ignore_ascii_case("false")
                || v.eq_ignore_ascii_case("no") =>
        {
            OverBudgetPolicy::Capped
        }
        _ if tight => OverBudgetPolicy::Graduated,
        _ => OverBudgetPolicy::Uncapped,
    }
}

/// Mild over-budget floor for the switch's value on a tight-budget card.
#[cfg(test)]
fn over_budget_floor_for(value: Option<&str>, tight: bool) -> u32 {
    match over_budget_policy_for(value, tight) {
        OverBudgetPolicy::Uncapped => MOST_PRESSURE,
        OverBudgetPolicy::Capped | OverBudgetPolicy::Graduated => CARD_OVER_MOST,
    }
}
const RAISE_FRAMES: u32 = 8;
const LOWER_FRAMES: u32 = 450;
const BOUNCE_FRAMES: u32 = 300;
const MOST_BOUNCES: u32 = 3;

impl Default for Pressure {
    fn default() -> Self {
        Self::NEW
    }
}

impl Pressure {
    /// At level 0, with no lowering behind it.
    const NEW: Pressure = Pressure { level: 0, hot: 0, calm: 0, bounces: 0, since_lower: u32::MAX, refused_level: 0 };

    /// Steps by one frame's figures; the new level if it changed.
    pub(crate) fn step(&mut self, s: Sample) -> Option<u32> {
        self.since_lower = self.since_lower.saturating_add(1);
        // Use the same floor for raising and recovery. A return to the
        // margin allows levels 4 and 3 to unwind while still holding 2.
        let floor = if s.refused > 0 { MOST_PRESSURE } else { s.card_floor };
        if self.level < floor {
            self.calm = 0;
            self.hot += 1;
            if self.hot >= RAISE_FRAMES {
                self.hot = 0;
                if self.since_lower <= BOUNCE_FRAMES {
                    self.bounces = (self.bounces + 1).min(MOST_BOUNCES);
                }
                self.level += 1;
                if s.refused > 0 {
                    self.refused_level = self.level;
                }
                return Some(self.level);
            }
            return None;
        }
        self.hot = 0;
        let full_holds = s.pool_milli >= 900 && self.level <= self.refused_level.max(CARD_OVER_MOST);
        if full_holds || self.level == floor {
            self.calm = 0;
            return None;
        }
        self.calm += 1;
        if self.level > 0 && self.calm >= LOWER_FRAMES << self.bounces {
            self.calm = 0;
            self.level -= 1;
            self.refused_level = self.refused_level.min(self.level);
            self.since_lower = 0;
            if self.level == 0 {
                self.bounces = self.bounces.saturating_sub(1);
            }
            return Some(self.level);
        }
        None
    }
}

/// [`Pressure::level`], read at every band.
static PRESSURE_LEVEL: AtomicU64 = AtomicU64::new(0);
/// The frame the pressure was last stepped in.
static PRESSURE_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
/// The pressure, cumulative refusal counts and observations since the last summary.
static PRESSURE: Mutex<(Pressure, Refusals, BudgetWindow)> =
    Mutex::new((Pressure::NEW, Refusals { budget: 0, space: 0 }, BudgetWindow::EMPTY));

/// A brief spike or budget cut can be gone by the next summary (#1236, #1239).
/// Adapted from hodenbaer's VODKA #1201 (1d8e69f1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BudgetWindow {
    samples: u64,
    over_target: u64,
    at_budget: u64,
    min_headroom_mb: Option<i64>,
    refused: u64,
}

impl BudgetWindow {
    const EMPTY: Self = Self { samples: 0, over_target: 0, at_budget: 0, min_headroom_mb: None, refused: 0 };

    fn observe(&mut self, frame: u64, card: Option<Figures>, refused: u64) -> Option<(Figures, Self)> {
        // Count all pool refusals, including ones the elastic budget can absorb.
        // Keep the interval if DXGI has no usable budget on the summary frame.
        self.refused = self.refused.saturating_add(refused);
        let f = card.filter(|f| f.budget != 0)?;
        self.samples += 1;
        self.over_target += u64::from(f.used > f.target());
        self.at_budget += u64::from(f.used >= f.budget);
        // Pair usage with this sample's effective budget. Subtract before
        // rounding down to MiB so even a one-byte overrun stays negative.
        let room = ((i128::from(f.budget) - i128::from(f.used)) >> 20) as i64;
        self.min_headroom_mb = Some(self.min_headroom_mb.map_or(room, |min| min.min(room)));
        frame.is_multiple_of(SUMMARY_FRAMES).then(|| (f, std::mem::replace(self, Self::EMPTY)))
    }
}

#[derive(Default)]
struct Refusals {
    budget: u64,
    space: u64,
}

impl Refusals {
    // The same budget delta drives the elastic step and its pressure decision.
    fn sample(&mut self, budget: u64, space: u64) -> Self {
        let delta = Self { budget: budget.saturating_sub(self.budget), space: space.saturating_sub(self.space) };
        *self = Self { budget, space };
        delta
    }
}

/// A budget refusal while the pool is growing can be retried with more room.
/// An allocation that did not fit the arena still needs relief. Use the actual
/// increase, including the last step to the ceiling (adapted from Ki4o112's
/// VODKA #1174 and #1199 for #962).
fn shortage(refused: u64, space: u64, budget: u64, next_budget: Option<u64>) -> u64 {
    if next_budget.is_some_and(|next| next > budget) { space } else { refused }
}

/// Steps the pressure once for the title's frame `frame`; called as the
/// frame begins (`crate::frame`). A second call for the same frame does
/// nothing.
/// (LarpCity PR #5691: compaction cadence hook.)
pub(crate) fn pressure_tick(frame: u64) {
    let last = PRESSURE_FRAME.load(Relaxed);
    if last == frame || PRESSURE_FRAME.compare_exchange(last, frame, Relaxed, Relaxed).is_err() {
        return;
    }
    let card = figures();
    // Only this function accesses PRESSURE, always by try_lock. Serialize
    // the sample and elastic step so two ticks cannot consume the same event.
    let Ok(mut g) = PRESSURE.try_lock() else { return };
    let Some((budget_total, space_total, used, budget)) = crate::pager::pressure_sample() else { return };
    let (p, seen, window) = &mut *g;
    let delta = seen.sample(budget_total, space_total);
    let refused = delta.budget.saturating_add(delta.space);
    // Without a usable budget, keep the pool size and count real refusals.
    let next_budget = pressure_figures(card)
        .and_then(|f| crate::pager::elastic_tick(f.used, texture_heap_room(), f.target(), delta.budget));
    let card_floor = card.as_ref().map_or(0, Figures::pressure_floor);
    let pool_milli = if budget == 0 { 0 } else { (u128::from(used) * 1000 / u128::from(budget)) as u64 };
    let shortage = shortage(refused, delta.space, budget, next_budget);
    if let Some(level) = p.step(Sample { refused: shortage, pool_milli, card_floor }) {
        PRESSURE_LEVEL.store(u64::from(level), Relaxed);
        tracing::info!(
            level,
            pool_mb = used >> 20,
            budget_mb = budget >> 20,
            refused,
            shortage,
            card_over = card_floor != 0,
            card_over_budget = card.as_ref().is_some_and(Figures::over_budget),
            "streaming pressure: far streamed textures thinned to level {level} of {MOST_PRESSURE} (0: as the title \
             chooses); the nearest keep their detail longest"
        );
    }
    if let Some((f, interval)) = window.observe(frame, card, refused) {
        let level = p.level;
        drop(g);
        summary(level, used, budget, refused, f, interval);
    }
}

/// Free space in the texture heaps the pool's next textures are placed in,
/// less one heap (the allocator keeps one empty): room under the card's
/// target for the elastic budget (`crate::pager`).
/// (LarpCity PR #5691.)
fn texture_heap_room() -> u64 {
    crate::texheap::bytes().map_or(0, |[heaps, taken]| {
        heaps.saturating_sub(taken).saturating_sub(crate::texheap::block())
    })
}

/// Frames between two [`summary`] lines (about half a minute at 30).
const SUMMARY_FRAMES: u64 = 900;

// Adapted from readmet3xt-lab/Beer-by-Foxhound 8605958 (GPL-3.0-or-later).
// Sample only for the periodic summary. Missing counters must not look like
// zero headroom when a query is unsupported.
#[cfg(windows)]
fn host_memory_mb() -> [Option<u64>; 4] {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let mut process = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    let mut system = MEMORYSTATUSEX { dwLength: size_of::<MEMORYSTATUSEX>() as u32, ..Default::default() };
    // SAFETY: our current process and two writable structures of the declared sizes.
    let process_ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut process, process.cb) } != 0;
    // SAFETY: dwLength names the size of the provided output structure.
    let system_ok = unsafe { GlobalMemoryStatusEx(&mut system) } != 0;
    [
        process_ok.then_some(process.WorkingSetSize as u64 >> 20),
        process_ok.then_some(process.PagefileUsage as u64 >> 20),
        system_ok.then_some(system.ullAvailPhys >> 20),
        system_ok.then_some(system.ullAvailPageFile >> 20),
    ]
}

/// The card's memory in one line, in every build: the use against the
/// budget and target, the streamed textures' heaps and what they hold, the
/// compaction (`crate::mips` `compact`), the pool and the pressure. The
/// figures a run on a small card is judged by.
/// (LarpCity PR #5691.)
fn summary(level: u32, pool: u64, pool_budget: u64, refused: u64, f: Figures, interval: BudgetWindow) {
    let mb = |b: u64| b >> 20;
    let (heaps, taken) = crate::texheap::blocks()
        .zip(crate::texheap::bytes())
        .map_or((0, 0), |([_, pooled, all], [_, taken])| (pooled, taken.saturating_sub(all.saturating_sub(pooled))));
    let [moved, moved_bytes, dropped, no_room] = crate::mips::compacted();
    let a = crate::hostmem::now();
    let pools = a
        .largest(crate::hostmem::Place::Card)
        .iter()
        .map(|(pool, bytes)| format!("{pool:?} {}", mb(*bytes)))
        .collect::<Vec<_>>()
        .join(", ");
    let free = mb(a.free[crate::hostmem::Place::Card as usize]);
    let (slab_live, slab_kept) = crate::ownedslab::stats();
    let rt = crate::rt::memory();
    #[cfg(windows)]
    let [ram_mb, committed_mb, pc_ram_free_mb, pc_commit_free_mb] = host_memory_mb();
    #[cfg(not(windows))]
    let [ram_mb, committed_mb, pc_ram_free_mb, pc_commit_free_mb] = [None::<u64>; 4];
    tracing::info!(
        pools = %pools,
        ram_mb,
        committed_mb,
        pc_ram_free_mb,
        pc_commit_free_mb,
        free_in_layer_heaps_mb = free,
        card_mb = mb(f.used),
        budget_mb = mb(f.budget),
        target_mb = mb(f.target()),
        budget_samples = interval.samples,
        over_target_samples = interval.over_target,
        at_budget_samples = interval.at_budget,
        min_headroom_mb = interval.min_headroom_mb,
        window_refused = interval.refused,
        heaps_mb = mb(heaps),
        taken_mb = mb(taken),
        kept_mb = mb(crate::mips::kept_bytes()),
        moved,
        moved_mb = mb(moved_bytes),
        dropped,
        no_room,
        pool_mb = mb(pool),
        pool_budget_mb = mb(pool_budget),
        refused,
        level,
        // (Each host pipeline's code lies in the card's memory in no pool:
        // what the driver holds grows with them.)
        pipelines = { let [made, loaded, ..] = crate::pipeline::host_counts(); made + loaded },
        // Logical copies overlap their physical heaps. Never add these gauges.
        copies_owned_mb = mb(crate::shadow::owned_copies()[1] + crate::shadow::uploaded_copies()[1]),
        copies_uploaded_card_mb = mb(crate::shadow::uploaded_card_bytes()),
        copies_uploaded_total_mb = mb(crate::shadow::uploaded_copies()[1]),
        copies_mapped_win_mb = mb(crate::shadow::MAPPED[0].load(Relaxed)),
        copies_slab_live_mb = mb(slab_live),
        copies_slab_kept_mb = mb(slab_kept),
        rt_slabs = mb(rt.slabs),
        rt_leased = mb(rt.leased),
        rt_slab_count = rt.slab_count,
        rt_own_slabs = rt.own_slabs,
        rt_title_in_slabs = mb(rt.title_in_slabs),
        rt_positions_held = mb(rt.positions_held),
        rt_positions_used = mb(rt.positions_used),
        rt_blocks_held = mb(rt.blocks_held),
        rt_transient = mb(rt.transient),
        rt_live_tables = mb(rt.live_tables),
        compact_unread = rt.compact_unread,
        compacted = rt.compacted,
        compacted_from_mb = mb(rt.compacted_from),
        compacted_to_mb = mb(rt.compacted_to),
        compactions_abandoned = rt.compactions_abandoned,
        "card memory summary"
    );
    #[cfg(feature = "diagnostics")]
    placeline::pressure_log::summary();
}

/// The streaming pressure's level now, for the menu and the panel.
/// (LarpCity PR #5691.)
pub fn pressure_level() -> u32 {
    PRESSURE_LEVEL.load(Relaxed) as u32
}

/// True when VRAM streaming pressure is active (`pressure_level() >= 1`).
pub fn mip_pressure() -> bool {
    PRESSURE_LEVEL.load(Relaxed) >= 1
}

/// The title's band choice is the layer's: [`ask_texture_drop`] reaches it.
pub fn texture_drop_placed() {
    TEXTURE_DROP_PLACED.store(true, Relaxed);
}

/// The texture detail's line for the menu: empty when it takes effect.
pub fn texture_drop_status() -> String {
    if TEXTURE_DROP_PLACED.load(Relaxed) {
        String::new()
    } else {
        "not in effect: the title's band choice is not the layer's on this build".to_owned()
    }
}

/// Price both texture and DEFAULT copy heap growth since the DXGI sample.
/// Published and in-flight slab capacity are counted once in `ownedslab::reserved()`,
/// while standalone card copy reservations are tracked via `Look::slab_bytes()`.
pub(crate) fn may_grow(bytes: u64) -> bool {
    may_grow_after(look(), crate::texheap::bytes().map(|[heaps, _]| heaps), crate::ownedslab::reserved(), bytes)
}

fn may_grow_after(l: Look, heaps: Option<u64>, slabs: u64, bytes: u64) -> bool {
    let Some(f) = l.figures else { return true };
    let grown = heaps.map_or(0, |heaps| heaps.saturating_sub(l.heaps));
    fits_growth(
        f.target(),
        f.used,
        l.placed.saturating_add(l.slab_bytes()),
        grown,
        slabs.saturating_sub(l.slabs),
        bytes,
    )
}

fn fits_growth(target: u64, used: u64, placed: u64, grown: u64, slabs: u64, bytes: u64) -> bool {
    u128::from(used) + u128::from(placed) + u128::from(grown) + u128::from(slabs) + u128::from(bytes)
        <= u128::from(target)
}

/// VRAM reservation for a standalone card-side copy buffer outside
/// `crate::ownedslab` (e.g. `crate::shadow::uploaded_copy`'s
/// `CreateCommittedResource` path; slab heaps themselves are accounted
/// separately via `crate::ownedslab::reserved()` and must never double-charge
/// here). Held in `Look::slabs_pending` across creation so concurrent sample
/// refreshes cannot drop an in-flight allocation; [`Self::commit`] moves it to
/// `Look::slabs_committed`, while dropping without committing rolls it back.
pub(crate) struct SlabReservation {
    bytes: u64,
}

impl SlabReservation {
    pub(crate) fn commit(mut self) {
        let bytes = std::mem::take(&mut self.bytes);
        if bytes == 0 {
            return;
        }
        let mut l = LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        commit_slab_in(&mut l, bytes);
    }
}

impl Drop for SlabReservation {
    fn drop(&mut self) {
        if self.bytes == 0 {
            return;
        }
        let mut l = LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        rollback_slab_in(&mut l, self.bytes);
    }
}

fn account_slab_in(l: &mut Look, bytes: u64) -> u64 {
    l.slabs_pending = l.slabs_pending.saturating_add(bytes);
    bytes
}

fn reserve_slab_in(l: &mut Look, texheap_now: u64, ownedslab_now: u64, bytes: u64) -> Option<u64> {
    if let Some(f) = l.figures {
        let grown = texheap_now.saturating_sub(l.heaps);
        let slabs = ownedslab_now.saturating_sub(l.slabs);
        if !fits_growth(f.target(), f.used, l.placed.saturating_add(l.slab_bytes()), grown, slabs, bytes) {
            return None;
        }
    }
    Some(account_slab_in(l, bytes))
}

fn commit_slab_in(l: &mut Look, bytes: u64) {
    l.slabs_pending = l.slabs_pending.saturating_sub(bytes);
    l.slabs_committed = l.slabs_committed.saturating_add(bytes);
}

fn rollback_slab_in(l: &mut Look, bytes: u64) {
    l.slabs_pending = l.slabs_pending.saturating_sub(bytes);
}

/// Reserves `bytes` of VRAM headroom for a standalone card-side copy buffer
/// outside `crate::ownedslab`, preventing multiple allocations within or across
/// sample refreshes from bypassing `target()`. Call [`SlabReservation::commit`]
/// once creation succeeds; dropping on failure automatically rolls back.
pub(crate) fn reserve_card_slab(bytes: u64) -> Option<SlabReservation> {
    let mut l = LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    refresh_look(&mut l);
    let texheap_now = crate::texheap::bytes().map_or(0, |[heaps, _]| heaps);
    let ownedslab_now = crate::ownedslab::reserved();
    let reserved = reserve_slab_in(&mut l, texheap_now, ownedslab_now, bytes)?;
    Some(SlabReservation { bytes: reserved })
}

/// Unconditionally accounts `bytes` in `Look::slabs_pending` for a required
/// card-side allocation (such as an emergency fallback when L0 spill cannot be
/// used), so concurrent allocations and sample refreshes immediately observe
/// the VRAM growth. Call [`SlabReservation::commit`] on success; dropping rolls
/// back on failure.
pub(crate) fn account_card_slab(bytes: u64) -> SlabReservation {
    let mut l = LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    refresh_look(&mut l);
    let reserved = account_slab_in(&mut l, bytes);
    SlabReservation { bytes: reserved }
}

/// Whether a copy of title memory of `bytes` may be made in the card's
/// memory instead of the PC's (`crate::shadow`): with it the use stays
/// under the copy admission limit ([`copy_placement_cap`]). Copies are made as
/// the world loads, before its textures and targets are on the card: the
/// fifth is theirs.
/// With no figures, it may. What was allowed since the frame's look is
/// counted with the use: a load makes many copies between two looks.
pub(crate) fn may_place(bytes: u64) -> bool {
    let mut look = LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    refresh_look(&mut look);
    let Some(f) = look.figures else { return true };
    if bytes > look.room(f) {
        return false;
    }
    look.placed += bytes;
    true
}

impl Look {
    fn record(&mut self, frame: u64, figures: Option<Figures>) {
        if frame < self.frame || frame > self.frame.saturating_add(1) {
            self.over_since = None;
        }
        if pressure_figures(figures).is_some_and(|f| f.used > f.target()) {
            self.over_since.get_or_insert(frame);
        } else {
            self.over_since = None;
        }
        self.frame = frame;
        self.figures = figures;
    }

    fn demote_due(&self, pending: u64, force: bool) -> bool {
        let Some(f) = pressure_figures(self.figures) else { return false };
        let sustained = self.over_since.is_some_and(|first| self.frame.saturating_sub(first) >= 2);
        (force || f.budget < SHARE_UNDER)
            && (f.used >= f.budget || sustained)
            && f.used.saturating_sub(pending) > f.target().saturating_sub(128 << 20)
    }

    fn room(&self, f: Figures) -> u64 {
        static RESERVE: std::sync::LazyLock<Option<u64>> = std::sync::LazyLock::new(|| {
            std::env::var("LARP_COPY_ADMIT_RESERVE_MB").ok()?.trim().parse::<u64>().ok()
                .map(|mib| mib.saturating_mul(1 << 20))
        });
        let upscaler = upscaler_on() || (*RESERVE != Some(0) && crate::xefg::presents());
        let cap = copy_placement_cap(f.budget, upscaler, *RESERVE);
        let slabs = crate::ownedslab::reserved().saturating_sub(self.slabs);
        cap.saturating_sub(f.used)
            .saturating_sub(self.placed)
            .saturating_sub(self.slab_bytes())
            .saturating_sub(slabs)
    }
}

/// Keep the placement reserve separate from texture pressure and compaction.
/// An explicit zero restores the original cap, including its RR/FG allowance.
fn copy_placement_cap(budget: u64, upscaler: bool, reserve: Option<u64>) -> u64 {
    let room = match reserve {
        Some(0) => return placement_cap(budget, upscaler),
        Some(bytes) => bytes,
        None if budget >= SHARE_UNDER => 0,
        None if upscaler => 768 << 20,
        None => 512 << 20,
    };
    (budget / 10 * 8).saturating_sub(room).max(budget / 2)
}

/// Nonblocking recheck for the shadow owner. The caller owns the mode
/// switch and supplies bytes already scheduled for release.
#[allow(dead_code)]
pub(crate) fn demote_due(pending: u64, force: bool) -> bool {
    LOOK.try_lock().is_ok_and(|l| {
        l.frame == crate::frame::current() && l.at.is_some_and(|at| at.elapsed() < HELD) && l.demote_due(pending, force)
    })
}

/// Arm the promotion cooldown after publishing a cold mirror demotion.
#[allow(dead_code)]
pub(crate) fn note_demotion(frame: u64) {
    placeline::COOLDOWN_UNTIL.fetch_max(frame.saturating_add(600), Relaxed);
}

#[cfg(test)]
fn has_placement_room_in(
    f: Figures,
    texheap_grown: u64,
    placed_and_slabs: u64,
    bytes: u64,
    upscaler: bool,
    reserve: Option<u64>,
) -> bool {
    if f.budget == 0 {
        return true;
    }
    let cap = copy_placement_cap(f.budget, upscaler, reserve);
    let used = f.used.saturating_add(texheap_grown).saturating_add(placed_and_slabs);
    bytes <= cap.saturating_sub(used)
}

/// Read-only check of whether `bytes` still fits under [`copy_placement_cap`],
/// accounting for texture-heap growth, pending placements and card-side slabs
/// since the active sample. Unlike [`may_place`], this does not mutate
/// `look.placed` (callers that still allocate on card account via
/// [`reserve_card_slab`] or [`account_card_slab`]). With no figures (or zero
/// budget), returns `true`.
pub(crate) fn has_placement_room(bytes: u64) -> bool {
    let mut look = LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    refresh_look(&mut look);
    let Some(f) = look.figures else { return true };
    if f.budget == 0 {
        return true;
    }
    let grown = crate::texheap::bytes().map_or(0, |[heaps, _]| heaps.saturating_sub(look.heaps));
    bytes <= look.room(f).saturating_sub(grown)
}

/// What the copies leave on a card under [`SHARE_UNDER`] for Ray
/// Reconstruction or frame generation, past the fifth: their own targets
/// and input copies, and what NGX and Streamline make for themselves, which
/// no pool names. An estimate, not a measurement: at a 1440p render the
/// guides are about 100 MB and frame generation's input copies 30 to 45 MB
/// a frame held, and the runtimes' own share is not reported.
const UPSCALER_ROOM: u64 = 512 << 20;

/// The legacy placement limit, still used for texture compaction: four
/// fifths of the budget, less [`UPSCALER_ROOM`] on a card under
/// [`SHARE_UNDER`] while Ray Reconstruction or frame generation is on. A
/// copy past it is placed in the PC's memory, which costs reads over the
/// bus; past the budget the system pages and the device is removed.
fn placement_cap(budget: u64, upscaler: bool) -> u64 {
    let cap = budget / 10 * 8;
    if budget < SHARE_UNDER && upscaler { cap.saturating_sub(UPSCALER_ROOM) } else { cap }
}

/// Whether Ray Reconstruction or frame generation is on, so takes card
/// memory of its own ([`placement_cap`]).
fn upscaler_on() -> bool {
    crate::rr::ready() || crate::dlssfg::generated_each() > 0
}

/// Start checking for stranded texture memory once sampled use passes the
/// legacy placement cap, or sooner if the card is within 256 MiB of its target.
/// A copy can still spill earlier because [`may_place`] also counts the
/// request and placements since the sample. Adapted from Arkenoz's VODKA #1008.
pub(crate) fn compaction_threshold(f: Figures) -> u64 {
    compaction_threshold_for(f, upscaler_on())
}

pub(crate) fn compaction_threshold_for(f: Figures, upscaler: bool) -> u64 {
    f.target().saturating_sub(256 << 20).min(placement_cap(f.budget, upscaler))
}

fn placement_room() -> u64 {
    let mut look = LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    refresh_look(&mut look);
    look.figures.map_or(0, |f| look.room(f))
}

/// Whether the host copies of the title's alias pool share memory as the
/// title's resources share pages (`crate::poolheap`): on a card whose
/// budget is under [`SHARE_UNDER`]. Sharing saves memory and nothing else,
/// so a card with room keeps a host copy of its own for each resource.
/// `LARP_ALIAS_SHARE=1` or `0` says it for the run, whatever the card.
pub(crate) fn share_pool() -> bool {
    static ASKED: std::sync::LazyLock<Option<bool>> =
        std::sync::LazyLock::new(|| match std::env::var("LARP_ALIAS_SHARE").as_deref() {
            Ok("1") => Some(true),
            Ok("0") => Some(false),
            _ => None,
        });
    // By the first figures there are, and then for the run: the budget
    // moves while the title runs, and a pool laid out is not taken apart.
    static BY_BUDGET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    ASKED.unwrap_or_else(|| match BY_BUDGET.get() {
        Some(&share) => share,
        None => figures().is_some_and(|f| *BY_BUDGET.get_or_init(|| f.budget < SHARE_UNDER)),
    })
}

/// Whether `budget` falls in the tight-budget class (`> 0` and `< SHARE_UNDER`).
pub(crate) fn is_tight_budget(budget: u64) -> bool {
    budget != 0 && budget < SHARE_UNDER
}

/// Latches a budget classification into `cell` only once a non-zero DXGI budget
/// is observed; a transient `None` or `budget == 0` sample returns `false`
/// without permanently poisoning the cached result. `sample` is evaluated lazily
/// only while `cell` is uninitialized so cached hot-path reads avoid locking `LOOK`.
fn latch_budget_class(
    cell: &std::sync::OnceLock<bool>,
    sample: impl FnOnce() -> Option<Figures>,
    classify: fn(u64) -> bool,
) -> bool {
    match cell.get() {
        Some(&value) => value,
        None => sample()
            .filter(|f| f.budget != 0)
            .is_some_and(|f| *cell.get_or_init(|| classify(f.budget))),
    }
}

/// Whether the card's budget is under [`SHARE_UNDER`] (e.g. 8 GB GPUs),
/// independent of `LARP_ALIAS_SHARE`: used to pick smaller streamed-texture
/// pool blocks to curb heap slack and WDDM paging near the VRAM budget.
/// Cached once a non-zero budget is observed.
pub(crate) fn tight_budget() -> bool {
    static TIGHT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    latch_budget_class(&TIGHT, figures, is_tight_budget)
}

/// Budget cutoff for 6 GB class cards (Windows DXGI budget ~5.0–5.4 GiB vs
/// ~7.0–7.2 GiB on 8 GB cards).
pub(crate) const SMALL_BUDGET_UNDER: u64 = 6656 << 20;

/// Whether `budget` falls in the 6 GB class (`> 0` and `< SMALL_BUDGET_UNDER`).
pub(crate) fn is_small_budget(budget: u64) -> bool {
    budget != 0 && budget < SMALL_BUDGET_UNDER
}

/// Whether the card's DXGI budget is in the 6 GB class (`< SMALL_BUDGET_UNDER`),
/// cached once a non-zero budget is observed.
pub(crate) fn small_budget() -> bool {
    static SMALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    latch_budget_class(&SMALL, figures, is_small_budget)
}

/// The budget under which the alias pool's host copies share memory
/// ([`share_pool`]): as a Series S, with a host copy each, the layer held
/// 9.4 to 9.7 GB on the card. (The system's budget is under the card's
/// size: a card of 10 GB has about 9.)
const SHARE_UNDER: u64 = 10 << 30;

// What was given up and what went past the target, since the last line.
const LOOKS: usize = 0;
const LOOKS_OVER: usize = 1;
/// Kept textures dropped for the target, and their bytes.
pub(crate) const KEPT_DROPPED: usize = 2;
pub(crate) const KEPT_DROPPED_BYTES: usize = 3;
/// Textures placed in a heap made past the target (no room in the heaps
/// there were), and textures larger than a heap, given one of their own.
pub(crate) const PAST_TARGET: usize = 4;
pub(crate) const OWN_HEAP: usize = 5;
/// Streamed textures placed; those of them placed on 4 KiB, and the bytes
/// that took less than the default alignment would have
/// (`crate::texheap`).
pub(crate) const PLACED: usize = 6;
pub(crate) const PLACED_SMALL: usize = 7;
pub(crate) const PLACED_SMALL_SAVED: usize = 8;
const COUNTS: usize = 9;

static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

/// Counts `n` of `what` (one of the constants above).
pub(crate) fn add(what: usize, n: u64) {
    COUNT[what].fetch_add(n, Relaxed);
}

/// The budget's part of the account's line (`crate::hostmem` `line`), with
/// `kept` bytes of kept textures and the account `a`; the counts are since
/// the last call.
pub(crate) fn line(a: &crate::hostmem::Account, kept: u64) -> String {
    let c: [u64; COUNTS] = std::array::from_fn(|i| COUNT[i].swap(0, Relaxed));
    let mb = |b: u64| b >> 20;
    let Some(f) = figures() else {
        return "; the card's budget: the system reports no figures, so nothing is bounded".to_owned();
    };
    let mut by = [0u64; CLASSES.len()];
    for (pool, bytes) in a.largest(crate::hostmem::Place::Card) {
        by[class(pool) as usize] += bytes;
    }
    // The kept textures are the streamed pool's cache; the heaps' free
    // space is nobody's.
    let kept = kept.min(by[Class::TitleDemand as usize]);
    by[Class::TitleDemand as usize] -= kept;
    by[Class::Cache as usize] += kept + a.free[crate::hostmem::Place::Card as usize];
    let named: u64 = by.iter().sum();
    by[Class::Required as usize] += f.used.saturating_sub(named);
    let classes = CLASSES.iter().map(|&(class, name)| format!("{name} {}", mb(by[class as usize]))).collect::<Vec<_>>().join(", ");
    let heaps = crate::texheap::blocks().map_or(String::new(), |[blocks, pooled, all]| {
        let taken = crate::texheap::bytes().map_or(0, |[_, taken]| taken.saturating_sub(all.saturating_sub(pooled)));
        let [moved, moved_bytes, dropped, no_room] = crate::mips::compacted();
        format!(
            "; the streamed textures' heaps: {blocks} blocks ({} MB pooled, {} MB of them taken), {} MB in heaps of one \
             texture; compacted since the start: {moved} textures moved ({} MB), {dropped} kept ones dropped from \
             sparse heaps, {no_room} moves with no room",
            mb(pooled),
            mb(taken),
            mb(all.saturating_sub(pooled)),
            mb(moved_bytes)
        )
    });
    format!(
        "; the card's budget: target {} of a budget of {}{}, the use {} it by {}; by class: {classes} (what no pool names \
         is with the required){heaps}; since the last line: {} of {} looks over the target, {} kept textures dropped for \
         it ({} MB), {} textures placed in a heap made past it, {} given a heap of their own; of {} streamed textures \
         placed {} on 4 KiB, {} MB less than at 64 KiB",
        mb(f.target()),
        mb(f.budget),
        if f.budget < f.system { " (--card-budget)" } else { "" },
        if f.used > f.target() { "over" } else { "under" },
        mb(f.used.abs_diff(f.target())),
        c[LOOKS_OVER],
        c[LOOKS],
        c[KEPT_DROPPED],
        mb(c[KEPT_DROPPED_BYTES]),
        c[PAST_TARGET],
        c[OWN_HEAP],
        c[PLACED],
        c[PLACED_SMALL],
        mb(c[PLACED_SMALL_SAVED]),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;
    /// A Series S-like budget: what the system gives an 8 GB card.
    const EIGHT_GB_BUDGET: u64 = 71 * GIB / 10;

    #[test]
    fn zero_budget_skips_pressure_sampling_but_keeps_refusals() {
        let invalid = Figures { budget: 0, system: 0, used: 4 * GIB };
        let sample = pressure_figures(Some(invalid));
        assert!(sample.is_none());
        assert_eq!(shortage(7, 2, GIB, sample.map(|f| f.target())), 7);
        let valid = Figures { budget: 3 * GIB, system: 3 * GIB, ..invalid };
        assert!(pressure_figures(Some(valid)).is_some_and(|f| f.used > f.target()));
    }

    #[test]
    fn growth_counts_copies_since_sample() {
        assert!(fits_growth(100, 70, 10, 15, 0, 5));
        assert!(!fits_growth(100, 70, 10, 15, 0, 6));
        assert!(fits_growth(100, 70, 0, 15, 0, 6));
        assert!(!fits_growth(u64::MAX, u64::MAX, 1, 0, 0, 1));
    }

    #[test]
    fn heap_growth_check_counts_copies_admitted_since_the_look() {
        let f = Figures { budget: 8 * GIB, system: 8 * GIB, used: 6 * GIB };
        let room = f.target() - f.used;
        // 64 MiB of heap growth since the look, and copies admitted since.
        let grown = 64 << 20;
        let at_look = GIB;
        let heaps = Some(at_look + grown);
        let mut l = Look { figures: Some(f), heaps: at_look, ..Look::default() };
        assert!(may_grow_after(l, heaps, 0, room - grown));
        l.placed = 1;
        assert!(!may_grow_after(l, heaps, 0, room - grown));
        assert!(may_grow_after(l, heaps, 0, room - grown - 1));
        assert!(may_grow_after(Look::default(), heaps, u64::MAX, u64::MAX));
    }

    #[test]
    fn slab_growth_and_in_flight_capacity_are_priced_once() {
        let slab = 16 << 20;
        let mut f = Figures { budget: 8 * GIB, system: 8 * GIB, used: 0 };
        f.used = f.target() - slab - 3;
        let l = Look { figures: Some(f), slabs: GIB, heaps: GIB, placed: 1, ..Look::default() };
        assert!(may_grow_after(l, Some(GIB + 2), GIB, slab));
        assert!(!may_grow_after(l, Some(GIB + 2), GIB + slab, slab));
        assert!(may_grow_after(l, Some(GIB + 2), GIB + slab, 0));
        assert!(!may_grow_after(l, Some(GIB + 2), GIB + slab, 1));
        assert!(may_grow_after(l, Some(GIB + 2), 0, slab));
    }

    #[cfg(windows)]
    #[test]
    fn summary_samples_process_and_system_memory() {
        let [ram, committed, ram_free, commit_free] = host_memory_mb();
        assert!(ram.is_some_and(|mb| mb > 0));
        assert!(committed.is_some());
        assert!(ram_free.is_some());
        assert!(commit_free.is_some());
    }

    #[test]
    fn budget_window_pairs_each_use_with_its_effective_budget_and_resets_after_reporting() {
        let mut window = BudgetWindow::EMPTY;
        let f = Figures { budget: 7 * GIB, system: 8 * GIB, used: 7 * GIB - (16 << 20) };
        assert!(window.observe(1, Some(f), 2).is_none());
        assert_eq!(window.min_headroom_mb, Some(16));
        let capped = Figures { budget: 5 * GIB, used: 5 * GIB, ..f };
        assert!(window.observe(2, Some(capped), 0).is_none());
        assert_eq!(window.min_headroom_mb, Some(0));
        assert!(window.observe(3, Some(Figures { used: capped.used + 1, ..capped }), 4).is_none());
        let recovered = Figures { used: f.target(), ..f };
        let (last, report) = window.observe(SUMMARY_FRAMES, Some(recovered), 1).unwrap();
        assert_eq!(last.used, f.target());
        assert_eq!(report.min_headroom_mb, Some(-1));
        assert_eq!((report.samples, report.over_target, report.at_budget, report.refused), (4, 3, 2, 7));
        assert_eq!(window, BudgetWindow::EMPTY);
        let (_, next) = window.observe(2 * SUMMARY_FRAMES, Some(f), 0).unwrap();
        assert_eq!((next.samples, next.min_headroom_mb, next.refused), (1, Some(16), 0));
    }

    #[test]
    fn budget_window_retains_refusals_and_prior_samples_until_a_valid_summary() {
        let mut window = BudgetWindow::EMPTY;
        let f = Figures { budget: 7 * GIB, system: 8 * GIB, used: 7 * GIB + 1 };
        assert!(window.observe(1, Some(f), 0).is_none());
        assert!(window.observe(SUMMARY_FRAMES, None, 12).is_none());
        assert!(window.observe(2 * SUMMARY_FRAMES, Some(Figures { budget: 0, ..f }), 3).is_none());
        let (_, report) = window.observe(3 * SUMMARY_FRAMES, Some(Figures { used: 0, ..f }), 0).unwrap();
        assert_eq!((report.samples, report.over_target, report.at_budget, report.refused), (2, 1, 1, 15));
        assert_eq!(report.min_headroom_mb, Some(-1));
    }

    #[test]
    fn an_eight_gb_card_keeps_room_for_the_upscaler_and_frame_generation() {
        let plain = placement_cap(EIGHT_GB_BUDGET, false);
        let upscaled = placement_cap(EIGHT_GB_BUDGET, true);
        assert_eq!(plain, EIGHT_GB_BUDGET / 10 * 8, "with neither on, as before");
        assert_eq!(plain - upscaled, UPSCALER_ROOM);
        assert_eq!(copy_placement_cap(EIGHT_GB_BUDGET, true, Some(0)), upscaled);
        assert_eq!(copy_placement_cap(EIGHT_GB_BUDGET, false, Some(0)), plain);
    }

    #[test]
    fn demotion_needs_consecutive_samples_and_stops_at_projected_headroom() {
        let mut l = Look::default();
        let mut f = Figures { budget: 6 * GIB, system: 6 * GIB, used: 0 };
        f.used = f.target() + 1;
        for frame in [1, 1, 2, 4, 5] {
            l.record(frame, Some(f));
            assert!(!l.demote_due(0, false));
        }
        l.record(6, Some(f));
        assert!(l.demote_due(128 << 20, false));
        assert!(!l.demote_due((128 << 20) + 1, false));
        l.record(7, None);
        assert!(!l.demote_due(0, true));
        l.record(8, Some(Figures { used: f.budget, ..f }));
        assert!(l.demote_due(0, false));
        l.record(9, Some(Figures { used: SHARE_UNDER, budget: SHARE_UNDER, ..f }));
        assert!(!l.demote_due(0, false));
        assert!(l.demote_due(0, true));
        l.record(10, Some(Figures { budget: 0, ..f }));
        assert!(!l.demote_due(0, true));
    }

    #[test]
    fn tight_copy_reserve_does_not_move_pressure_or_compaction() {
        for budget in [5226 << 20, 7064 << 20, SHARE_UNDER, 11500 << 20] {
            let f = Figures { budget, system: budget, used: 0 };
            let base = budget / 10 * 8;
            for upscaler in [false, true] {
                let tight = budget < SHARE_UNDER;
                let reserve = if !tight { 0 } else if upscaler { 768 << 20 } else { 512 << 20 };
                let legacy = base - if tight && upscaler { UPSCALER_ROOM } else { 0 };
                let expected_target = if tight {
                    budget - (budget / 12).max(MARGIN_TIGHT)
                } else {
                    budget - (budget / 32).max(MARGIN_LEAST)
                };
                assert_eq!(copy_placement_cap(budget, upscaler, None), base - reserve);
                assert_eq!(copy_placement_cap(budget, upscaler, Some(0)), legacy);
                assert_eq!(copy_placement_cap(budget, upscaler, Some(u64::MAX)), budget / 2);
                assert_eq!(copy_placement_cap(budget, upscaler, Some(1 << 20)), base - (1 << 20));
                assert_eq!(compaction_threshold_for(f, upscaler), legacy);
                assert_eq!(f.target(), expected_target);
            }
        }
        assert_eq!(copy_placement_cap(GIB, true, None), GIB / 2);
    }

    #[test]
    fn cards_with_room_place_as_before_with_the_upscaler_on() {
        for budget in [SHARE_UNDER, 15 * GIB, 16 * GIB, 22 * GIB, 24 * GIB] {
            assert_eq!(placement_cap(budget, true), budget / 10 * 8, "budget {} MB", budget >> 20);
            assert_eq!(placement_cap(budget, false), budget / 10 * 8);
        }
    }

    #[test]
    fn tight_cards_keep_a_wider_target_margin_and_smaller_reserve() {
        // (LarpCity PR #5691: a thirty-second there; skuza-oss/vodka #547:
        // a twelfth, at least MARGIN_TIGHT, on a tight-budget card.)
        let f = Figures { budget: EIGHT_GB_BUDGET, system: EIGHT_GB_BUDGET, used: 0 };
        assert_eq!(f.target(), EIGHT_GB_BUDGET - (EIGHT_GB_BUDGET / 12).max(MARGIN_TIGHT));
        assert_eq!(f.reserve(), RESERVE_TIGHT);
        let big = Figures { budget: 16 * GIB, system: 16 * GIB, used: 0 };
        assert_eq!(big.target(), 16 * GIB - (16 * GIB / 32).max(MARGIN_LEAST));
        assert_eq!(big.reserve(), (16 * GIB / 16).clamp(RESERVE_LEAST, RESERVE_MOST));
    }

    #[test]
    fn compaction_threshold_aligns_with_placement_cap() {
        let card = |budget| Figures { budget, system: budget, used: 0 };
        let f = card(EIGHT_GB_BUDGET);
        let plain = compaction_threshold_for(f, false);
        assert_eq!(plain, placement_cap(f.budget, false));
        assert!(plain < f.target() - (256 << 20));
        assert_eq!(compaction_threshold_for(f, true), plain - UPSCALER_ROOM);
        for budget in [SHARE_UNDER, 16 * GIB] {
            assert_eq!(compaction_threshold_for(card(budget), true), placement_cap(budget, false));
        }
        // On a tiny budget, `target() - 256 MiB` is tighter than the plain 80% placement cap.
        let tiny = card(2 * GIB);
        assert_eq!(compaction_threshold_for(tiny, false), tiny.target() - (256 << 20));
        assert!(tiny.target() - (256 << 20) < placement_cap(tiny.budget, false));
        assert_eq!(compaction_threshold_for(card(256 << 20), false), 0);
    }

    // LarpCity PR #5691: the streaming pressure.
    const PRESSED: Sample = Sample { refused: 1000, pool_milli: 1000, card_floor: 0 };
    const CALM: Sample = Sample { refused: 0, pool_milli: 700, card_floor: 0 };
    const OVER_TARGET: Sample = Sample { card_floor: CARD_OVER_MOST, ..CALM };

    fn run(p: &mut Pressure, s: Sample, frames: u32) -> Vec<u32> {
        (0..frames).filter_map(|_| p.step(s)).collect()
    }

    #[test]
    fn far_bands_are_thinned_first_and_the_nearest_last() {
        for level in 0..=MOST_PRESSURE {
            for band in 0..3 {
                assert!(adaptive_drop(level, band) >= adaptive_drop(level, band + 1), "level {level} band {band}");
            }
            if level < MOST_PRESSURE {
                for band in 0..=3 {
                    assert!(adaptive_drop(level, band) <= adaptive_drop(level + 1, band));
                }
            }
        }
        assert_eq!((0..=3).map(|b| adaptive_drop(0, b)).collect::<Vec<_>>(), [0, 0, 0, 0]);
        assert_eq!((0..=3).map(|b| adaptive_drop(1, b)).collect::<Vec<_>>(), [1, 1, 0, 0]);
        assert_eq!((0..=3).map(|b| adaptive_drop(2, b)).collect::<Vec<_>>(), [1, 1, 1, 0]);
        assert_eq!((0..=3).map(|b| adaptive_drop(3, b)).collect::<Vec<_>>(), [2, 2, 1, 1]);
        assert_eq!((0..=3).map(|b| adaptive_drop(MOST_PRESSURE, b)).collect::<Vec<_>>(), [2, 2, 2, 2]);
    }

    #[test]
    fn a_card_with_room_is_never_thinned() {
        let mut p = Pressure::default();
        assert!(run(&mut p, CALM, 10_000).is_empty());
        assert!(run(&mut p, Sample { pool_milli: 950, ..CALM }, 10_000).is_empty());
        assert_eq!(p.level, 0);
    }

    #[test]
    fn budget_growth_prevents_thinning_until_the_pool_stops_growing() {
        let mut p = Pressure::default();
        let mut budget = 3977 << 20;
        for _ in 0..RAISE_FRAMES * MOST_PRESSURE {
            let next = budget + (32 << 20);
            let refused = shortage(102, 0, budget, Some(next));
            assert_eq!(p.step(Sample { refused, ..PRESSED }), None);
            budget = next;
        }
        assert_eq!(p.level, 0);
        let refused = shortage(102, 0, budget, None);
        assert_eq!(run(&mut p, Sample { refused, ..PRESSED }, RAISE_FRAMES), [1]);
        assert_eq!(shortage(102, 0, budget, Some(budget)), 102);
        assert_eq!(shortage(102, 0, budget, Some(budget - 1)), 102);
    }

    #[test]
    fn a_space_refusal_is_counted_once_across_growing_and_steady_frames() {
        for grows_first in [true, false] {
            let mut seen = Refusals::default();
            for delayed in [false, true] {
                let mut charges = 0;
                for i in 0..2 {
                    let grows = grows_first == (i == 0);
                    let budget = seen.budget + u64::from(grows);
                    let space = seen.space + u64::from(delayed == (i == 1));
                    let d = seen.sample(budget, space);
                    let next = (d.budget > 0).then_some(2);
                    charges += shortage(d.budget + d.space, d.space, 1, next);
                }
                assert_eq!(charges, 1);
            }
        }
    }

    #[test]
    fn pool_growth_does_not_hide_arena_or_card_pressure() {
        let mut p = Pressure::default();
        let mixed = shortage(102, 2, 4 * GIB, Some(4 * GIB + (32 << 20)));
        assert_eq!(mixed, 2);
        assert_eq!(run(&mut p, Sample { refused: mixed, ..PRESSED }, RAISE_FRAMES), [1]);
        let covered = shortage(102, 0, 4 * GIB, Some(4 * GIB + (32 << 20)));
        let over = Sample { refused: covered, card_floor: CARD_OVER_MOST, ..PRESSED };
        assert_eq!(run(&mut p, over, RAISE_FRAMES * MOST_PRESSURE), [CARD_OVER_MOST]);
    }

    #[test]
    fn refusals_raise_fast_and_calm_lowers_slowly() {
        let mut p = Pressure::default();
        assert_eq!(run(&mut p, PRESSED, RAISE_FRAMES * MOST_PRESSURE), [1, 2, 3, 4]);
        // Held at the most.
        assert!(run(&mut p, PRESSED, 1000).is_empty());
        // A full pool that takes what it asks for holds the level.
        assert!(run(&mut p, Sample { pool_milli: 990, ..CALM }, 10_000).is_empty());
        assert_eq!(run(&mut p, CALM, LOWER_FRAMES - 1), Vec::<u32>::new());
        assert_eq!(run(&mut p, CALM, 1), [3]);
        // The card past its target presses as refusals do.
        let mut q = Pressure::default();
        assert_eq!(run(&mut q, OVER_TARGET, RAISE_FRAMES), [1]);
    }

    #[test]
    fn a_small_cards_target_keeps_the_tight_margin() {
        let f = |budget: u64| Figures { budget, system: budget, used: 0 };
        // A 6 GB laptop's budget: 5226 MB, a twelfth under it on a tight card.
        assert_eq!(f(5226 << 20).target(), (5226 << 20) - ((5226 << 20) / 12).max(MARGIN_TIGHT));
        // A small budget keeps the tight least margin.
        assert_eq!(f(4096 << 20).target(), (4096 - 384) << 20);
        // A large one a thirty-second.
        assert_eq!(f(16 << 30).target(), (16 << 30) - (512 << 20));
    }

    #[test]
    fn the_card_past_its_target_thins_far_bands_only_and_holds() {
        let mut p = Pressure::default();
        // Raised to the card's most and held there, however long.
        assert_eq!(run(&mut p, OVER_TARGET, 100_000), (1..=CARD_OVER_MOST).collect::<Vec<_>>());
        // Refusals raise past it; the card past its target alone then
        // lowers back to its most, not below.
        let hot = Sample { refused: 5, pool_milli: 1000, ..OVER_TARGET };
        assert_eq!(run(&mut p, hot, RAISE_FRAMES * 2), [3, 4]);
        let levels = run(&mut p, OVER_TARGET, 1_000_000);
        assert_eq!(levels.last(), Some(&CARD_OVER_MOST));
        assert!(levels.iter().all(|&l| l >= CARD_OVER_MOST));
    }

    #[test]
    fn only_usage_past_a_valid_budget_can_thin_near_bands_without_refusals() {
        for budget in [EIGHT_GB_BUDGET, 16 * GIB] {
            let f = Figures { budget, system: budget, used: 0 };
            // Past the hard budget: capped at the nearest-whole level on a
            // tight-budget card, the most on a large one (#2807).
            let over = if budget < SHARE_UNDER { CARD_OVER_MOST } else { MOST_PRESSURE };
            for (used, floor) in [
                (0, 0),
                (f.target(), 0),
                (f.target() + 1, 2),
                (budget, 2),
                (budget + 1, over),
            ] {
                assert_eq!(Figures { used, ..f }.pressure_floor(), floor);
            }
        }
        assert_eq!(Figures { budget: 0, system: 0, used: GIB }.pressure_floor(), 0);
    }

    #[test]
    fn sustained_card_overruns_raise_to_four_then_recover_through_the_margin() {
        // #1905: both the moving DXGI budget and a lower launch cap. On
        // budgets with room the uncapped floor applies (#2807 caps a tight
        // card's card-only floor at CARD_OVER_MOST instead).
        for (budget, used) in [(16384_u64, 17000_u64), (12288, 13000)] {
            let f = Figures { budget: budget << 20, system: budget << 20, used: used << 20 };
            let over = Sample { card_floor: f.pressure_floor(), ..CALM };
            let mut p = Pressure::default();
            for level in 1..=4 {
                assert!(run(&mut p, over, RAISE_FRAMES - 1).is_empty());
                assert_eq!(p.step(over), Some(level));
            }
            assert!(run(&mut p, over, 10_000).is_empty());
            let margin = Sample { card_floor: Figures { used: f.budget, ..f }.pressure_floor(), ..CALM };
            assert_eq!(run(&mut p, margin, LOWER_FRAMES * 3), [3, 2]);
            assert_eq!(run(&mut p, CALM, LOWER_FRAMES * 2), [1, 0]);
        }
    }

    /// #2766: capped, a card past its budget alone stops at level 2 (the
    /// nearest band whole) and goes back down once under the target;
    /// refusals still reach level 4. Uncapped (a large card, or
    /// LARP_NEAR_THIN_OVER_BUDGET=1) it raises to the most as before.
    #[test]
    fn capped_card_overrun_holds_the_nearest_band() {
        assert_eq!(over_budget_floor_for(None, false), MOST_PRESSURE);
        assert_eq!(over_budget_floor_for(None, true), CARD_OVER_MOST);
        assert_eq!(over_budget_floor_for(Some("1"), true), MOST_PRESSURE);
        assert_eq!(over_budget_floor_for(Some("ON"), true), MOST_PRESSURE);
        for off in ["0", " 0 ", "off", "OFF", "false", "no"] {
            assert_eq!(over_budget_floor_for(Some(off), false), CARD_OVER_MOST, "{off:?}");
        }
        let f = Figures { budget: 6629 << 20, system: 6629 << 20, used: 6813 << 20 };
        assert!(f.over_budget());
        assert_eq!(f.pressure_floor_capped(MOST_PRESSURE), MOST_PRESSURE);
        assert_eq!(f.pressure_floor(), CARD_OVER_MOST);
        let over = Sample { card_floor: CARD_OVER_MOST, ..CALM };
        let mut p = Pressure::default();
        assert_eq!(run(&mut p, over, 100_000), [1, 2]);
        // Refusals are not capped.
        assert_eq!(run(&mut p, Sample { refused: 1, ..over }, RAISE_FRAMES * 2), [3, 4]);
        assert_eq!(run(&mut p, over, LOWER_FRAMES * 4), [3, 2]);
        // Under the target again: back to the title's own choice.
        assert_eq!(run(&mut p, CALM, LOWER_FRAMES * 8), [1, 0]);
    }

    #[test]
    fn tight_card_severe_overflow_graduates_pressure_and_honors_explicit_overrides() {
        const MIB: u64 = 1 << 20;
        let budget = 5226 * MIB;
        let fig = |used: u64| Figures { budget, system: budget, used };

        // Tight card with no env override uses Graduated policy.
        assert_eq!(over_budget_policy_for(None, true), OverBudgetPolicy::Graduated);
        assert_eq!(over_budget_policy_for(None, false), OverBudgetPolicy::Uncapped);
        assert_eq!(over_budget_policy_for(Some("0"), true), OverBudgetPolicy::Capped);
        assert_eq!(over_budget_policy_for(Some("1"), true), OverBudgetPolicy::Uncapped);

        // 6 GB class (< 6.5 GiB): mild overrun (<= +384 MiB) keeps level 2 (#2766 crisp near band).
        assert_eq!(fig(budget + 1).pressure_floor_with(OverBudgetPolicy::Graduated), CARD_OVER_MOST);
        assert_eq!(fig(budget + SEVERE_OVER_L3_SMALL).pressure_floor_with(OverBudgetPolicy::Graduated), CARD_OVER_MOST);
        // Moderate overrun (> +384 MiB, <= +640 MiB) steps to level 3 before 6 GB physical VRAM saturates.
        assert_eq!(fig(budget + SEVERE_OVER_L3_SMALL + 1).pressure_floor_with(OverBudgetPolicy::Graduated), 3);
        assert_eq!(fig(budget + SEVERE_OVER_L4_SMALL).pressure_floor_with(OverBudgetPolicy::Graduated), 3);
        // Severe physical-VRAM overrun (> +640 MiB, ~5866 MiB on 6 GB card) unlocks level 4.
        assert_eq!(fig(budget + SEVERE_OVER_L4_SMALL + 1).pressure_floor_with(OverBudgetPolicy::Graduated), MOST_PRESSURE);
        assert_eq!(fig(6744 * MIB).pressure_floor_with(OverBudgetPolicy::Graduated), MOST_PRESSURE);

        // 8 GB tight cards (6.5..10 GiB) retain the wider +512 / +1024 MiB thresholds.
        let eight_gb = 7064 * MIB;
        let fig8 = |used: u64| Figures { budget: eight_gb, system: eight_gb, used };
        assert_eq!(fig8(eight_gb + SEVERE_OVER_L3).pressure_floor_with(OverBudgetPolicy::Graduated), CARD_OVER_MOST);
        assert_eq!(fig8(eight_gb + SEVERE_OVER_L3 + 1).pressure_floor_with(OverBudgetPolicy::Graduated), 3);
        assert_eq!(fig8(eight_gb + SEVERE_OVER_L4).pressure_floor_with(OverBudgetPolicy::Graduated), 3);
        assert_eq!(fig8(eight_gb + SEVERE_OVER_L4 + 1).pressure_floor_with(OverBudgetPolicy::Graduated), MOST_PRESSURE);

        // Explicit `=0` strictly caps at level 2 even on severe overflow; `=1` jumps to 4 immediately.
        assert_eq!(fig(budget + 2048 * MIB).pressure_floor_with(OverBudgetPolicy::Capped), CARD_OVER_MOST);
        assert_eq!(fig(budget + 1).pressure_floor_with(OverBudgetPolicy::Uncapped), MOST_PRESSURE);

        // Emergency level 4 unwinds back to level 2 even with a full pool once overflow recedes.
        let mut p = Pressure::default();
        let severe = Sample { card_floor: fig(6744 * MIB).pressure_floor_with(OverBudgetPolicy::Graduated), ..CALM };
        assert_eq!(run(&mut p, severe, RAISE_FRAMES * MOST_PRESSURE), [1, 2, 3, 4]);
        let mild_full = Sample {
            pool_milli: 990,
            card_floor: fig(budget + 128 * MIB).pressure_floor_with(OverBudgetPolicy::Graduated),
            ..CALM
        };
        assert_eq!(run(&mut p, mild_full, LOWER_FRAMES * 8), [3, 2]);
        assert_eq!(p.level, CARD_OVER_MOST);
    }

    #[test]
    fn card_only_near_band_thinning_unwinds_with_a_full_pool() {
        // #2503: a scope zoom pushes the card past its budget; afterwards the
        // title's pool stays full but takes what it asks for.
        let mut p = Pressure::default();
        let over = Sample { card_floor: MOST_PRESSURE, ..CALM };
        assert_eq!(run(&mut p, over, RAISE_FRAMES * MOST_PRESSURE), [1, 2, 3, 4]);
        let full_margin = Sample { pool_milli: 990, card_floor: CARD_OVER_MOST, ..CALM };
        assert_eq!(run(&mut p, full_margin, LOWER_FRAMES * 8), [3, 2]);
        assert!(run(&mut p, Sample { pool_milli: 990, ..CALM }, 10_000).is_empty());
        assert_eq!(p.level, CARD_OVER_MOST);
    }

    #[test]
    fn brief_budget_crossings_reset_the_raise_and_recovery_timers() {
        let mut p = Pressure::default();
        assert_eq!(run(&mut p, OVER_TARGET, RAISE_FRAMES * 2), [1, 2]);
        let over = Sample { card_floor: MOST_PRESSURE, ..CALM };
        for _ in 0..10 {
            assert!(run(&mut p, over, RAISE_FRAMES - 1).is_empty());
            assert_eq!(p.step(OVER_TARGET), None);
        }
        assert_eq!(run(&mut p, over, RAISE_FRAMES * 2), [3, 4]);
        assert!(run(&mut p, OVER_TARGET, LOWER_FRAMES - 1).is_empty());
        assert_eq!(p.step(over), None);
        assert!(run(&mut p, OVER_TARGET, LOWER_FRAMES - 1).is_empty());
        assert_eq!(p.step(OVER_TARGET), Some(3));
        assert_eq!(run(&mut p, over, RAISE_FRAMES), [4]);
        assert!(run(&mut p, OVER_TARGET, LOWER_FRAMES * 2 - 1).is_empty());
        assert_eq!(p.step(OVER_TARGET), Some(3));
    }

    #[test]
    fn a_lowering_undone_soon_after_asks_for_a_longer_calm() {
        let mut p = Pressure::default();
        run(&mut p, PRESSED, RAISE_FRAMES * 2);
        assert_eq!(p.level, 2);
        assert_eq!(run(&mut p, CALM, LOWER_FRAMES), [1]);
        // Pressed again at once: a bounce.
        assert_eq!(run(&mut p, PRESSED, RAISE_FRAMES), [2]);
        assert_eq!(p.bounces, 1);
        assert!(run(&mut p, CALM, LOWER_FRAMES * 2 - 1).is_empty());
        assert_eq!(run(&mut p, CALM, 1), [1]);
        // Bounces are bounded.
        for _ in 0..10 {
            run(&mut p, PRESSED, RAISE_FRAMES);
            run(&mut p, CALM, LOWER_FRAMES << MOST_BOUNCES);
        }
        assert!(p.bounces <= MOST_BOUNCES);
    }

    #[test]
    fn card_slab_reservations_bound_intra_frame_growth_and_survive_refresh() {
        const SLAB: u64 = 16 << 20;
        let budget = 5226 << 20;
        let target = Figures { budget, system: budget, used: 0 }.target();
        let initial = Figures { budget, system: budget, used: target - (20 << 20) };
        let mut l = Look {
            frame: 1,
            at: None,
            figures: Some(initial),
            heaps: 100 << 20,
            slabs: 0,
            placed: 0,
            slabs_pending: 0,
            slabs_committed: 0,
            over_since: None,
        };
        // 1. First 16 MiB slab fits in 20 MiB headroom; second is refused.
        let b1 = reserve_slab_in(&mut l, 100 << 20, 0, SLAB).expect("first slab fits");
        assert_eq!((b1, l.slabs_pending, l.slabs_committed), (SLAB, SLAB, 0));
        assert!(reserve_slab_in(&mut l, 100 << 20, 0, SLAB).is_none());

        // 2. A concurrent sample refresh BEFORE CreateCommittedResource finishes must NOT
        //    drop the in-flight pending reservation.
        l.reset_sample(Some(initial), 100 << 20);
        assert_eq!((l.slabs_pending, l.slabs_committed), (SLAB, 0));
        assert!(reserve_slab_in(&mut l, 100 << 20, 0, SLAB).is_none());

        // 3. Committing moves the 16 MiB into slabs_committed, keeping it counted
        //    for the remainder of the current sample.
        commit_slab_in(&mut l, b1);
        assert_eq!((l.slabs_pending, l.slabs_committed), (0, SLAB));
        assert!(reserve_slab_in(&mut l, 100 << 20, 0, SLAB).is_none());

        // 4. The NEXT sample refresh (now reflecting the created buffer in DXGI)
        //    clears slabs_committed cleanly.
        l.reset_sample(Some(Figures { used: initial.used + SLAB, ..initial }), 100 << 20);
        assert_eq!((l.slabs_pending, l.slabs_committed), (0, 0));

        // 5. Rolling back a failed allocation restores headroom even after a
        //    concurrent sample refresh happened while creation was in flight.
        l.reset_sample(Some(initial), 100 << 20);
        let b2 = reserve_slab_in(&mut l, 100 << 20, 0, SLAB).expect("fits again");
        l.reset_sample(Some(initial), 100 << 20);
        rollback_slab_in(&mut l, b2);
        assert_eq!((l.slabs_pending, l.slabs_committed), (0, 0));
        assert!(reserve_slab_in(&mut l, 100 << 20, 0, SLAB).is_some());

        // 6. Texheap and ownedslab growth since the sample both count against headroom.
        l.slabs_pending = 0;
        assert!(reserve_slab_in(&mut l, 108 << 20, 0, SLAB).is_none());
        assert!(reserve_slab_in(&mut l, 100 << 20, 8 << 20, SLAB).is_none());

        // 7. A reservation taken while DXGI figures are temporarily `None` still
        //    records `slabs_pending`, so if figures appear before creation finishes,
        //    the in-flight and committed bytes are accounted for.
        l.reset_sample(None, 0);
        let b3 = reserve_slab_in(&mut l, 0, 0, SLAB).expect("unbounded while figures are None");
        assert_eq!((b3, l.slabs_pending, l.slabs_committed), (SLAB, SLAB, 0));
        l.reset_sample(Some(initial), 100 << 20);
        assert_eq!((l.slabs_pending, l.slabs_committed), (SLAB, 0));
        assert!(reserve_slab_in(&mut l, 100 << 20, 0, SLAB).is_none());
        commit_slab_in(&mut l, b3);
        assert_eq!((l.slabs_pending, l.slabs_committed), (0, SLAB));
        assert!(reserve_slab_in(&mut l, 100 << 20, 0, SLAB).is_none());

        // 8. Unconditional accounting for emergency card fallbacks still tracks
        //    pending/committed VRAM across sample refreshes and rolls back on failure.
        l.reset_sample(Some(initial), 100 << 20);
        let b4 = account_slab_in(&mut l, 8 << 20);
        assert_eq!((b4, l.slabs_pending, l.slabs_committed), (8 << 20, 8 << 20, 0));
        // Only 12 MiB left under target now, so a 16 MiB budgeted reservation is refused.
        assert!(reserve_slab_in(&mut l, 100 << 20, 0, SLAB).is_none());
        l.reset_sample(Some(initial), 100 << 20);
        assert_eq!((l.slabs_pending, l.slabs_committed), (8 << 20, 0));
        commit_slab_in(&mut l, b4);
        assert_eq!((l.slabs_pending, l.slabs_committed), (0, 8 << 20));
        assert!(reserve_slab_in(&mut l, 100 << 20, 0, SLAB).is_none());
        // Rollback case for a failed emergency allocation.
        l.reset_sample(Some(initial), 100 << 20);
        let b5 = account_slab_in(&mut l, 8 << 20);
        rollback_slab_in(&mut l, b5);
        assert_eq!((l.slabs_pending, l.slabs_committed), (0, 0));
        assert!(reserve_slab_in(&mut l, 100 << 20, 0, SLAB).is_some());
    }

    #[test]
    fn small_budget_classification_and_read_only_placement_room_check() {
        const MIB: u64 = 1 << 20;
        assert!(!is_tight_budget(0));
        assert!(is_tight_budget(5226 * MIB));
        assert!(is_tight_budget(SHARE_UNDER - 1));
        assert!(!is_tight_budget(SHARE_UNDER));
        assert!(!is_tight_budget(16 * GIB));
        assert!(!is_small_budget(0));
        assert!(is_small_budget(5226 * MIB));
        assert!(is_small_budget(SMALL_BUDGET_UNDER - 1));
        assert!(!is_small_budget(SMALL_BUDGET_UNDER));
        assert!(!is_small_budget(7270 * MIB));

        // Transient None or zero-budget samples must NOT poison OnceLock for a large card,
        // and once latched the sampler closure must never be called again on the hot path.
        let tight_cell = std::sync::OnceLock::new();
        let zero = Figures { budget: 0, system: 0, used: 0 };
        let large = Figures { budget: 16 * GIB, system: 16 * GIB, used: 4 * GIB };
        assert!(!latch_budget_class(&tight_cell, || None, is_tight_budget));
        assert!(!latch_budget_class(&tight_cell, || Some(zero), is_tight_budget));
        assert!(tight_cell.get().is_none());
        assert!(!latch_budget_class(&tight_cell, || Some(large), is_tight_budget));
        assert_eq!(tight_cell.get(), Some(&false));
        assert!(!latch_budget_class(&tight_cell, || panic!("must not query once latched"), is_tight_budget));

        let small_cell = std::sync::OnceLock::new();
        let six_gb = Figures { budget: 5226 * MIB, system: 5226 * MIB, used: 2 * GIB };
        assert!(!latch_budget_class(&small_cell, || Some(zero), is_small_budget));
        assert!(small_cell.get().is_none());
        assert!(latch_budget_class(&small_cell, || Some(six_gb), is_small_budget));
        assert_eq!(small_cell.get(), Some(&true));
        assert!(latch_budget_class(&small_cell, || panic!("must not query once latched"), is_small_budget));

        let budget = 5226 * MIB;
        let cap = copy_placement_cap(budget, false, None);
        let f = Figures { budget, system: budget, used: cap - 16 * MIB };
        assert!(has_placement_room_in(f, 0, 0, 16 * MIB, false, None));
        assert!(!has_placement_room_in(f, 0, 0, 16 * MIB + 1, false, None));
        // Texheap growth and in-flight/committed slabs count against placement room.
        assert!(!has_placement_room_in(f, 8 * MIB, 8 * MIB, 1, false, None));
        assert!(has_placement_room_in(f, 8 * MIB, 0, 8 * MIB, false, None));
        // Active upscaler / FG lowers copy_placement_cap further.
        assert!(!has_placement_room_in(f, 0, 0, 1, true, None));
        // Zero DXGI budget never falsely denies placement room.
        assert!(has_placement_room_in(Figures { budget: 0, system: 0, used: 100 * MIB }, 0, 0, 16 * MIB, true, None));
    }
}
