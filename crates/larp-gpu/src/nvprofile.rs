//! The NVIDIA driver's shader heap setting for this program, written by
//! the program itself.
//!
//! NVIDIA's Windows driver keeps settings per application in profiles (its
//! driver settings database, by the program's file name) and applies a
//! process's profile to it. Setting [`SETTING`] is not in NVAPI's header;
//! with bit [`BIT`] the driver's heap for shaders is larger, and without it
//! the title under the layer is reported to crash on that driver. Until now
//! each user set it by hand with NVIDIA Profile Inspector (a profile, the
//! setting, the program added to it). Those steps are made here through
//! NVAPI's driver settings calls, before the host device is made:
//!
//! - The profile is the one the driver has for this program's path
//!   (`NvAPI_DRS_FindApplicationByName`): one a user made by hand is kept
//!   and used. With none, the program's file name is put into a profile of
//!   our own ([`PROFILE`]), made if it is not there, so a renamed program
//!   gets its own entry in the same profile.
//! - The bit is added to the value the profile has, and the database is
//!   saved only when the profile or the value changed: every start after
//!   the first reads and writes nothing more.
//! - The change is the user's driver configuration: it stays when the
//!   program is gone, and is undone by deleting the profile (Profile
//!   Inspector, or the driver's own settings program).
//!
//! - Writing the database needs administrator rights: NVAPI refuses
//!   `NvAPI_DRS_SetSetting` to a user without them with
//!   `NVAPI_INVALID_USER_PRIVILEGE` (-137, `nvapi_lite_common.h`), and the
//!   game is not started as administrator. So the steps are also the
//!   command `larp nvprofile` ([`command`]), whose exit code says whether
//!   it needs those rights; the Windows package's `configure.cmd` runs it
//!   as the user and, where it says so, again as administrator (one prompt
//!   of Windows'), before the game is ever started. At each start the game
//!   takes the same steps ([`apply`]): with the setting there they read and
//!   write nothing.
//!
//! Not known: whether a write takes effect in the process that made it
//! (the driver may have read the profile already), so the line of a write
//! says that the next start has it for certain. Nothing is done under Wine,
//! whose driver has no such database, nor where the driver is not NVIDIA's.

use std::ffi::c_void;

/// NVAPI's driver settings functions, by their numbers for
/// `nvapi_QueryInterface` (`nvapi_interface.h`).
const CREATE_SESSION: u32 = 0x0694_D52E;
const DESTROY_SESSION: u32 = 0xDAD9_CFF8;
const LOAD_SETTINGS: u32 = 0x375D_BD6B;
const SAVE_SETTINGS: u32 = 0xFCBC_7E14;
const CREATE_PROFILE: u32 = 0xCC17_6068;
const FIND_PROFILE_BY_NAME: u32 = 0x7E4A_9A0B;
const CREATE_APPLICATION: u32 = 0x4347_A9DE;
const FIND_APPLICATION_BY_NAME: u32 = 0xEEE5_66B2;
const SET_SETTING: u32 = 0x577D_D202;
const GET_SETTING: u32 = 0x73BF_8338;

/// The shader heap setting and the bit of its value that is set.
const SETTING: u32 = 0x001A_BC0F;
const BIT: u32 = 0x4000_0000;

/// NVIDIA 621.xx D3D12 `nvwgf2umx.dll+0xb16efc` crash workaround:
///
/// On 621.35/621.40, `Present()` calls into `ThreadEngine` (the driver's
/// `PS_ASYNC_SHADER_SCHEDULER`) and prunes pixel-shader specialization nodes
/// older than 16 frames (`[rsi+0x3A0]`), dereferencing a dangling owner pointer
/// (`[rcx+0x60] -> [rax]`, faulting at `[owner+0x1a8]`).
///
/// - `PS_SCHEDULER_FLAGS` (`0x00313536`):
///   - bit 16 (`0x00010000`) gives `ThreadEngine` private `ThreadPool` objects
///     instead of sharing `device+0xC970+0x3200`, so capping its workers to 0
///     cannot be bypassed by another subsystem and does not starve other pools;
///   - bit 3 (`0x00000008`) bypasses both `Present()`-time stale-entry pruning
///     loops as belt-and-suspenders.
/// - `PS_SCHEDULER_MAX_THREADS` (`0x00313537`, default `0xFFFF_FFFF` when
///   absent, read only in `ThreadEngine::Init`): setting `0` initializes the
///   Stage 1 specialization pool with 0 workers, causing both enqueue and
///   draw-time checks to cleanly skip dynamic pixel-shader re-specialization
///   so `[rsi+0x3A0]` remains empty from startup to shutdown.
///
/// Controlled by `LARP_NV_DISABLE_PS_SPEC` (default on; `=0`/`off` skips
/// writing these two DRS entries, leaving existing profile entries untouched).
const PS_SCHEDULER_FLAGS: u32 = 0x0031_3536;
const PS_SCHEDULER_BITS: u32 = 0x0001_0008;
const PS_SCHEDULER_MAX_THREADS: u32 = 0x0031_3537;
const PS_SCHEDULER_ZERO_THREADS: u32 = 0;

fn disable_ps_spec() -> bool {
    crate::enabled_by_default("LARP_NV_DISABLE_PS_SPEC")
}

/// Desired DWORD update for one NVIDIA DRS setting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Desired {
    /// Ensure all `bits` are set while preserving other bits.
    OrBits(u32),
    /// Ensure the setting exists and equals `value` exactly.
    Exact(u32),
}

/// Computes the value to write for `desired`, or `None` when the profile
/// already satisfies it.
fn next_dword(current: Option<u32>, desired: Desired) -> Option<u32> {
    match desired {
        Desired::OrBits(bits) => {
            let before = current.unwrap_or(0);
            let now = before | bits;
            (current.is_none() || now != before).then_some(now)
        }
        Desired::Exact(value) => (current != Some(value)).then_some(value),
    }
}

/// Result of checking or updating one DRS DWORD setting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SettingUpdate {
    pub id: u32,
    pub before: Option<u32>,
    pub now: u32,
    pub changed: bool,
}

/// The profile a program with none is put into.
const PROFILE: &str = "larp";

/// `NvAPI_Status` values with a meaning here.
const SETTING_NOT_FOUND: i32 = -160;
const PROFILE_NOT_FOUND: i32 = -163;
const EXECUTABLE_NOT_FOUND: i32 = -166;
const INVALID_USER_PRIVILEGE: i32 = -137;

/// `NvAPI_UnicodeString`.
type Text = [u16; 2048];

/// `NVDRS_PROFILE_V1`.
#[repr(C)]
struct Profile {
    version: u32,
    name: Text,
    gpu_support: u32,
    is_predefined: u32,
    applications: u32,
    settings: u32,
}

/// `NVDRS_APPLICATION_V1`.
#[repr(C)]
struct Application {
    version: u32,
    is_predefined: u32,
    name: Text,
    friendly_name: Text,
    launcher: Text,
}

/// A value of `NVDRS_SETTING_V1`: a union whose largest member is the
/// binary one (a length and 4096 bytes), packed to 4; a DWORD is its first
/// four bytes.
#[repr(C)]
struct Value {
    dword: u32,
    rest: [u8; 4096],
}

/// `NVDRS_SETTING_V1` (packed to 4, which these fields are without it).
#[repr(C)]
struct Setting {
    version: u32,
    name: Text,
    id: u32,
    /// `NVDRS_SETTING_TYPE`: 0 is a DWORD.
    kind: u32,
    location: u32,
    is_current_predefined: u32,
    is_predefined_valid: u32,
    predefined: Value,
    current: Value,
}

const _: () = assert!(
    size_of::<Profile>() == 4116 && size_of::<Application>() == 12296 && size_of::<Setting>() == 12320
);

type Handle = *mut c_void;

/// The functions, each with its signature from NVAPI's header.
struct Api {
    create_session: unsafe extern "C" fn(*mut Handle) -> i32,
    destroy_session: unsafe extern "C" fn(Handle) -> i32,
    load_settings: unsafe extern "C" fn(Handle) -> i32,
    save_settings: unsafe extern "C" fn(Handle) -> i32,
    create_profile: unsafe extern "C" fn(Handle, *mut Profile, *mut Handle) -> i32,
    find_profile_by_name: unsafe extern "C" fn(Handle, *mut u16, *mut Handle) -> i32,
    create_application: unsafe extern "C" fn(Handle, Handle, *mut Application) -> i32,
    find_application_by_name: unsafe extern "C" fn(Handle, *mut u16, *mut Handle, *mut Application) -> i32,
    set_setting: unsafe extern "C" fn(Handle, Handle, *mut Setting) -> i32,
    get_setting: unsafe extern "C" fn(Handle, Handle, u32, *mut Setting) -> i32,
}

/// A session of the settings database, ended when dropped.
struct Session<'a> {
    api: &'a Api,
    handle: Handle,
}

impl Drop for Session<'_> {
    fn drop(&mut self) {
        // SAFETY: the session this made.
        unsafe { (self.api.destroy_session)(self.handle) };
    }
}

/// What [`write`] found or did.
pub struct Done {
    /// The program was in no profile and was put into [`PROFILE`].
    pub added: bool,
    /// The shader heap setting's value in the profile before, and now.
    pub before: u32,
    pub now: u32,
    /// Additional DRS workarounds checked or written in the same profile.
    pub extras: Vec<SettingUpdate>,
}

impl Done {
    fn any_written(&self) -> bool {
        self.added || self.before != self.now || self.extras.iter().any(|u| u.changed)
    }
}

/// Why [`write`] did not finish: the step, and NVAPI's status where a call
/// refused (0 otherwise).
#[derive(Debug)]
struct Refused {
    why: String,
    status: i32,
}

impl From<String> for Refused {
    fn from(why: String) -> Self {
        Self { why, status: 0 }
    }
}

impl From<&str> for Refused {
    fn from(why: &str) -> Self {
        why.to_owned().into()
    }
}

/// `text` as NVAPI takes a string; `None` if it does not fit.
fn text(text: &str) -> Option<Box<Text>> {
    let units: Vec<u16> = text.encode_utf16().collect();
    let mut out: Box<Text> = Box::new([0; 2048]);
    // One unit at least stays the terminator.
    out.get_mut(..units.len()).filter(|_| units.len() < 2048)?.copy_from_slice(&units);
    Some(out)
}

/// A structure of NVAPI's, zeroed.
fn zeroed<T>() -> Box<T> {
    // SAFETY: called for the structures above, plain integers throughout.
    Box::new(unsafe { std::mem::zeroed() })
}

/// The functions; `Err` where NVAPI or its driver is not there.
fn load() -> Result<Api, String> {
    let query = crate::reflex::interface()?;
    let find = |id: u32, name: &str| {
        // SAFETY: NVAPI's one export, which takes a function's number and
        // returns the function or null.
        let f = unsafe { query(id) };
        if f.is_null() { Err(format!("NVAPI has no {name}")) } else { Ok(f) }
    };
    // SAFETY: each is NVAPI's function of that number, with its signature
    // from NVAPI's header.
    let api = unsafe {
        Api {
            create_session: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut Handle) -> i32>(find(
                CREATE_SESSION,
                "NvAPI_DRS_CreateSession",
            )?),
            destroy_session: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Handle) -> i32>(find(
                DESTROY_SESSION,
                "NvAPI_DRS_DestroySession",
            )?),
            load_settings: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Handle) -> i32>(find(
                LOAD_SETTINGS,
                "NvAPI_DRS_LoadSettings",
            )?),
            save_settings: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Handle) -> i32>(find(
                SAVE_SETTINGS,
                "NvAPI_DRS_SaveSettings",
            )?),
            create_profile: std::mem::transmute::<
                *mut c_void,
                unsafe extern "C" fn(Handle, *mut Profile, *mut Handle) -> i32,
            >(find(CREATE_PROFILE, "NvAPI_DRS_CreateProfile")?),
            find_profile_by_name: std::mem::transmute::<
                *mut c_void,
                unsafe extern "C" fn(Handle, *mut u16, *mut Handle) -> i32,
            >(find(FIND_PROFILE_BY_NAME, "NvAPI_DRS_FindProfileByName")?),
            create_application: std::mem::transmute::<
                *mut c_void,
                unsafe extern "C" fn(Handle, Handle, *mut Application) -> i32,
            >(find(CREATE_APPLICATION, "NvAPI_DRS_CreateApplication")?),
            find_application_by_name: std::mem::transmute::<
                *mut c_void,
                unsafe extern "C" fn(Handle, *mut u16, *mut Handle, *mut Application) -> i32,
            >(find(FIND_APPLICATION_BY_NAME, "NvAPI_DRS_FindApplicationByName")?),
            set_setting: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Handle, Handle, *mut Setting) -> i32>(
                find(SET_SETTING, "NvAPI_DRS_SetSetting")?,
            ),
            get_setting: std::mem::transmute::<
                *mut c_void,
                unsafe extern "C" fn(Handle, Handle, u32, *mut Setting) -> i32,
            >(find(GET_SETTING, "NvAPI_DRS_GetSetting")?),
        }
    };
    Ok(api)
}

/// `Ok` for status 0, else the call and its status.
fn ok(status: i32, call: &str) -> Result<(), Refused> {
    if status == 0 { Ok(()) } else { Err(Refused { why: format!("{call}: status {status}"), status }) }
}

fn read_dword(api: &Api, session: Handle, profile: Handle, id: u32) -> Result<Option<u32>, Refused> {
    let mut setting = zeroed::<Setting>();
    setting.version = crate::reflex::version::<Setting>();
    // SAFETY: the session, the profile and an out structure.
    let status = unsafe { (api.get_setting)(session, profile, id, &mut *setting) };
    match status {
        0 if setting.kind == 0 => Ok(Some(setting.current.dword)),
        0 => Err(format!("setting {id:#010x} is of type {}, not a DWORD", setting.kind).into()),
        SETTING_NOT_FOUND => Ok(None),
        _ => Err(Refused { why: format!("NvAPI_DRS_GetSetting({id:#010x}): status {status}"), status }),
    }
}

fn ensure_dword(
    api: &Api,
    session: Handle,
    profile: Handle,
    id: u32,
    desired: Desired,
) -> Result<SettingUpdate, Refused> {
    let before = read_dword(api, session, profile, id)?;
    if let Some(now) = next_dword(before, desired) {
        let mut setting = zeroed::<Setting>();
        setting.version = crate::reflex::version::<Setting>();
        setting.id = id;
        setting.current.dword = now;
        // SAFETY: the session, the profile and the setting.
        ok(
            unsafe { (api.set_setting)(session, profile, &mut *setting) },
            &format!("NvAPI_DRS_SetSetting({id:#010x})"),
        )?;
        Ok(SettingUpdate { id, before, now, changed: true })
    } else {
        let now = before.expect("unchanged setting already present");
        Ok(SettingUpdate { id, before, now, changed: false })
    }
}

/// Applies the core shader-heap setting first and persists it independently so
/// any failure on the newer undocumented PS-scheduler workaround settings can
/// never roll back or block `0x001ABC0F`. The two scheduler settings are then
/// applied as a pair and persisted only when both succeed.
fn apply_settings(
    added: bool,
    disable_spec: bool,
    mut ensure_one: impl FnMut(u32, Desired) -> Result<SettingUpdate, Refused>,
    mut save: impl FnMut() -> Result<(), Refused>,
) -> Result<Done, Refused> {
    let heap = ensure_one(SETTING, Desired::OrBits(BIT))?;
    let heap_written = added || heap.changed;
    if heap_written {
        save()?;
    }
    let mut extras = Vec::new();
    if disable_spec {
        let pair = (|| -> Result<[SettingUpdate; 2], Refused> {
            let flags = ensure_one(PS_SCHEDULER_FLAGS, Desired::OrBits(PS_SCHEDULER_BITS))?;
            let threads = ensure_one(PS_SCHEDULER_MAX_THREADS, Desired::Exact(PS_SCHEDULER_ZERO_THREADS))?;
            if flags.changed || threads.changed {
                save()?;
            }
            Ok([flags, threads])
        })();
        match pair {
            Ok(updates) => extras.extend(updates),
            Err(mut err) => {
                let heap_note = if heap_written {
                    format!(" (shader heap {SETTING:#010x} was saved)")
                } else {
                    format!(" (shader heap {SETTING:#010x} already set)")
                };
                err.why.push_str(&heap_note);
                return Err(err);
            }
        }
    }
    Ok(Done { added, before: heap.before.unwrap_or(0), now: heap.now, extras })
}

/// Has the required bits/values in this program's profile (the module's
/// comment), through `api`.
fn write(api: &Api) -> Result<Done, Refused> {
    let path = std::env::current_exe().map_err(|e| format!("the program's path: {e}"))?;
    let file = path.file_name().and_then(|n| n.to_str()).ok_or("the program's file name is not text")?;
    let mut full = path.to_str().and_then(text).ok_or("the program's path does not fit an NVAPI string")?;
    let name = text(file).ok_or("the program's file name does not fit an NVAPI string")?;

    let mut handle: Handle = std::ptr::null_mut();
    // SAFETY: an out pointer for the session's handle.
    ok(unsafe { (api.create_session)(&mut handle) }, "NvAPI_DRS_CreateSession")?;
    let session = Session { api, handle };
    // SAFETY: the session.
    ok(unsafe { (api.load_settings)(session.handle) }, "NvAPI_DRS_LoadSettings")?;

    // The profile the driver has for this program, else ours with the
    // program put into it.
    let mut profile: Handle = std::ptr::null_mut();
    let mut application = zeroed::<Application>();
    application.version = crate::reflex::version::<Application>();
    // SAFETY: the session, a terminated string of NVAPI's length, and out
    // pointers for the profile and the application's record.
    let found =
        unsafe { (api.find_application_by_name)(session.handle, full.as_mut_ptr(), &mut profile, &mut *application) };
    let added = found == EXECUTABLE_NOT_FOUND;
    if added {
        let mut ours = text(PROFILE).expect("a short name");
        // SAFETY: the session, a terminated string and an out pointer.
        let status = unsafe { (api.find_profile_by_name)(session.handle, ours.as_mut_ptr(), &mut profile) };
        if status == PROFILE_NOT_FOUND {
            let mut made = zeroed::<Profile>();
            made.version = crate::reflex::version::<Profile>();
            made.name = *ours;
            // SAFETY: the session, the profile's description and an out pointer.
            ok(unsafe { (api.create_profile)(session.handle, &mut *made, &mut profile) }, "NvAPI_DRS_CreateProfile")?;
        } else {
            ok(status, "NvAPI_DRS_FindProfileByName")?;
        }
        let mut application = zeroed::<Application>();
        application.version = crate::reflex::version::<Application>();
        application.name = *name;
        // SAFETY: the session, the profile and the application's record.
        ok(
            unsafe { (api.create_application)(session.handle, profile, &mut *application) },
            "NvAPI_DRS_CreateApplication",
        )?;
    } else {
        ok(found, "NvAPI_DRS_FindApplicationByName")?;
    }

    apply_settings(
        added,
        disable_ps_spec(),
        |id, desired| ensure_dword(api, session.handle, profile, id, desired),
        || {
            // SAFETY: the session.
            ok(unsafe { (api.save_settings)(session.handle) }, "NvAPI_DRS_SaveSettings")
        },
    )
}

/// What [`ensure`] found or did.
pub enum Outcome {
    /// No NVAPI driver settings here (Wine, another card's driver): why.
    NotHere(String),
    /// The settings were in the profile already.
    Set { value: u32, extras: Vec<SettingUpdate> },
    /// One or more settings were written.
    Written(Done),
    /// A step failed: why, and whether it was refused for want of
    /// administrator rights.
    Refused { why: String, needs_administrator: bool },
}

/// Has the bit in this program's profile (the module's comment), saying
/// what was found or done.
pub fn ensure() -> Outcome {
    // GPU unit tests can create a real host. Keep the test executable out
    // of the driver's settings database (hodenbaer #1496, 15fe5a33).
    if cfg!(test) {
        return Outcome::NotHere("driver profile changes disabled in GPU tests".to_owned());
    }
    if crate::host::on_wine() {
        return Outcome::NotHere("under Wine, whose driver has no settings database".to_owned());
    }
    let api = match load() {
        Ok(api) => api,
        Err(why) => return Outcome::NotHere(why),
    };
    match write(&api) {
        Ok(done) if !done.any_written() => Outcome::Set { value: done.now, extras: done.extras },
        Ok(done) => Outcome::Written(done),
        Err(Refused { why, status }) => Outcome::Refused { why, needs_administrator: status == INVALID_USER_PRIVILEGE },
    }
}

#[test]
fn gpu_tests_leave_the_driver_profile_alone() {
    assert!(matches!(ensure(), Outcome::NotHere(why) if why == "driver profile changes disabled in GPU tests"));
}

#[test]
fn desired_dword_updates_handle_absent_zero_and_bitmask_settings() {
    // Absent setting with Exact(0) MUST write 0 (driver defaults absent 0x00313537 to 0xFFFFFFFF).
    assert_eq!(next_dword(None, Desired::Exact(0)), Some(0));
    assert_eq!(next_dword(Some(0xFFFF_FFFF), Desired::Exact(0)), Some(0));
    assert_eq!(next_dword(Some(0), Desired::Exact(0)), None);

    // OrBits preserves existing bits and writes only when absent or missing bits.
    assert_eq!(next_dword(None, Desired::OrBits(PS_SCHEDULER_BITS)), Some(PS_SCHEDULER_BITS));
    assert_eq!(next_dword(Some(0x0000_1000), Desired::OrBits(PS_SCHEDULER_BITS)), Some(0x0001_1008));
    assert_eq!(next_dword(Some(0x0001_1008), Desired::OrBits(PS_SCHEDULER_BITS)), None);
    assert_eq!(next_dword(None, Desired::OrBits(BIT)), Some(BIT));
    assert_eq!(next_dword(Some(BIT), Desired::OrBits(BIT)), None);
}

#[test]
fn apply_settings_persists_shader_heap_independently_and_keeps_scheduler_pair_atomic() {
    // 1. If the second scheduler setting fails, shader heap was already saved
    //    and the half-written scheduler pair is NOT saved.
    let mut saves = 0u32;
    let err = match apply_settings(
        true,
        true,
        |id, desired| match id {
            SETTING => Ok(SettingUpdate { id, before: None, now: BIT, changed: true }),
            PS_SCHEDULER_FLAGS => {
                assert_eq!(desired, Desired::OrBits(PS_SCHEDULER_BITS));
                Ok(SettingUpdate { id, before: None, now: PS_SCHEDULER_BITS, changed: true })
            }
            PS_SCHEDULER_MAX_THREADS => {
                assert_eq!(desired, Desired::Exact(PS_SCHEDULER_ZERO_THREADS));
                Err(Refused { why: format!("NvAPI_DRS_SetSetting({id:#010x}): status -1"), status: -1 })
            }
            _ => unreachable!(),
        },
        || {
            saves += 1;
            Ok(())
        },
    ) {
        Ok(_) => panic!("expected scheduler failure"),
        Err(err) => err,
    };
    assert_eq!(saves, 1, "heap saved once; partial scheduler pair not saved");
    assert_eq!(err.status, -1);
    assert!(err.why.contains("0x00313537"), "{}", err.why);
    assert!(err.why.contains("was saved"), "{}", err.why);

    // 2. Existing heap set + non-admin refusal on scheduler preserves -137 and performs 0 saves.
    let mut saves = 0u32;
    let err = match apply_settings(
        false,
        true,
        |id, _| match id {
            SETTING => Ok(SettingUpdate { id, before: Some(BIT), now: BIT, changed: false }),
            PS_SCHEDULER_FLAGS => Err(Refused {
                why: format!("NvAPI_DRS_SetSetting({id:#010x}): status {INVALID_USER_PRIVILEGE}"),
                status: INVALID_USER_PRIVILEGE,
            }),
            _ => unreachable!(),
        },
        || {
            saves += 1;
            Ok(())
        },
    ) {
        Ok(_) => panic!("expected privilege refusal"),
        Err(err) => err,
    };
    assert_eq!(saves, 0);
    assert_eq!(err.status, INVALID_USER_PRIVILEGE);
    assert!(err.why.contains("0x00313536"), "{}", err.why);
    assert!(err.why.contains("already set"), "{}", err.why);

    // 3. All settings already satisfied performs zero saves.
    let mut saves = 0u32;
    let done = apply_settings(
        false,
        true,
        |id, _| match id {
            SETTING => Ok(SettingUpdate { id, before: Some(BIT), now: BIT, changed: false }),
            PS_SCHEDULER_FLAGS => {
                Ok(SettingUpdate { id, before: Some(PS_SCHEDULER_BITS), now: PS_SCHEDULER_BITS, changed: false })
            }
            PS_SCHEDULER_MAX_THREADS => Ok(SettingUpdate { id, before: Some(0), now: 0, changed: false }),
            _ => unreachable!(),
        },
        || {
            saves += 1;
            Ok(())
        },
    )
    .expect("already set");
    assert_eq!(saves, 0);
    assert!(!done.any_written());

    // 4. Opt-out skips both scheduler settings and only saves heap if needed.
    let mut saves = 0u32;
    let done = apply_settings(
        false,
        false,
        |id, _| {
            assert_eq!(id, SETTING);
            Ok(SettingUpdate { id, before: None, now: BIT, changed: true })
        },
        || {
            saves += 1;
            Ok(())
        },
    )
    .expect("opt-out succeeds");
    assert_eq!(saves, 1);
    assert!(done.extras.is_empty());
    assert!(done.any_written());
}

fn format_extras(extras: &[SettingUpdate]) -> String {
    extras
        .iter()
        .map(|u| {
            if u.changed {
                match u.before {
                    Some(b) => format!("{:#010x}: {b:#010x} -> {:#010x}", u.id, u.now),
                    None => format!("{:#010x}: <unset> -> {:#010x}", u.id, u.now),
                }
            } else {
                format!("{:#010x} = {:#010x}", u.id, u.now)
            }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// Before the host device is made: the settings are in this program's driver
/// profile from here on (the module's comment). What was found or done is
/// said in one line; a failure leaves the steps to the user.
pub(crate) fn apply() {
    let setting = format_args!("{SETTING:#010x}");
    match ensure() {
        Outcome::NotHere(why) => tracing::debug!(why, "NVIDIA driver profile: nothing set, no NVAPI driver settings here"),
        Outcome::Set { value, extras } => {
            let extra = format_extras(&extras);
            tracing::info!(
                %setting,
                value = format_args!("{value:#010x}"),
                extra = %extra,
                "NVIDIA driver profile: driver settings are set"
            );
        }
        Outcome::Written(Done { added, before, now, extras }) => {
            let extra = format_extras(&extras);
            tracing::info!(
                %setting,
                before = format_args!("{before:#010x}"),
                now = format_args!("{now:#010x}"),
                extra = %extra,
                program_added_to_profile = added.then_some(PROFILE),
                "NVIDIA driver profile: driver settings were written for this program; the driver may have read \
                 the profile before this, the next start has it for certain"
            );
        }
        Outcome::Refused { why, needs_administrator: true } => tracing::warn!(
            %setting,
            bit = format_args!("{BIT:#010x}"),
            ps_spec = disable_ps_spec(),
            ps_flags = format_args!("{PS_SCHEDULER_FLAGS:#010x}|{PS_SCHEDULER_BITS:#010x}"),
            ps_threads = format_args!("{PS_SCHEDULER_MAX_THREADS:#010x}=0"),
            why,
            "NVIDIA driver profile: one or more driver settings are not set, and writing them needs administrator rights: \
             run `vodka nvprofile` as administrator once (the package's configure.cmd does, with one prompt), or set \
             them by hand in this program's profile (NVIDIA Profile Inspector)"
        ),
        Outcome::Refused { why, needs_administrator: false } => tracing::warn!(
            %setting,
            bit = format_args!("{BIT:#010x}"),
            why,
            "NVIDIA driver profile: driver settings could not be written; set them by hand in this program's \
             profile (NVIDIA Profile Inspector)"
        ),
    }
}

/// `larp nvprofile`: [`ensure`], said in one line on standard output. The
/// exit code: 0 the settings are set (now or before), 1 a step failed, 2 the
/// write needs administrator rights, 3 nothing to do here (no NVIDIA
/// driver settings).
pub fn command() -> i32 {
    let path = std::env::current_exe().map_or_else(|_| "this program".to_owned(), |p| p.display().to_string());
    match ensure() {
        Outcome::NotHere(why) => {
            println!("NVIDIA driver profile: nothing to set here ({why})");
            3
        }
        Outcome::Set { value, extras } => {
            let extra = format_extras(&extras);
            if extra.is_empty() {
                println!("NVIDIA driver profile: driver settings are set for {path} ({SETTING:#010x} = {value:#010x})");
            } else {
                println!(
                    "NVIDIA driver profile: driver settings are set for {path} ({SETTING:#010x} = {value:#010x}, {extra})"
                );
            }
            0
        }
        Outcome::Written(Done { added, before, now, extras }) => {
            let profile = if added { format!(" in profile \"{PROFILE}\", the program added to it") } else { String::new() };
            let heap_str = if before == now {
                format!("{SETTING:#010x} = {now:#010x}")
            } else {
                format!("{SETTING:#010x}: {before:#010x} -> {now:#010x}")
            };
            let extra = format_extras(&extras);
            let extra_str = if extra.is_empty() { String::new() } else { format!(", {extra}") };
            println!("NVIDIA driver profile: driver settings written for {path}{profile} ({heap_str}{extra_str})");
            0
        }
        Outcome::Refused { why, needs_administrator } => {
            if needs_administrator {
                println!("NVIDIA driver profile: writing driver settings needs administrator rights ({why})");
                2
            } else {
                println!("NVIDIA driver profile: driver settings could not be written ({why})");
                1
            }
        }
    }
}
