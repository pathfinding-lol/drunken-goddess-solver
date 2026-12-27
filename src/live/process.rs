//! Win32 process access: find the game, open it read-only, read memory, find the main module.
//!
//! Everything here is read-only: the process is opened with `PROCESS_VM_READ | PROCESS_QUERY_INFORMATION`
//! and nothing is ever written. On non-Windows targets the functions return "not available".

/// Executable name of the shipping game (Steam app 4150720, build 27430232).
pub const GAME_EXE: &str = "PUKEY_GODDESS_SHOT_TRICK-Win64-Shipping.exe";
/// Prefix used by fallback matching when the exe name has a suffix.
pub const GAME_EXE_PREFIX: &str = "PUKEY_GODDESS_SHOT_TRICK";

/// A read-only handle to the running game process plus its main module range.
pub struct Process {
    pid: u32,
    #[cfg(windows)]
    handle: windows_sys::Win32::Foundation::HANDLE,
    module_base: u64,
    module_size: u64,
}

impl std::fmt::Debug for Process {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Process")
            .field("pid", &self.pid)
            .field("module_base", &format_args!("0x{:X}", self.module_base))
            .field("module_size", &self.module_size)
            .finish()
    }
}

impl Process {
    /// Find the running game process id by executable name.
    pub fn find_game_pid() -> Option<u32> {
        #[cfg(windows)]
        {
            win::find_game_pid()
        }
        #[cfg(not(windows))]
        {
            None
        }
    }

    /// Open the process read-only and locate the main module base.
    pub fn attach(pid: u32) -> Result<Process, String> {
        #[cfg(windows)]
        {
            let handle = win::open_read_only(pid)?;
            let (module_base, module_size) = match win::module_for_pid(pid) {
                Some(v) => v,
                None => {
                    win::close(handle);
                    return Err(format!(
                        "could not find {GAME_EXE} inside process {pid} (wrong process or not started yet?)"
                    ));
                }
            };
            Ok(Process { pid, handle, module_base, module_size })
        }
        #[cfg(not(windows))]
        {
            let _ = pid;
            Err("live memory reading is only available on Windows".to_string())
        }
    }

    pub fn pid(&self) -> u32 {
        self.pid
    }

    pub fn module_base(&self) -> u64 {
        self.module_base
    }

    pub fn module_size(&self) -> u64 {
        self.module_size
    }

    /// True when the address is in the canonical user-mode pointer range we are willing to read.
    #[inline]
    pub fn sane_ptr(addr: u64) -> bool {
        (0x1_0000..=0x7FFF_FFFF_FFFF).contains(&addr)
    }

    /// Read `out.len()` bytes from the target process. Returns false on any failure or bad address.
    pub fn read_bytes(&self, addr: u64, out: &mut [u8]) -> bool {
        if out.is_empty() {
            return true;
        }
        if !Self::sane_ptr(addr) {
            return false;
        }
        let Some(end) = addr.checked_add(out.len() as u64) else {
            return false;
        };
        if end > 0x7FFF_FFFF_FFFF {
            return false;
        }
        #[cfg(windows)]
        {
            win::read_raw(self.handle, addr, out)
        }
        #[cfg(not(windows))]
        {
            let _ = (addr, out);
            false
        }
    }

    pub fn read_u8(&self, addr: u64) -> Option<u8> {
        let mut b = [0u8; 1];
        self.read_bytes(addr, &mut b).then_some(b[0])
    }

    pub fn read_u16(&self, addr: u64) -> Option<u16> {
        let mut b = [0u8; 2];
        self.read_bytes(addr, &mut b).then(|| u16::from_le_bytes(b))
    }

    pub fn read_u32(&self, addr: u64) -> Option<u32> {
        let mut b = [0u8; 4];
        self.read_bytes(addr, &mut b).then(|| u32::from_le_bytes(b))
    }

    pub fn read_i32(&self, addr: u64) -> Option<i32> {
        self.read_u32(addr).map(|v| v as i32)
    }

    pub fn read_u64(&self, addr: u64) -> Option<u64> {
        let mut b = [0u8; 8];
        self.read_bytes(addr, &mut b).then(|| u64::from_le_bytes(b))
    }

    pub fn read_f32(&self, addr: u64) -> Option<f32> {
        self.read_u32(addr).map(f32::from_bits)
    }
}

impl Drop for Process {
    fn drop(&mut self) {
        #[cfg(windows)]
        win::close(self.handle);
    }
}

#[cfg(windows)]
mod win {
    use super::{GAME_EXE, GAME_EXE_PREFIX};
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, Module32FirstW, Module32NextW, Process32FirstW, Process32NextW,
        MODULEENTRY32W, PROCESSENTRY32W, TH32CS_SNAPMODULE, TH32CS_SNAPMODULE32, TH32CS_SNAPPROCESS,
    };
    use windows_sys::Win32::System::Threading::{
        OpenProcess, PROCESS_QUERY_INFORMATION, PROCESS_VM_READ,
    };

    fn wide_to_string(buf: &[u16]) -> String {
        let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        String::from_utf16_lossy(&buf[..len])
    }

    fn matches_game_exe(name: &str) -> bool {
        let lower = name.to_ascii_lowercase();
        lower == GAME_EXE.to_ascii_lowercase()
            || (lower.starts_with(&GAME_EXE_PREFIX.to_ascii_lowercase()) && lower.ends_with(".exe"))
    }

    pub fn find_game_pid() -> Option<u32> {
        unsafe {
            let snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
            if snap == INVALID_HANDLE_VALUE || snap.is_null() {
                return None;
            }
            let mut pe: PROCESSENTRY32W = std::mem::zeroed();
            pe.dwSize = std::mem::size_of::<PROCESSENTRY32W>() as u32;
            let mut found = None;
            if Process32FirstW(snap, &mut pe) != 0 {
                loop {
                    let name = wide_to_string(&pe.szExeFile);
                    if matches_game_exe(&name) {
                        found = Some(pe.th32ProcessID);
                        break;
                    }
                    if Process32NextW(snap, &mut pe) == 0 {
                        break;
                    }
                }
            }
            CloseHandle(snap);
            found
        }
    }

    pub fn module_for_pid(pid: u32) -> Option<(u64, u64)> {
        unsafe {
            let snap = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE | TH32CS_SNAPMODULE32, pid);
            if snap == INVALID_HANDLE_VALUE || snap.is_null() {
                return None;
            }
            let mut me: MODULEENTRY32W = std::mem::zeroed();
            me.dwSize = std::mem::size_of::<MODULEENTRY32W>() as u32;
            let mut found = None;
            if Module32FirstW(snap, &mut me) != 0 {
                loop {
                    let name = wide_to_string(&me.szModule);
                    if matches_game_exe(&name) {
                        found = Some((me.modBaseAddr as u64, me.modBaseSize as u64));
                        break;
                    }
                    if Module32NextW(snap, &mut me) == 0 {
                        break;
                    }
                }
            }
            CloseHandle(snap);
            found
        }
    }

    pub fn open_read_only(pid: u32) -> Result<HANDLE, String> {
        unsafe {
            let h = OpenProcess(PROCESS_VM_READ | PROCESS_QUERY_INFORMATION, 0, pid);
            if h.is_null() {
                return Err(format!(
                    "OpenProcess(PROCESS_VM_READ) failed for pid {pid} (error {}). Run the solver at the same privilege level as Steam/the game.",
                    std::io::Error::last_os_error().raw_os_error().unwrap_or(0)
                ));
            }
            Ok(h)
        }
    }

    pub fn read_raw(handle: HANDLE, addr: u64, out: &mut [u8]) -> bool {
        unsafe {
            let mut n: usize = 0;
            let ok = windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory(
                handle,
                addr as *const core::ffi::c_void,
                out.as_mut_ptr() as *mut core::ffi::c_void,
                out.len(),
                &mut n,
            );
            ok != 0 && n == out.len()
        }
    }

    pub fn close(handle: HANDLE) {
        if !handle.is_null() {
            unsafe {
                CloseHandle(handle);
            }
        }
    }
}
