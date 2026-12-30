//! dlopen for the runtimes that load at run time.

use std::ffi::{CStr, c_char, c_void};

#[cfg(unix)]
mod sys {
    use std::ffi::{CStr, CString, c_char, c_int, c_void};

    const RTLD_NOW: c_int = 2;
    // RTC paths preload builtins globally.
    #[cfg(target_os = "linux")]
    const RTLD_GLOBAL: c_int = 0x100;
    #[cfg(not(target_os = "linux"))]
    const RTLD_GLOBAL: c_int = 8;

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlerror() -> *mut c_char;
    }

    fn last_error() -> String {
        let p = unsafe { dlerror() };
        if p.is_null() {
            "unknown dlopen error".to_string()
        } else {
            unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
        }
    }

    /// `global` makes the library's soname resolve for later opens.
    pub fn open(path: &str, global: bool) -> Result<*mut c_void, String> {
        let c_path = CString::new(path).map_err(|e| format!("bad library path: {e}"))?;
        let flags = RTLD_NOW | if global { RTLD_GLOBAL } else { 0 };
        let lib = unsafe { dlopen(c_path.as_ptr(), flags) };
        if lib.is_null() {
            return Err(last_error());
        }
        Ok(lib)
    }

    pub fn symbol(lib: *mut c_void, name: &str) -> Result<*mut c_void, String> {
        let c_name = CString::new(name).map_err(|e| format!("bad symbol name: {e}"))?;
        Ok(unsafe { dlsym(lib, c_name.as_ptr()) })
    }
}

#[cfg(windows)]
mod sys {
    use std::ffi::{CString, c_char, c_void};
    use std::os::windows::ffi::OsStrExt;

    const LOAD_WITH_ALTERED_SEARCH_PATH: u32 = 0x8;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
        fn GetLastError() -> u32;
    }

    /// `global` lets a full path resolve its sibling DLLs.
    pub fn open(path: &str, global: bool) -> Result<*mut c_void, String> {
        if path.contains('\0') {
            return Err("bad library path: embedded NUL".to_string());
        }
        let wide: Vec<u16> = std::ffi::OsStr::new(path)
            .encode_wide()
            .chain(Some(0))
            .collect();
        let flags = if global {
            LOAD_WITH_ALTERED_SEARCH_PATH
        } else {
            0
        };
        let lib = unsafe { LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), flags) };
        if lib.is_null() {
            return Err(format!("LoadLibrary failed ({})", unsafe {
                GetLastError()
            }));
        }
        Ok(lib)
    }

    pub fn symbol(lib: *mut c_void, name: &str) -> Result<*mut c_void, String> {
        let c_name = CString::new(name).map_err(|e| format!("bad symbol name: {e}"))?;
        Ok(unsafe { GetProcAddress(lib, c_name.as_ptr()) })
    }
}

/// A shared library that stays open until the process exits.
pub struct Library(*mut c_void);

impl Library {
    /// Open the first name that loads, else the last error.
    pub fn open_first(names: &[String]) -> Result<Self, String> {
        let mut last = String::from("no library names to try");
        for name in names {
            match sys::open(name, false) {
                Ok(lib) => return Ok(Self(lib)),
                Err(e) => last = format!("{name}: {e}"),
            }
        }
        Err(last)
    }

    /// Open `path` so later opens of its soname reuse it.
    #[cfg(any(feature = "cuda", feature = "rocm", feature = "ax8860"))]
    pub fn open_global(path: &str) -> Result<Self, String> {
        sys::open(path, true)
            .map(Self)
            .map_err(|e| format!("{path}: {e}"))
    }

    /// # Safety
    /// `F` must be the symbol's true fn type.
    pub unsafe fn function<F: Copy>(&self, name: &str) -> Result<F, String> {
        assert_eq!(size_of::<F>(), size_of::<*mut c_void>());
        let raw = sys::symbol(self.0, name)?;
        if raw.is_null() {
            return Err(format!("missing symbol {name}"));
        }
        Ok(unsafe { std::mem::transmute_copy::<*mut c_void, F>(&raw) })
    }
}

/// # Safety
/// `p` is null or a C string.
pub unsafe fn message(p: *const c_char) -> String {
    if p.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

/// Entry points from the first library that loads.
#[macro_export]
macro_rules! library {
    (
        $(#[$meta:meta])*
        $vis:vis struct $name:ident as $what:literal in [$($file:expr),+ $(,)?] {
            $($fvis:vis $field:ident: $ty:ty = $sym:literal,)+
        }
    ) => {
        $(#[$meta])*
        $vis struct $name {
            $($fvis $field: $ty,)+
        }

        /// Symbol names, by field.
        struct Symbols {
            $($field: &'static str,)+
        }
        const SYMBOLS: Symbols = Symbols { $($field: $sym,)+ };

        impl $name {
            /// The listed names, then `more`.
            fn open(more: &[String]) -> Result<Self, String> {
                let mut names = vec![$($file.to_string()),+];
                names.extend_from_slice(more);
                let lib = $crate::Library::open_first(&names)?;
                Ok(Self {
                    $($field: {
                        let found: Result<$ty, String> = unsafe { lib.function(SYMBOLS.$field) };
                        found.map_err(|e| format!("{}: {e}", $what))?
                    },)+
                })
            }
        }
    };
}
