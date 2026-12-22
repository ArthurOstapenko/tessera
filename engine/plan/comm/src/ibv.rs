//! libibverbs, loaded at run time with dlopen.

use std::ffi::{c_char, c_int, c_void};
use std::io;
use std::sync::OnceLock;
use tessera_dl::message;
pub(crate) use tessera_kv::ibv::*;

/// The completion status when a peer never answers.
const RETRY_EXCEEDED: u32 = 12;

type GetDeviceList = unsafe extern "C" fn(*mut c_int) -> *mut *mut Device;
type FreeDeviceList = unsafe extern "C" fn(*mut *mut Device);
type GetDeviceName = unsafe extern "C" fn(*mut Device) -> *const c_char;
type OpenDevice = unsafe extern "C" fn(*mut Device) -> *mut Context;
type CloseDevice = unsafe extern "C" fn(*mut Context) -> c_int;
type AllocPd = unsafe extern "C" fn(*mut Context) -> *mut Pd;
type DeallocPd = unsafe extern "C" fn(*mut Pd) -> c_int;
type RegMr = unsafe extern "C" fn(*mut Pd, *mut c_void, usize, c_int) -> *mut Mr;
type DeregMr = unsafe extern "C" fn(*mut Mr) -> c_int;
type CreateCq =
    unsafe extern "C" fn(*mut Context, c_int, *mut c_void, *mut c_void, c_int) -> *mut Cq;
type DestroyCq = unsafe extern "C" fn(*mut Cq) -> c_int;
type CreateQp = unsafe extern "C" fn(*mut Pd, *mut QpInitAttr) -> *mut Qp;
type DestroyQp = unsafe extern "C" fn(*mut Qp) -> c_int;
type ModifyQp = unsafe extern "C" fn(*mut Qp, *mut QpAttr, c_int) -> c_int;
type QueryGid = unsafe extern "C" fn(*mut Context, u8, c_int, *mut Gid) -> c_int;
type QueryPort = unsafe extern "C" fn(*mut Context, u8, *mut PortAttr) -> c_int;
type WcStatusStr = unsafe extern "C" fn(c_int) -> *const c_char;
type PollCq = unsafe extern "C" fn(*mut Cq, c_int, *mut Wc) -> c_int;
type PostSend = unsafe extern "C" fn(*mut Qp, *mut SendWr, *mut *mut SendWr) -> c_int;

tessera_dl::library! {
    /// The entry points the transport calls.
    pub(crate) struct Lib as "libibverbs" in ["libibverbs.so.1"] {
        get_device_list: GetDeviceList = "ibv_get_device_list",
        free_device_list: FreeDeviceList = "ibv_free_device_list",
        get_device_name: GetDeviceName = "ibv_get_device_name",
        open_device: OpenDevice = "ibv_open_device",
        pub(crate) close_device: CloseDevice = "ibv_close_device",
        pub(crate) alloc_pd: AllocPd = "ibv_alloc_pd",
        pub(crate) dealloc_pd: DeallocPd = "ibv_dealloc_pd",
        pub(crate) reg_mr: RegMr = "ibv_reg_mr",
        pub(crate) dereg_mr: DeregMr = "ibv_dereg_mr",
        pub(crate) create_cq: CreateCq = "ibv_create_cq",
        pub(crate) destroy_cq: DestroyCq = "ibv_destroy_cq",
        pub(crate) create_qp: CreateQp = "ibv_create_qp",
        pub(crate) destroy_qp: DestroyQp = "ibv_destroy_qp",
        pub(crate) modify_qp: ModifyQp = "ibv_modify_qp",
        pub(crate) query_gid: QueryGid = "ibv_query_gid",
        pub(crate) query_port: QueryPort = "ibv_query_port",
        wc_status_str: WcStatusStr = "ibv_wc_status_str",
    }
}

static LIB: OnceLock<Result<Lib, String>> = OnceLock::new();

impl Lib {
    /// Loaded once per process.
    pub(crate) fn get() -> Result<&'static Lib, String> {
        LIB.get_or_init(|| Lib::open(&[]))
            .as_ref()
            .map_err(Clone::clone)
    }

    /// Opens the device called `name`.
    pub(crate) fn device(&self, name: &str) -> Result<*mut Context, String> {
        let mut n: c_int = 0;
        let list = unsafe { (self.get_device_list)(&mut n) };
        if list.is_null() {
            return Err(format!("no RDMA devices: {}", io::Error::last_os_error()));
        }
        let mut found = std::ptr::null_mut();
        for i in 0..n as usize {
            let device = unsafe { *list.add(i) };
            if unsafe { message((self.get_device_name)(device)) } == name {
                found = unsafe { (self.open_device)(device) };
            }
        }
        unsafe { (self.free_device_list)(list) };
        match found.is_null() {
            true => Err(format!("no RDMA device {name}")),
            false => Ok(found),
        }
    }

    /// `ibv_poll_cq` through the ops table.
    ///
    /// # Safety
    /// `cq` must be live.
    pub(crate) unsafe fn poll_cq(&self, cq: *mut Cq, wc: &mut [Wc]) -> c_int {
        let ops = unsafe { &(*(*cq).context).ops };
        let poll: PollCq = unsafe { std::mem::transmute(ops[11]) };
        unsafe { poll(cq, wc.len() as c_int, wc.as_mut_ptr()) }
    }

    /// # Safety
    /// `qp` and each linked `wr` must be live.
    pub(crate) unsafe fn post_send_bad(
        &self,
        qp: *mut Qp,
        wr: &mut SendWr,
    ) -> (c_int, *mut SendWr) {
        let ops = unsafe { &(*(*qp).context).ops };
        let post: PostSend = unsafe { std::mem::transmute(ops[25]) };
        let mut bad = std::ptr::null_mut();
        let rc = unsafe { post(qp, wr, &mut bad) };
        (rc, bad)
    }

    /// # Safety
    /// `qp` and each linked `wr` must be live.
    pub(crate) unsafe fn post_send(&self, qp: *mut Qp, wr: &mut SendWr) -> c_int {
        unsafe { self.post_send_bad(qp, wr).0 }
    }

    pub(crate) fn status(&self, code: u32) -> String {
        let text = unsafe { message((self.wc_status_str)(code as c_int)) };
        match code {
            RETRY_EXCEEDED => format!("{text}. Check that each port's GID reaches its peer"),
            _ => text,
        }
    }
}
