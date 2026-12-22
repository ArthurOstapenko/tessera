//! Dynamic libibverbs wrappers and RoCEv2 GID discovery.

use std::net::Ipv4Addr;

pub(crate) const PORT: u8 = 1;

/// Local or remote RC queue pair endpoint.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct QpEnd {
    pub(crate) qpn: u32,
    pub(crate) psn: u32,
}

/// Parses an IPv4-mapped GID string (`::ffff:a.b.c.d`).
pub fn gid_ipv4(gid: &str) -> Option<Ipv4Addr> {
    let mut parts = gid.trim().split(':');
    for i in 0..6 {
        let seg = parts.next()?;
        let want = if i < 5 { "0000" } else { "ffff" };
        if !seg.eq_ignore_ascii_case(want) {
            return None;
        }
    }
    let hi = u16::from_str_radix(parts.next()?, 16).ok()?;
    let lo = u16::from_str_radix(parts.next()?, 16).ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some(Ipv4Addr::new(
        (hi >> 8) as u8,
        hi as u8,
        (lo >> 8) as u8,
        lo as u8,
    ))
}

/// Scans sysfs for active IPv4 RoCEv2 GIDs.
pub fn roce_addrs(root: &str) -> Vec<(Ipv4Addr, String, u32)> {
    let mut out = Vec::new();
    let Ok(entries) = std::fs::read_dir(root) else {
        return out;
    };
    let mut devs: Vec<String> = Vec::new();
    for entry in entries.flatten() {
        if let Ok(name) = entry.file_name().into_string() {
            devs.push(name);
        }
    }
    devs.sort();
    for dev in devs {
        let port = format!("{root}/{dev}/ports/{PORT}");
        let Ok(state) = std::fs::read_to_string(format!("{port}/state")) else {
            continue;
        };
        if !state.contains("ACTIVE") {
            continue;
        }
        for idx in 0..256u32 {
            let Ok(gid) = std::fs::read_to_string(format!("{port}/gids/{idx}")) else {
                break;
            };
            let Ok(kind) = std::fs::read_to_string(format!("{port}/gid_attrs/types/{idx}")) else {
                continue;
            };
            if kind.trim() != "RoCE v2" {
                continue;
            }
            if let Some(ip) = gid_ipv4(&gid) {
                out.push((ip, dev.clone(), idx));
            }
        }
    }
    out
}

#[cfg(target_os = "linux")]
mod imp {
    use super::super::ibv::{
        self, AhAttr, Context, Gid, GlobalRoute, PortAttr, QpAttr, QpCap, QpInitAttr, SendWr, Wc,
        mask,
    };
    use super::{PORT, QpEnd, roce_addrs};
    use std::ffi::{CStr, c_char, c_int, c_void};
    use std::io;
    use std::net::Ipv4Addr;
    use std::sync::{Arc, OnceLock};

    const SYSFS: &str = "/sys/class/infiniband";
    const RTLD_NOW: c_int = 2;
    const DEV_ATTR_BYTES: usize = 232;
    const DEV_MAX_QP_WR: usize = 112;
    const DEV_MAX_CQE: usize = 132;
    const DEV_MAX_QP_RD_ATOM: usize = 144;
    const DEV_MAX_QP_INIT_RD_ATOM: usize = 156;
    const PORT_ACTIVE: u32 = 4;

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlerror() -> *mut c_char;
    }

    type PostSend = unsafe extern "C" fn(*mut ibv::Qp, *mut SendWr, *mut *mut SendWr) -> c_int;
    type PollCq = unsafe extern "C" fn(*mut ibv::Cq, c_int, *mut Wc) -> c_int;

    struct Lib {
        get_device_list: unsafe extern "C" fn(*mut c_int) -> *mut *mut ibv::Device,
        free_device_list: unsafe extern "C" fn(*mut *mut ibv::Device),
        get_device_name: unsafe extern "C" fn(*mut ibv::Device) -> *const c_char,
        open_device: unsafe extern "C" fn(*mut ibv::Device) -> *mut Context,
        close_device: unsafe extern "C" fn(*mut Context) -> c_int,
        query_device: unsafe extern "C" fn(*mut Context, *mut u8) -> c_int,
        query_port: unsafe extern "C" fn(*mut Context, u8, *mut PortAttr) -> c_int,
        query_gid: unsafe extern "C" fn(*mut Context, u8, c_int, *mut Gid) -> c_int,
        alloc_pd: unsafe extern "C" fn(*mut Context) -> *mut ibv::Pd,
        dealloc_pd: unsafe extern "C" fn(*mut ibv::Pd) -> c_int,
        reg_mr: unsafe extern "C" fn(*mut ibv::Pd, *mut c_void, usize, c_int) -> *mut ibv::Mr,
        dereg_mr: unsafe extern "C" fn(*mut ibv::Mr) -> c_int,
        create_cq: unsafe extern "C" fn(
            *mut Context,
            c_int,
            *mut c_void,
            *mut c_void,
            c_int,
        ) -> *mut ibv::Cq,
        destroy_cq: unsafe extern "C" fn(*mut ibv::Cq) -> c_int,
        create_qp: unsafe extern "C" fn(*mut ibv::Pd, *mut QpInitAttr) -> *mut ibv::Qp,
        modify_qp: unsafe extern "C" fn(*mut ibv::Qp, *mut QpAttr, c_int) -> c_int,
        destroy_qp: unsafe extern "C" fn(*mut ibv::Qp) -> c_int,
        wc_status_str: unsafe extern "C" fn(c_int) -> *const c_char,
    }

    // SAFETY: `Lib` holds immutable function pointers.
    unsafe impl Send for Lib {}
    // SAFETY: `Lib` holds immutable function pointers.
    unsafe impl Sync for Lib {}

    macro_rules! drop_ibv {
        ($ty:ty, $field:ident, $fn_name:ident) => {
            impl Drop for $ty {
                fn drop(&mut self) {
                    if let Ok(l) = lib() {
                        // SAFETY: Handle was allocated by `libibverbs`.
                        unsafe {
                            let _ = (l.$fn_name)(self.$field);
                        }
                    }
                }
            }
        };
    }

    #[allow(clippy::missing_transmute_annotations)]
    fn load() -> Result<Lib, String> {
        // SAFETY: `dlopen` and `dlsym` resolve `libibverbs.so.1` symbols.
        unsafe {
            let h = dlopen(c"libibverbs.so.1".as_ptr(), RTLD_NOW);
            if h.is_null() {
                let err = dlerror();
                let msg = if err.is_null() {
                    "libibverbs.so.1 not found".to_string()
                } else {
                    CStr::from_ptr(err).to_string_lossy().into_owned()
                };
                return Err(msg);
            }
            macro_rules! sym {
                ($name:literal) => {{
                    let ptr = dlsym(h, concat!($name, "\0").as_ptr().cast());
                    if ptr.is_null() {
                        return Err(format!("libibverbs.so.1 missing {}", $name));
                    }
                    std::mem::transmute::<*mut c_void, _>(ptr)
                }};
            }
            Ok(Lib {
                get_device_list: sym!("ibv_get_device_list"),
                free_device_list: sym!("ibv_free_device_list"),
                get_device_name: sym!("ibv_get_device_name"),
                open_device: sym!("ibv_open_device"),
                close_device: sym!("ibv_close_device"),
                query_device: sym!("ibv_query_device"),
                query_port: sym!("ibv_query_port"),
                query_gid: sym!("ibv_query_gid"),
                alloc_pd: sym!("ibv_alloc_pd"),
                dealloc_pd: sym!("ibv_dealloc_pd"),
                reg_mr: sym!("ibv_reg_mr"),
                dereg_mr: sym!("ibv_dereg_mr"),
                create_cq: sym!("ibv_create_cq"),
                destroy_cq: sym!("ibv_destroy_cq"),
                create_qp: sym!("ibv_create_qp"),
                modify_qp: sym!("ibv_modify_qp"),
                destroy_qp: sym!("ibv_destroy_qp"),
                wc_status_str: sym!("ibv_wc_status_str"),
            })
        }
    }

    fn lib() -> io::Result<&'static Lib> {
        static LIB: OnceLock<Result<Lib, String>> = OnceLock::new();
        LIB.get_or_init(load)
            .as_ref()
            .map_err(|e| io::Error::new(io::ErrorKind::Unsupported, e.clone()))
    }

    /// Formats an `ibv_wc_status` code.
    pub(crate) fn wc_status(status: u32) -> String {
        match lib() {
            Ok(l) => {
                // SAFETY: `ibv_wc_status_str` returns a static C string.
                let ptr = unsafe { (l.wc_status_str)(status as c_int) };
                if ptr.is_null() {
                    format!("status {status}")
                } else {
                    // SAFETY: Non-null pointer from `ibv_wc_status_str`.
                    unsafe { CStr::from_ptr(ptr) }
                        .to_string_lossy()
                        .into_owned()
                }
            }
            Err(_) => format!("status {status}"),
        }
    }

    /// Opened RDMA device bound to one RoCEv2 GID.
    pub(crate) struct Device {
        ctx: *mut Context,
        pub(crate) name: String,
        pub(crate) gid_index: u32,
        pub(crate) gid: [u8; 16],
        pub(crate) mtu: u32,
        pub(crate) max_qp_wr: u32,
        pub(crate) max_cqe: u32,
        pub(crate) max_init_rd_atom: u32,
    }

    // SAFETY: `ibv_context` is thread-safe in libibverbs.
    unsafe impl Send for Device {}
    // SAFETY: `ibv_context` is thread-safe in libibverbs.
    unsafe impl Sync for Device {}

    impl Device {
        /// Opens the active RoCEv2 device owning `ip`.
        pub(crate) fn open(ip: Ipv4Addr) -> io::Result<Arc<Self>> {
            let l = lib()?;
            let found = roce_addrs(SYSFS).into_iter().find(|(a, _, _)| *a == ip);
            let Some((_, name, gid_index)) = found else {
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("no active RoCE v2 GID for {ip}"),
                ));
            };
            // SAFETY: Valid `libibverbs` device enumeration and query calls.
            unsafe {
                let mut count: c_int = 0;
                let list = (l.get_device_list)(&mut count);
                if list.is_null() {
                    return Err(io::Error::other("ibv_get_device_list failed"));
                }
                let mut ctx = std::ptr::null_mut();
                for i in 0..count as usize {
                    let dev = *list.add(i);
                    let dev_name = CStr::from_ptr((l.get_device_name)(dev)).to_bytes();
                    if dev_name == name.as_bytes() {
                        ctx = (l.open_device)(dev);
                        break;
                    }
                }
                (l.free_device_list)(list);
                if ctx.is_null() {
                    return Err(io::Error::other(format!("ibv_open_device {name} failed")));
                }
                let mut gid = Gid::default();
                let mut da = [0u8; DEV_ATTR_BYTES + 256];
                let mut pa = PortAttr::default();
                if (l.query_device)(ctx, da.as_mut_ptr()) != 0
                    || (l.query_port)(ctx, PORT, &mut pa) != 0
                    || (l.query_gid)(ctx, PORT, gid_index as c_int, &mut gid) != 0
                {
                    let _ = (l.close_device)(ctx);
                    return Err(io::Error::other(format!("query {name} failed")));
                }
                if pa.state != PORT_ACTIVE {
                    let _ = (l.close_device)(ctx);
                    return Err(io::Error::other(format!("{name} port not active")));
                }
                let read_u32 = |buf: &[u8], off: usize| {
                    u32::from_ne_bytes(buf[off..off + 4].try_into().unwrap())
                };
                let _ = read_u32(&da, DEV_MAX_QP_RD_ATOM);
                Ok(Arc::new(Self {
                    ctx,
                    name,
                    gid_index,
                    gid: gid.0,
                    mtu: pa.active_mtu,
                    max_qp_wr: read_u32(&da, DEV_MAX_QP_WR),
                    max_cqe: read_u32(&da, DEV_MAX_CQE),
                    max_init_rd_atom: read_u32(&da, DEV_MAX_QP_INIT_RD_ATOM),
                }))
            }
        }
    }
    drop_ibv!(Device, ctx, close_device);

    /// Protection domain bound to `dev`.
    pub(crate) struct Pd {
        pd: *mut ibv::Pd,
        pub(crate) dev: Arc<Device>,
    }

    // SAFETY: `ibv_pd` is thread-safe in libibverbs.
    unsafe impl Send for Pd {}
    // SAFETY: `ibv_pd` is thread-safe in libibverbs.
    unsafe impl Sync for Pd {}

    impl Pd {
        pub(crate) fn new(dev: &Arc<Device>) -> io::Result<Arc<Self>> {
            // SAFETY: `dev.ctx` is a live context.
            let pd = unsafe { (lib()?.alloc_pd)(dev.ctx) };
            if pd.is_null() {
                return Err(io::Error::other(format!(
                    "ibv_alloc_pd {} failed",
                    dev.name
                )));
            }
            Ok(Arc::new(Self {
                pd,
                dev: dev.clone(),
            }))
        }
    }
    drop_ibv!(Pd, pd, dealloc_pd);

    /// Registered memory region for local staging.
    pub(crate) struct Mr {
        mr: *mut ibv::Mr,
        _pd: Arc<Pd>,
    }

    // SAFETY: `ibv_mr` handle is thread-safe.
    unsafe impl Send for Mr {}
    // SAFETY: `ibv_mr` handle is thread-safe.
    unsafe impl Sync for Mr {}

    impl Mr {
        pub(crate) fn new(
            pd: &Arc<Pd>,
            addr: *mut u8,
            len: usize,
            access: u32,
        ) -> io::Result<Self> {
            // SAFETY: Caller guarantees memory outlives this `Mr`.
            let mr = unsafe { (lib()?.reg_mr)(pd.pd, addr.cast(), len, access as c_int) };
            if mr.is_null() {
                return Err(io::Error::other(format!(
                    "ibv_reg_mr {} bytes failed: {}",
                    len,
                    io::Error::last_os_error()
                )));
            }
            Ok(Self {
                mr,
                _pd: pd.clone(),
            })
        }

        pub(crate) fn lkey(&self) -> u32 {
            // SAFETY: `self.mr` is valid until `Drop`.
            unsafe { (*self.mr).lkey }
        }
    }
    drop_ibv!(Mr, mr, dereg_mr);

    /// Completion queue for one RC queue pair.
    pub(crate) struct Cq {
        cq: *mut ibv::Cq,
        dev: Arc<Device>,
    }

    // SAFETY: `ibv_cq` is owned by one `RemoteStore`.
    unsafe impl Send for Cq {}
    // SAFETY: `ibv_cq` is owned by one `RemoteStore`.
    unsafe impl Sync for Cq {}

    impl Cq {
        pub(crate) fn new(dev: &Arc<Device>, entries: u32) -> io::Result<Arc<Self>> {
            let n = entries.min(dev.max_cqe).max(1) as c_int;
            // SAFETY: `dev.ctx` is a valid context.
            let cq = unsafe {
                (lib()?.create_cq)(dev.ctx, n, std::ptr::null_mut(), std::ptr::null_mut(), 0)
            };
            if cq.is_null() {
                return Err(io::Error::other(format!(
                    "ibv_create_cq {} failed",
                    dev.name
                )));
            }
            Ok(Arc::new(Self {
                cq,
                dev: dev.clone(),
            }))
        }

        pub(crate) fn poll(&self, wc: &mut [Wc]) -> io::Result<usize> {
            // SAFETY: `ops[11]` is `ibv_context::ops.poll_cq`.
            let n = unsafe {
                let ops = &(*(*self.cq).context).ops;
                let poll: PollCq = std::mem::transmute(ops[11]);
                poll(self.cq, wc.len() as c_int, wc.as_mut_ptr())
            };
            if n < 0 {
                return Err(io::Error::other(format!(
                    "ibv_poll_cq {} failed",
                    self.dev.name
                )));
            }
            Ok(n as usize)
        }
    }
    drop_ibv!(Cq, cq, destroy_cq);

    /// RC queue pair for one-sided RDMA operations.
    pub(crate) struct Qp {
        qp: *mut ibv::Qp,
        pub(crate) pd: Arc<Pd>,
        pub(crate) cq: Arc<Cq>,
        pub(crate) depth: u32,
        pub(crate) psn: u32,
    }

    // SAFETY: `ibv_qp` is owned by one `RemoteStore`.
    unsafe impl Send for Qp {}
    // SAFETY: `ibv_qp` is owned by one `RemoteStore`.
    unsafe impl Sync for Qp {}

    impl Qp {
        pub(crate) fn new(pd: &Arc<Pd>, cq: &Arc<Cq>, depth: u32, psn: u32) -> io::Result<Self> {
            let l = lib()?;
            let depth = depth.min(pd.dev.max_qp_wr).max(1);
            let mut init = QpInitAttr {
                qp_context: std::ptr::null_mut(),
                send_cq: cq.cq,
                recv_cq: cq.cq,
                srq: std::ptr::null_mut(),
                cap: QpCap {
                    max_send_wr: depth,
                    max_recv_wr: 1,
                    max_send_sge: 1,
                    max_recv_sge: 1,
                    max_inline_data: 0,
                },
                qp_type: ibv::QPT_RC,
                sq_sig_all: 0,
            };
            // SAFETY: `pd.pd` and `init` are valid.
            let qp = unsafe { (l.create_qp)(pd.pd, &mut init) };
            if qp.is_null() {
                return Err(io::Error::other(format!(
                    "ibv_create_qp {} failed: {}",
                    pd.dev.name,
                    io::Error::last_os_error()
                )));
            }
            let out = Self {
                qp,
                pd: pd.clone(),
                cq: cq.clone(),
                depth,
                psn: psn & 0x00ff_ffff,
            };
            let mut attr = QpAttr {
                qp_state: ibv::QPS_INIT,
                port_num: PORT,
                qp_access_flags: ibv::ACCESS_LOCAL_WRITE,
                ..Default::default()
            };
            out.modify(
                &mut attr,
                mask::STATE | mask::PKEY_INDEX | mask::PORT | mask::ACCESS_FLAGS,
                "INIT",
            )?;
            Ok(out)
        }

        pub(crate) fn end(&self) -> QpEnd {
            // SAFETY: `self.qp` is valid until `Drop`.
            let qpn = unsafe { (*self.qp).qp_num };
            QpEnd { qpn, psn: self.psn }
        }

        fn modify(&self, attr: &mut QpAttr, bits: c_int, state: &str) -> io::Result<()> {
            // SAFETY: `self.qp` and `attr` are valid.
            let rc = unsafe { (lib()?.modify_qp)(self.qp, attr, bits) };
            if rc != 0 {
                return Err(io::Error::other(format!(
                    "QP {} -> {state} failed: {}",
                    self.pd.dev.name,
                    io::Error::from_raw_os_error(rc)
                )));
            }
            Ok(())
        }

        pub(crate) fn connect(
            &self,
            peer: QpEnd,
            peer_gid: &[u8; 16],
            mtu: u32,
            rd_atom: u32,
            timeout: u8,
        ) -> io::Result<()> {
            let mut rtr = QpAttr {
                qp_state: ibv::QPS_RTR,
                path_mtu: mtu,
                dest_qp_num: peer.qpn,
                rq_psn: peer.psn,
                max_dest_rd_atomic: 0,
                min_rnr_timer: 12,
                ah_attr: AhAttr {
                    grh: GlobalRoute {
                        dgid: Gid(*peer_gid),
                        sgid_index: self.pd.dev.gid_index as u8,
                        hop_limit: 64,
                        ..Default::default()
                    },
                    is_global: 1,
                    port_num: PORT,
                    ..Default::default()
                },
                ..Default::default()
            };
            self.modify(
                &mut rtr,
                mask::STATE
                    | mask::AV
                    | mask::PATH_MTU
                    | mask::DEST_QPN
                    | mask::RQ_PSN
                    | mask::MAX_DEST_RD_ATOMIC
                    | mask::MIN_RNR_TIMER,
                "RTR",
            )?;
            let mut rts = QpAttr {
                qp_state: ibv::QPS_RTS,
                timeout,
                retry_cnt: 7,
                rnr_retry: 7,
                sq_psn: self.psn,
                max_rd_atomic: rd_atom.min(255) as u8,
                ..Default::default()
            };
            self.modify(
                &mut rts,
                mask::STATE
                    | mask::TIMEOUT
                    | mask::RETRY_CNT
                    | mask::RNR_RETRY
                    | mask::SQ_PSN
                    | mask::MAX_QP_RD_ATOMIC,
                "RTS",
            )
        }

        /// # Safety
        /// `wr` and scatter buffers must outlive completion.
        pub(crate) unsafe fn post(&self, wr: *mut SendWr) -> io::Result<()> {
            let mut bad = std::ptr::null_mut();
            // SAFETY: `ops[25]` is `ibv_context::ops.post_send`.
            let rc = unsafe {
                let ops = &(*(*self.qp).context).ops;
                let post: PostSend = std::mem::transmute(ops[25]);
                post(self.qp, wr, &mut bad)
            };
            if rc != 0 {
                return Err(io::Error::other(format!(
                    "ibv_post_send: {}",
                    io::Error::from_raw_os_error(rc)
                )));
            }
            Ok(())
        }
    }
    drop_ibv!(Qp, qp, destroy_qp);
}

#[cfg(not(target_os = "linux"))]
mod imp {
    use super::super::ibv::{SendWr, Wc};
    use super::QpEnd;
    use std::io;
    use std::net::Ipv4Addr;
    use std::sync::Arc;

    pub(crate) fn wc_status(status: u32) -> String {
        format!("status {status}")
    }

    pub(crate) struct Device {
        pub(crate) name: String,
        pub(crate) gid: [u8; 16],
        pub(crate) mtu: u32,
        pub(crate) max_init_rd_atom: u32,
    }

    impl Device {
        pub(crate) fn open(_ip: Ipv4Addr) -> io::Result<Arc<Self>> {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "RDMA requires Linux libibverbs",
            ))
        }
    }

    pub(crate) struct Pd;
    impl Pd {
        pub(crate) fn new(_dev: &Arc<Device>) -> io::Result<Arc<Self>> {
            Err(io::Error::new(io::ErrorKind::Unsupported, "no RDMA"))
        }
    }

    pub(crate) struct Mr;
    impl Mr {
        pub(crate) fn new(
            _pd: &Arc<Pd>,
            _addr: *mut u8,
            _len: usize,
            _access: u32,
        ) -> io::Result<Self> {
            Err(io::Error::new(io::ErrorKind::Unsupported, "no RDMA"))
        }
        pub(crate) fn lkey(&self) -> u32 {
            0
        }
    }

    pub(crate) struct Cq;
    impl Cq {
        pub(crate) fn new(_dev: &Arc<Device>, _entries: u32) -> io::Result<Arc<Self>> {
            Err(io::Error::new(io::ErrorKind::Unsupported, "no RDMA"))
        }
        pub(crate) fn poll(&self, _wc: &mut [Wc]) -> io::Result<usize> {
            Ok(0)
        }
    }

    pub(crate) struct Qp {
        pub(crate) cq: Arc<Cq>,
        pub(crate) depth: u32,
    }

    impl Qp {
        pub(crate) fn new(
            _pd: &Arc<Pd>,
            _cq: &Arc<Cq>,
            _depth: u32,
            _psn: u32,
        ) -> io::Result<Self> {
            Err(io::Error::new(io::ErrorKind::Unsupported, "no RDMA"))
        }
        pub(crate) fn end(&self) -> QpEnd {
            QpEnd::default()
        }
        pub(crate) fn connect(
            &self,
            _peer: QpEnd,
            _peer_gid: &[u8; 16],
            _mtu: u32,
            _rd_atom: u32,
            _timeout: u8,
        ) -> io::Result<()> {
            Err(io::Error::new(io::ErrorKind::Unsupported, "no RDMA"))
        }
        /// # Safety
        /// Stub on non-Linux targets.
        pub(crate) unsafe fn post(&self, _wr: *mut SendWr) -> io::Result<()> {
            Err(io::Error::new(io::ErrorKind::Unsupported, "no RDMA"))
        }
    }
}

pub(crate) use imp::{Cq, Device, Mr, Pd, Qp, wc_status};
