//! Check the server before sending a token.

use std::io::{Error, ErrorKind, Result};
use std::net::{Ipv4Addr, TcpStream};
use std::os::windows::io::{FromRawHandle, OwnedHandle};
use windows_sys::Win32::Foundation::{ERROR_INSUFFICIENT_BUFFER, FILETIME, NO_ERROR};
use windows_sys::Win32::NetworkManagement::IpHelper::{
    GetExtendedTcpTable, MIB_TCP_STATE_ESTAB, MIB_TCPROW_OWNER_PID, TCP_TABLE_OWNER_PID_CONNECTIONS,
};
use windows_sys::Win32::Networking::WinSock::AF_INET;
use windows_sys::Win32::System::Threading::{
    GetProcessTimes, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
};

fn process(pid: u32) -> Result<(OwnedHandle, u64)> {
    let raw = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
    if raw.is_null() {
        return Err(Error::last_os_error());
    }
    let handle = unsafe { OwnedHandle::from_raw_handle(raw) };
    let [mut start, mut end, mut kernel, mut user] = [FILETIME::default(); 4];
    if unsafe { GetProcessTimes(raw, &mut start, &mut end, &mut kernel, &mut user) } == 0 {
        return Err(Error::last_os_error());
    }
    let created = (u64::from(start.dwHighDateTime) << 32) | u64::from(start.dwLowDateTime);
    Ok((handle, created))
}

fn connections() -> Result<Vec<u32>> {
    let mut words = Vec::new();
    let mut bytes = 0;
    let mut buffer = std::ptr::null_mut();
    loop {
        let status = unsafe {
            GetExtendedTcpTable(
                buffer,
                &mut bytes,
                0,
                AF_INET.into(),
                TCP_TABLE_OWNER_PID_CONNECTIONS,
                0,
            )
        };
        match status {
            NO_ERROR => return Ok(words),
            ERROR_INSUFFICIENT_BUFFER => {
                words.resize(bytes.div_ceil(4) as usize, 0);
                buffer = words.as_mut_ptr().cast();
            }
            code => return Err(Error::from_raw_os_error(code as i32)),
        }
    }
}

pub(super) fn verify(stream: &TcpStream, (pid, expected): (u32, u64)) -> Result<()> {
    // Keep the PID reserved during the table lookup.
    let (_handle, created) = process(pid)?;
    let local = stream.local_addr()?;
    let peer = stream.peer_addr()?;
    let denied = Error::new(ErrorKind::PermissionDenied, "model-loader owner changed");
    let lo = Ipv4Addr::LOCALHOST;
    if created != expected || local.ip() != lo || peer.ip() != lo {
        return Err(denied);
    }
    let words = connections()?;
    // Windows returns a DWORD count followed by DWORD-aligned IPv4 rows.
    let rows = unsafe {
        std::slice::from_raw_parts(
            words[1..].as_ptr().cast::<MIB_TCPROW_OWNER_PID>(),
            words[0] as usize,
        )
    };
    let addr = u32::from_ne_bytes(lo.octets());
    for row in rows {
        if row.dwState == MIB_TCP_STATE_ESTAB as u32
            && row.dwOwningPid == pid
            && row.dwLocalAddr == addr
            && row.dwRemoteAddr == addr
            && row.dwLocalPort as u16 == peer.port().to_be()
            && row.dwRemotePort as u16 == local.port().to_be()
        {
            return Ok(());
        }
    }
    Err(denied)
}

#[cfg(test)]
mod owner_test;
