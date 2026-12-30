use sha2::{Digest, Sha256};
use std::ffi::{CStr, c_char, c_void};
use std::fs::File;
use std::io::{Read, Write};
use std::time::Duration;
use ureq::unversioned::resolver::{DefaultResolver, ResolvedSocketAddrs, Resolver};
use ureq::unversioned::transport::{DefaultConnector, NextTimeout};

// The system resolver also reports lookup failures as plain I/O errors.
// Identify those here, while they are distinguishable from socket failures.
#[derive(Debug)]
struct Lookup;

impl Resolver for Lookup {
    fn resolve(
        &self,
        uri: &ureq::http::Uri,
        config: &ureq::config::Config,
        timeout: NextTimeout,
    ) -> std::result::Result<ResolvedSocketAddrs, ureq::Error> {
        DefaultResolver::default()
            .resolve(uri, config, timeout)
            .map_err(|error| match error {
                ureq::Error::Io(_) => ureq::Error::HostNotFound,
                other => other,
            })
    }
}

// desktop_io returns zero on success, a TransferError (process.h), a
// ListenError (model.h), or the original HTTP status for 4xx/5xx.
#[derive(Debug, Clone, Copy)]
#[repr(u32)]
enum Fault {
    Other = 1,
    Dns = 2,
    Connection = 3,
    Timeout = 4,
    Tls = 5,
    Redirect = 6,
    Range = 7,
    Write = 8,
    Checksum = 9,
    Response = 10,
    Space = 12,
    Busy = 21,
    Denied = 22,
    Unavailable = 23,
}

impl std::fmt::Display for Fault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for Fault {}

fn code(error: &(dyn std::error::Error + 'static)) -> u32 {
    use ureq::Error;
    let io = match error.downcast_ref::<sevenz_rust2::Error>() {
        Some(sevenz_rust2::Error::Io(e, _) | sevenz_rust2::Error::MaybeBadPassword(e)) => Some(e),
        _ => error.downcast_ref::<std::io::Error>(),
    };
    if io.is_some_and(|e| e.kind() == std::io::ErrorKind::StorageFull) {
        return Fault::Space as u32;
    }
    let fault = match error.downcast_ref::<Error>() {
        Some(Error::StatusCode(status)) => return u32::from(*status),
        Some(Error::HostNotFound) => Fault::Dns,
        Some(Error::Timeout(_)) => Fault::Timeout,
        Some(Error::Io(e)) if e.kind() == std::io::ErrorKind::TimedOut => Fault::Timeout,
        Some(Error::Io(e)) if e.get_ref().is_some_and(|inner| inner.is::<rustls::Error>()) => {
            Fault::Tls
        }
        Some(Error::Io(_) | Error::ConnectionFailed | Error::BodyStalled) => Fault::Connection,
        Some(Error::Tls(_) | Error::Rustls(_) | Error::TlsRequired) => Fault::Tls,
        Some(Error::RedirectFailed | Error::TooManyRedirects) => Fault::Redirect,
        Some(_) => Fault::Response,
        None => *error.downcast_ref::<Fault>().unwrap_or(&Fault::Other),
    };
    fault as u32
}

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Callback = unsafe extern "C" fn(*mut c_void, *const u8, usize) -> bool;

/// # Safety
/// Four NUL-terminated inputs stay alive for the call. The reply buffer
/// holds 4096 bytes plus the terminator. Return an HTTP status or Fault.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn desktop_report_post(
    url: *const c_char,
    digest: *const c_char,
    ticket: *const c_char,
    data: *const c_char,
    reply: *mut u8,
) -> u32 {
    let run = || -> Result<u32> {
        let url = unsafe { CStr::from_ptr(url) }.to_str()?;
        let digest = unsafe { CStr::from_ptr(digest) }.to_str()?;
        let ticket = unsafe { CStr::from_ptr(ticket) }.to_str()?;
        let data = unsafe { CStr::from_ptr(data) }.to_bytes();
        let config = ureq::Agent::config_builder()
            .proxy(None)
            .max_redirects(0)
            .timeout_connect(Some(Duration::from_secs(5)))
            .timeout_global(Some(Duration::from_secs(20)))
            .build();
        let agent = ureq::Agent::with_parts(config, DefaultConnector::default(), Lookup);
        let mut request = agent
            .post(url)
            .header("Content-Type", "application/json")
            .header("Idempotency-Key", digest);
        if !ticket.is_empty() {
            request = request.header("X-NInfer-Ticket", ticket);
        }
        let mut response = request.send(data)?;
        if response.status().is_redirection() {
            return Err(Fault::Redirect.into());
        }
        let buf = unsafe { std::slice::from_raw_parts_mut(reply, 4097) };
        let mut reader = response.body_mut().as_reader();
        let mut used = 0;
        while used < buf.len() {
            let count = reader.read(&mut buf[used..]).map_err(ureq::Error::from)?;
            if count == 0 {
                break;
            }
            used += count;
        }
        if used > 4096 || buf[..used].contains(&0) {
            return Err(Fault::Response.into());
        }
        buf[used] = 0;
        Ok(response.status().as_u16().into())
    };
    run().unwrap_or_else(|e| code(e.as_ref()))
}

fn get(
    url: &str,
    key: &str,
    monitor: bool,
    offset: u64,
    etag: Option<&str>,
    writer: Callback,
    user: *mut c_void,
) -> Result<()> {
    let local = url.starts_with("http://");
    let config = ureq::Agent::config_builder()
        .proxy(None)
        // The monitor distinguishes model_loading from a failed engine by the 503 body.
        // A router with no model in memory also identifies that state in a 404 body.
        .http_status_as_error(!monitor)
        .max_redirects(if local { 0 } else { 8 })
        .timeout_connect(Some(Duration::from_secs(if local { 1 } else { 10 })))
        .timeout_global(if local {
            Some(Duration::from_millis(900))
        } else {
            etag.map(|_| Duration::from_secs(12))
        })
        .timeout_per_read(Some(Duration::from_secs(20)))
        .timeout_resolve(Some(Duration::from_secs(if local { 1 } else { 10 })))
        .build();
    let agent = ureq::Agent::with_parts(config, DefaultConnector::default(), Lookup);
    let mut request = agent.get(url).header("User-Agent", "NInfer-all desktop");
    if !key.is_empty() {
        if !local {
            return Err("unexpected credential destination".into());
        }
        request = request.header("Authorization", format!("Bearer {key}"));
    }
    if offset > 0 {
        request = request.header("Range", format!("bytes={offset}-"));
    }
    if let Some(tag) = etag.filter(|tag| !tag.is_empty()) {
        request = request.header("If-None-Match", tag);
    }
    let mut response = match request.call() {
        Err(ureq::Error::StatusCode(416)) if offset > 0 => return Err(Fault::Range.into()),
        other => other?,
    };
    if let Some(tag) = etag {
        // Empty output represents a conditional 304. Prefix 200 bodies with the returned ETag.
        if response.status().as_u16() == 304 && !tag.is_empty() {
            return Ok(());
        }
        if response.status().as_u16() != 200 {
            return Err(Fault::Response.into());
        }
        let header = response
            .headers()
            .get("etag")
            .and_then(|v| v.to_str().ok())
            .unwrap_or_default();
        let line = format!("{header}\n");
        if !unsafe { writer(user, line.as_ptr(), line.len()) } {
            return Err(Fault::Response.into());
        }
    }
    if offset > 0
        && (response.status().as_u16() != 206
            || !response
                .headers()
                .get("content-range")
                .and_then(|v| v.to_str().ok())
                .unwrap_or_default()
                .starts_with(&format!("bytes {offset}-")))
    {
        return Err(Fault::Range.into());
    }
    let status = response.status();
    if monitor && (status.is_client_error() || status.is_server_error()) {
        if !matches!(status.as_u16(), 404 | 503) {
            return Err(ureq::Error::StatusCode(status.as_u16()).into());
        }
    } else if !status.is_success() {
        return Err(Fault::Redirect.into());
    }
    let mut body = response.body_mut().as_reader();
    let mut chunk = vec![0; 128 * 1024];
    loop {
        let n = body.read(&mut chunk).map_err(ureq::Error::from)?;
        if n == 0 {
            break;
        }
        if !unsafe { writer(user, chunk.as_ptr(), n) } {
            return Err(Fault::Write.into());
        }
    }
    if !status.is_success() {
        return Err(ureq::Error::StatusCode(status.as_u16()).into());
    }
    Ok(())
}

/// # Safety
/// Caller retains all strings and the callback context until this returns.
/// error points to 512 writable bytes. Operations are synchronous.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn desktop_io(
    op: u32,
    first: *const c_char,
    second: *const c_char,
    writer: Callback,
    user: *mut c_void,
    error: *mut u8,
) -> u32 {
    let run = || -> Result<()> {
        let a = unsafe { CStr::from_ptr(first) }.to_str()?;
        let b = unsafe { CStr::from_ptr(second) }.to_str()?;
        match op {
            0 => get(a, b, true, 0, None, writer, user),
            4 => get(a, "", false, b.parse()?, None, writer, user),
            5 => get(a, "", false, 0, Some(b), writer, user),
            6 => {
                let digest = format!("{:x}", Sha256::digest(a.as_bytes()));
                if !unsafe { writer(user, digest.as_ptr(), digest.len()) } {
                    return Err("Cannot return digest".into());
                }
                Ok(())
            }
            1 => {
                let mut hash = Sha256::new();
                let mut file = File::open(a)?;
                // A download can be many GiB. Report each hashed block and
                // stop before comparing an incomplete hash with the manifest.
                let mut chunk = vec![0; 1024 * 1024];
                loop {
                    let n = match file.read(&mut chunk) {
                        Ok(0) => break,
                        Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                        result => result?,
                    };
                    hash.update(&chunk[..n]);
                    if !user.is_null() && !unsafe { writer(user, chunk.as_ptr(), n) } {
                        return Err("File verification cancelled".into());
                    }
                }
                if format!("{:x}", hash.finalize()) != b.to_ascii_lowercase() {
                    return Err(Fault::Checksum.into());
                }
                Ok(())
            }
            // During extraction a non-null pointer carries a staged path.
            // A null pointer reports the number of uncompressed bytes written.
            2 => crate::archive::unpack(
                a,
                b,
                |name| unsafe { writer(user, name.as_ptr(), name.len()) },
                |count| unsafe { writer(user, std::ptr::null(), count) },
            ),
            7 => crate::launcher::unpack(a, b),
            3 => {
                use std::io::ErrorKind;
                use std::net::{TcpListener, ToSocketAddrs};
                let addresses: Vec<_> = a
                    .to_socket_addrs()
                    .map_err(|_| Fault::Unavailable)?
                    .collect();
                if addresses.is_empty() {
                    return Err(Fault::Unavailable.into());
                }
                let _socket = TcpListener::bind(&addresses[..]).map_err(|e| match e.kind() {
                    ErrorKind::AddrInUse => Fault::Busy,
                    ErrorKind::PermissionDenied => Fault::Denied,
                    ErrorKind::AddrNotAvailable => Fault::Unavailable,
                    _ => Fault::Other,
                })?;
                Ok(())
            }
            _ => Err("Unknown operation".into()),
        }
    };
    if let Err(e) = run() {
        let mut buf = unsafe { std::slice::from_raw_parts_mut(error, 512) };
        let _ = write!(buf, "{e}");
        unsafe { *error.add(511) = 0 };
        let status = code(e.as_ref());
        // Only the download callback returns Write for a local disk error.
        if status == Fault::Write as u32 && op != 4 {
            return Fault::Response as u32;
        }
        return status;
    }
    0
}
