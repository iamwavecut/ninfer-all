use sha2::{Digest, Sha256};
use std::ffi::{CStr, c_char, c_void};
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;
use std::time::Duration;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Callback = unsafe extern "C" fn(*mut c_void, *const u8, usize) -> bool;

fn get(url: &str, key: &str, offset: u64, writer: Callback, user: *mut c_void) -> Result<()> {
    let local = url.starts_with("http://");
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .proxy(None)
        .max_redirects(if local { 0 } else { 8 })
        .timeout_connect(Some(Duration::from_secs(if local { 1 } else { 10 })))
        .timeout_global(local.then_some(Duration::from_millis(900)))
        .timeout_per_read(Some(Duration::from_secs(20)))
        .build()
        .into();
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
    let mut response = request.call()?;
    if offset > 0
        && (response.status().as_u16() != 206
            || !response
                .headers()
                .get("content-range")
                .and_then(|v| v.to_str().ok())
                .unwrap_or_default()
                .starts_with(&format!("bytes {offset}-")))
    {
        return Err("Range unavailable".into());
    }
    if !response.status().is_success() {
        return Err("unexpected redirect".into());
    }
    let mut body = response.body_mut().as_reader();
    let mut chunk = vec![0; 128 * 1024];
    loop {
        let n = body.read(&mut chunk)?;
        if n == 0 {
            break;
        }
        if !unsafe { writer(user, chunk.as_ptr(), n) } {
            return Err("Transfer stopped".into());
        }
    }
    Ok(())
}

fn unpack(file: &str, dir: &str) -> Result<()> {
    if file.ends_with(".7z") {
        sevenz_rust2::decompress_file(file, dir)?;
    } else {
        let source = zstd::stream::read::Decoder::new(File::open(file)?)?;
        let mut archive = tar::Archive::new(source);
        for entry in archive.entries()? {
            let mut item = entry?;
            let ty = item.header().entry_type();
            if !(ty.is_file() || ty.is_dir()) || !item.unpack_in(Path::new(dir))? {
                return Err("Unexpected server archive entry".into());
            }
        }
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
) -> bool {
    let run = || -> Result<()> {
        let a = unsafe { CStr::from_ptr(first) }.to_str()?;
        let b = unsafe { CStr::from_ptr(second) }.to_str()?;
        match op {
            0 => get(a, b, 0, writer, user),
            4 => get(a, "", b.parse()?, writer, user),
            1 => {
                let mut hash = Sha256::new();
                let mut file = File::open(a)?;
                std::io::copy(&mut file, &mut hash)?;
                if format!("{:x}", hash.finalize()) != b.to_ascii_lowercase() {
                    return Err("SHA-256 mismatch".into());
                }
                Ok(())
            }
            2 => unpack(a, b),
            3 => {
                let _socket = std::net::TcpListener::bind(a)?;
                Ok(())
            }
            _ => Err("Unknown operation".into()),
        }
    };
    if let Err(e) = run() {
        let mut buf = unsafe { std::slice::from_raw_parts_mut(error, 512) };
        let _ = write!(buf, "{e}");
        unsafe { *error.add(511) = 0 };
        return false;
    }
    true
}
