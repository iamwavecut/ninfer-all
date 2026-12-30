use ring::signature::{ED25519, UnparsedPublicKey};
use std::ffi::{CStr, c_char};
use std::fs::{File, create_dir_all};
use std::io::{Read, copy};
use std::path::{Component, Path};

fn hex<const N: usize>(value: &[u8]) -> Option<[u8; N]> {
    if value.len() != N * 2 {
        return None;
    }
    let mut result = [0; N];
    for (out, pair) in result.iter_mut().zip(value.chunks_exact(2)) {
        *out = u8::from_str_radix(std::str::from_utf8(pair).ok()?, 16).ok()?;
    }
    Some(result)
}

/// # Safety
/// All three arguments must be valid C strings for the duration of this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn desktop_signature(
    key: *const c_char,
    message: *const c_char,
    signature: *const c_char,
) -> bool {
    let Some(public) = hex::<32>(unsafe { CStr::from_ptr(key) }.to_bytes()) else {
        return false;
    };
    let Some(bytes) = hex::<64>(unsafe { CStr::from_ptr(signature) }.to_bytes()) else {
        return false;
    };
    UnparsedPublicKey::new(&ED25519, public)
        .verify(unsafe { CStr::from_ptr(message) }.to_bytes(), &bytes)
        .is_ok()
}

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

// Keep the signed macOS bundle intact. Windows and Linux use a flat layout.
// Write files ourselves, with no archive permissions, links or overwrites.
pub fn unpack(archive: &str, destination: &str) -> Result<()> {
    let zip = archive.ends_with(".zip");
    let mac = zip
        && Path::new(archive)
            .file_name()
            .is_some_and(|name| name.to_string_lossy().contains("-macos-"));
    let licenses = if mac {
        "NInfer-all.app/Contents/Resources/licenses"
    } else {
        "licenses"
    };
    let program = if mac {
        "NInfer-all.app/Contents/MacOS/ninfer-desktop"
    } else if zip {
        "ninfer-desktop.exe"
    } else {
        "ninfer-desktop"
    };
    let root = Path::new(destination);
    let mut remaining = 512 * 1024 * 1024u64;
    let mut store = |name: &Path, source: &mut dyn Read| -> Result<()> {
        if !name.components().all(|c| {
            matches!(c, Component::Normal(part)
            if !part.to_string_lossy().contains([':', '\\']))
        }) || !(name == Path::new(program)
            || name.starts_with(licenses)
            || (mac
                && (name == Path::new("NInfer-all.app/Contents/Info.plist")
                    || name == Path::new("NInfer-all.app/Contents/_CodeSignature/CodeResources"))))
        {
            return Err("Unexpected desktop package entry".into());
        }
        let output = root.join(name);
        create_dir_all(output.parent().ok_or("Missing directory")?)?;
        let mut file = File::create_new(output)?;
        let written = copy(&mut source.take(remaining + 1), &mut file)?;
        remaining = remaining.checked_sub(written).ok_or("Package too large")?;
        file.sync_all()?;
        Ok(())
    };
    let input = File::open(archive)?;
    if zip {
        let mut entries = zip::ZipArchive::new(input)?;
        for i in 0..entries.len() {
            let mut item = entries.by_index(i)?;
            if item.is_dir() {
                continue;
            }
            if !item.is_file() {
                return Err("Unexpected desktop ZIP entry".into());
            }
            let name = item.enclosed_name().ok_or("Invalid ZIP path")?;
            store(&name, &mut item)?;
        }
    } else {
        let mut entries = tar::Archive::new(flate2::read::GzDecoder::new(input));
        for item in entries.entries()? {
            let mut item = item?;
            let ty = item.header().entry_type();
            if ty.is_dir() {
                continue;
            }
            if !ty.is_file() {
                return Err("Unexpected desktop tar entry".into());
            }
            store(&item.path()?.into_owned(), &mut item)?;
        }
    }
    if !root.join(program).is_file() || !root.join(licenses).join("LICENSE").is_file() {
        return Err("Incomplete desktop archive".into());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(root.join(program), std::fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}
