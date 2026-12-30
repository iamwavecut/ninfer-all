use std::collections::HashSet;
use std::fs::{File, create_dir};
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

// Both package formats use the same exclusive writer. Report new directories once
// and files at open and close, including short writes, to the staging owner.
pub fn unpack(
    file: &str,
    dir: &str,
    mut record: impl FnMut(&str) -> bool,
    mut advance: impl FnMut(usize) -> bool,
) -> Result<()> {
    // Limit the work between cancellation checks even for a single large backend.
    let mut buffer = vec![0; 256 * 1024];
    let mut progress = |n| {
        if advance(n) {
            Ok(())
        } else {
            Err(io::Error::other("Extraction cancelled"))
        }
    };
    let root = Path::new(dir);
    let mut created = HashSet::new();
    let mut package = None;
    let mut extract =
        |name: &Path, mode: Option<u32>, size: u64, input: &mut dyn Read| -> io::Result<()> {
            progress(0)?;
            let invalid = || io::Error::other("Unexpected server archive entry");
            // Activation moves exactly one package directory out of staging.
            // A second root would be left outside the replacement record.
            let first = name.components().next().ok_or_else(invalid)?.as_os_str();
            if package.get_or_insert_with(|| first.to_owned()) != first {
                return Err(invalid());
            }
            let mut relative = PathBuf::new();
            let mut parts = name.components().peekable();
            while let Some(part) = parts.next() {
                let Component::Normal(part) = part else {
                    return Err(invalid());
                };
                let part = part.to_str().ok_or_else(invalid)?;
                if part.contains([':', '\\']) {
                    return Err(invalid());
                }
                relative.push(part);
                let key = relative.to_str().ok_or_else(invalid)?;
                let target = root.join(&relative);
                let Some(_mode) = mode.filter(|_| parts.peek().is_none()) else {
                    if created.insert(relative.clone()) {
                        create_dir(target)?;
                        if !record(key) {
                            return Err(invalid());
                        }
                    }
                    continue;
                };
                let mut output = File::create_new(target)?;
                if !record(key) {
                    return Err(invalid());
                }
                let result = (|| {
                    let mut written = 0;
                    loop {
                        let n = match input.read(&mut buffer) {
                            Ok(0) => break,
                            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                            result => result?,
                        };
                        output.write_all(&buffer[..n])?;
                        written += n as u64;
                        // Exit through the normal close callback so the owner can
                        // identify and discard even a partially written file.
                        progress(n)?;
                    }
                    if written != size {
                        return Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            "Incomplete server file",
                        ));
                    }
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::PermissionsExt;
                        output.set_permissions(std::fs::Permissions::from_mode(_mode & 0o777))?;
                    }
                    output.sync_all()
                })();
                drop(output);
                let tracked = record(key);
                result?;
                if !tracked {
                    return Err(invalid());
                }
            }
            Ok(())
        };
    if file.ends_with(".7z") {
        let mut archive = sevenz_rust2::ArchiveReader::open(file, sevenz_rust2::Password::empty())?;
        archive.for_each_entries(|entry, input| {
            if entry.is_anti_item() {
                return Err(io::Error::other("Unexpected deletion").into());
            }
            let name = entry.name().replace('\\', "/");
            extract(
                Path::new(&name),
                (!entry.is_directory()).then_some(0o644),
                entry.size(),
                input,
            )?;
            Ok(true)
        })?;
    } else {
        let source = zstd::stream::read::Decoder::new(File::open(file)?)?;
        let mut archive = tar::Archive::new(source);
        for entry in archive.entries()? {
            let mut item = entry?;
            let ty = item.header().entry_type();
            let mode = if ty.is_file() {
                Some(item.header().mode()?)
            } else if ty.is_dir() {
                None
            } else {
                return Err("Unexpected server archive entry".into());
            };
            extract(&item.path()?.into_owned(), mode, item.size(), &mut item)?;
        }
    }
    Ok(())
}
