use std::fs::{File, OpenOptions};
use std::io;
use std::os::fd::{AsRawFd, RawFd};
use std::path::Path;

use crate::error::FluxError;

/// Direct-I/O file wrapper using macOS `fcntl(F_NOCACHE, 1)` so large weight/cache
/// transfers bypass the unified-memory file page cache.
#[derive(Debug)]
pub struct DirectFile {
    file: File,
    nocache_enabled: bool,
}

/// Cap individual `pread(2)`/`pwrite(2)` syscalls well below macOS/Darwin's `INT_MAX`
/// (`2 GiB - 1`) limit so multi-gigabyte tensors (e.g. `9.5 GiB` PLE or `188 GiB` Engram)
/// never fail with `EINVAL` (`os error 22`).
const MAX_DARWIN_IO_CHUNK: usize = 128 * 1024 * 1024;

impl DirectFile {
    /// Open an existing file read-only with `F_NOCACHE` enabled.
    pub fn open_readonly(path: impl AsRef<Path>) -> Result<Self, FluxError> {
        let file = OpenOptions::new()
            .read(true)
            .open(path.as_ref())
            .map_err(|source| FluxError::Io {
                op: "DirectFile::open_readonly",
                source,
            })?;
        Self::from_file_nocache(file)
    }

    /// Create or truncate a read-write file with `F_NOCACHE` enabled.
    pub fn create_readwrite(path: impl AsRef<Path>) -> Result<Self, FluxError> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path.as_ref())
            .map_err(|source| FluxError::Io {
                op: "DirectFile::create_readwrite",
                source,
            })?;
        Self::from_file_nocache(file)
    }

    /// Open an existing file read-write (creating if missing) with `F_NOCACHE` enabled.
    pub fn open_readwrite(path: impl AsRef<Path>) -> Result<Self, FluxError> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .open(path.as_ref())
            .map_err(|source| FluxError::Io {
                op: "DirectFile::open_readwrite",
                source,
            })?;
        Self::from_file_nocache(file)
    }

    /// Wrap an existing `File` and enable `fcntl(F_NOCACHE, 1)`.
    pub fn from_file_nocache(file: File) -> Result<Self, FluxError> {
        set_fcntl_flag(file.as_raw_fd(), libc::F_NOCACHE, 1, "fcntl(F_NOCACHE)")?;
        Ok(Self {
            file,
            nocache_enabled: true,
        })
    }

    /// Configure macOS kernel readahead (`fcntl(F_RDAHEAD, 0|1)`).
    /// Disable (`false`) for random 16 KiB / 64 KiB gathers to avoid wasted NVMe traffic.
    pub fn set_readahead(&self, enabled: bool) -> Result<(), FluxError> {
        set_fcntl_flag(
            self.file.as_raw_fd(),
            libc::F_RDAHEAD,
            if enabled { 1 } else { 0 },
            "fcntl(F_RDAHEAD)",
        )
    }

    #[inline]
    pub fn is_nocache(&self) -> bool {
        self.nocache_enabled
    }

    #[inline]
    pub fn as_file(&self) -> &File {
        &self.file
    }

    #[inline]
    pub fn as_raw_fd(&self) -> RawFd {
        self.file.as_raw_fd()
    }

    pub fn len(&self) -> Result<u64, FluxError> {
        Ok(self
            .file
            .metadata()
            .map_err(|source| FluxError::Io {
                op: "DirectFile::len",
                source,
            })?
            .len())
    }

    pub fn is_empty(&self) -> Result<bool, FluxError> {
        Ok(self.len()? == 0)
    }

    pub fn set_len(&self, len: u64) -> Result<(), FluxError> {
        self.file.set_len(len).map_err(|source| FluxError::Io {
            op: "DirectFile::set_len",
            source,
        })
    }

    /// Position-independent exact read via `pread(2)` (thread-safe across shared `DirectFile`).
    pub fn pread_exact(&self, mut offset: u64, mut buf: &mut [u8]) -> Result<(), FluxError> {
        let fd = self.file.as_raw_fd();
        while !buf.is_empty() {
            let off_t = libc::off_t::try_from(offset).map_err(|_| FluxError::InvalidArg {
                op: "pread_exact",
                detail: format!("offset {offset} exceeds off_t"),
            })?;
            let chunk_len = buf.len().min(MAX_DARWIN_IO_CHUNK);
            // SAFETY: fd is valid and buf[..chunk_len] is a valid writable byte slice.
            let n = unsafe { libc::pread(fd, buf.as_mut_ptr().cast(), chunk_len, off_t) };
            if n < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(FluxError::Io {
                    op: "pread",
                    source: err,
                });
            }
            if n == 0 {
                return Err(FluxError::Io {
                    op: "pread",
                    source: io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        format!("unexpected EOF at offset {offset} with {} bytes remaining", buf.len()),
                    ),
                });
            }
            let read = n as usize;
            offset += read as u64;
            buf = &mut buf[read..];
        }
        Ok(())
    }

    /// Position-independent scatter read via `preadv(2)` (loops on partial reads / `EINTR`).
    pub fn preadv_exact(&self, offset: u64, bufs: &mut [&mut [u8]]) -> Result<usize, FluxError> {
        let fd = self.file.as_raw_fd();
        let total: usize = bufs.iter().map(|b| b.len()).sum();
        if total == 0 {
            return Ok(0);
        }

        let mut iovecs: Vec<libc::iovec> = bufs
            .iter_mut()
            .filter(|b| !b.is_empty())
            .map(|b| libc::iovec {
                iov_base: b.as_mut_ptr().cast(),
                iov_len: b.len(),
            })
            .collect();

        let mut current_off = offset;
        let mut cur_idx = 0usize;
        let mut total_read = 0usize;

        while cur_idx < iovecs.len() {
            let remaining_iov = &mut iovecs[cur_idx..];
            let iovcnt = remaining_iov.len().min(libc::IOV_MAX as usize) as libc::c_int;
            let off_t =
                libc::off_t::try_from(current_off).map_err(|_| FluxError::InvalidArg {
                    op: "preadv_exact",
                    detail: format!("offset {current_off} exceeds off_t"),
                })?;

            // SAFETY: fd is valid, and every iovec points into caller-owned mutable slices.
            let n = unsafe { libc::preadv(fd, remaining_iov.as_ptr(), iovcnt, off_t) };
            if n < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(FluxError::Io {
                    op: "preadv",
                    source: err,
                });
            }
            if n == 0 {
                return Err(FluxError::Io {
                    op: "preadv",
                    source: io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        format!(
                            "unexpected EOF in preadv at offset {current_off} ({total_read}/{total} bytes read)"
                        ),
                    ),
                });
            }

            let mut advance = n as usize;
            total_read += advance;
            current_off += advance as u64;
            while advance > 0 && cur_idx < iovecs.len() {
                let seg_len = iovecs[cur_idx].iov_len;
                if advance >= seg_len {
                    advance -= seg_len;
                    cur_idx += 1;
                } else {
                    // SAFETY: advance < seg_len, stays within the same slice allocation.
                    iovecs[cur_idx].iov_base =
                        unsafe { iovecs[cur_idx].iov_base.cast::<u8>().add(advance).cast() };
                    iovecs[cur_idx].iov_len -= advance;
                    advance = 0;
                }
            }
        }
        Ok(total_read)
    }

    /// Position-independent exact write via `pwrite(2)`.
    pub fn pwrite_exact(&self, mut offset: u64, mut buf: &[u8]) -> Result<(), FluxError> {
        let fd = self.file.as_raw_fd();
        while !buf.is_empty() {
            let off_t = libc::off_t::try_from(offset).map_err(|_| FluxError::InvalidArg {
                op: "pwrite_exact",
                detail: format!("offset {offset} exceeds off_t"),
            })?;
            let chunk_len = buf.len().min(MAX_DARWIN_IO_CHUNK);
            // SAFETY: fd is valid and buf[..chunk_len] is a valid readable byte slice.
            let n = unsafe { libc::pwrite(fd, buf.as_ptr().cast(), chunk_len, off_t) };
            if n < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(FluxError::Io {
                    op: "pwrite",
                    source: err,
                });
            }
            if n == 0 {
                return Err(FluxError::Io {
                    op: "pwrite",
                    source: io::Error::new(io::ErrorKind::WriteZero, "pwrite returned 0 bytes"),
                });
            }
            let written = n as usize;
            offset += written as u64;
            buf = &buf[written..];
        }
        Ok(())
    }

    /// Flush file metadata & data to persistent storage (`fsync`).
    pub fn sync_data(&self) -> Result<(), FluxError> {
        self.file.sync_data().map_err(|source| FluxError::Io {
            op: "DirectFile::sync_data",
            source,
        })
    }
}

fn set_fcntl_flag(
    fd: RawFd,
    cmd: libc::c_int,
    arg: libc::c_int,
    op: &'static str,
) -> Result<(), FluxError> {
    // SAFETY: fd is valid and fcntl(fd, F_NOCACHE/F_RDAHEAD, int) takes a single int arg.
    let rc = unsafe { libc::fcntl(fd, cmd, arg) };
    if rc == -1 {
        return Err(FluxError::last_os(op));
    }
    Ok(())
}
