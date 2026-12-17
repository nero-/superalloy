//! `superalloy-flux`: macOS POSIX/Darwin host OS primitives.
//!
//! Provides 16 KiB-aligned `mmap` with clean page-cache release, `fcntl(F_NOCACHE)`
//! direct I/O (`pread`/`preadv`/`pwrite`), advisory `flock`, `mlock`, P-core QoS thread
//! pinning, and `sysctl` / Mach RSS probing.

pub mod direct_io;
pub mod error;
pub mod lock;
pub mod mlock;
pub mod mmap;
pub mod qos;
pub mod sysinfo;

pub use direct_io::DirectFile;
pub use error::FluxError;
pub use lock::{FlockGuard, FlockMode};
pub use mlock::{mlock_raw, munlock_raw, MlockGuard};
pub use mmap::{
    align_up, munmap_raw, system_page_size, verify_arm64_page_size, MappedRegion, PAGE_SIZE_BYTES,
};
pub use qos::{
    current_thread_qos, pin_current_thread_pcore, raise_nofile_limit, set_current_thread_qos,
    ThreadQosClass,
};
pub use sysinfo::{process_rss_bytes, sysctl_string, sysctl_u32, sysctl_u64, HostInfo};

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_path(tag: &str) -> PathBuf {
        let id = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "superalloy_flux_test_{}_{}_{}.bin",
            std::process::id(),
            tag,
            id
        ))
    }

    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    #[test]
    fn verifies_16k_page_size() {
        let sz = verify_arm64_page_size().expect("Apple Silicon must have 16 KiB pages");
        assert_eq!(sz, PAGE_SIZE_BYTES);
    }

    #[test]
    fn probes_host_info_and_rss() {
        let info = HostInfo::probe().expect("HostInfo::probe failed");
        assert!(info.physical_memory_bytes >= 8 * 1024 * 1024 * 1024);
        assert_eq!(info.page_size_bytes, PAGE_SIZE_BYTES);
        assert!(info.cpu_logical_cores >= 1);
        assert!(!info.macos_build.is_empty());
        let rss = process_rss_bytes().expect("process_rss_bytes failed");
        assert!(rss > 0);
    }

    #[test]
    fn pins_pcore_qos() {
        pin_current_thread_pcore().expect("pin_current_thread_pcore failed");
        let (class, prio) = current_thread_qos().expect("current_thread_qos failed");
        assert_eq!(class, ThreadQosClass::UserInteractive);
        assert_eq!(prio, 0);
    }

    #[test]
    fn direct_io_pread_preadv_and_mmap_release() {
        let path = temp_path("direct_mmap");
        let _guard = Cleanup(path.clone());

        let total = 4 * PAGE_SIZE_BYTES;
        let payload: Vec<u8> = (0..total).map(|i| ((i * 131 + 17) & 0xFF) as u8).collect();

        {
            let df = DirectFile::create_readwrite(&path).expect("create_readwrite");
            assert!(df.is_nocache());
            df.pwrite_exact(0, &payload).expect("pwrite_exact");
            df.sync_data().expect("sync_data");
            assert_eq!(df.len().expect("len"), total as u64);

            // Verify pread_exact
            let mut single = vec![0u8; PAGE_SIZE_BYTES];
            df.pread_exact(PAGE_SIZE_BYTES as u64, &mut single)
                .expect("pread_exact");
            assert_eq!(single, payload[PAGE_SIZE_BYTES..2 * PAGE_SIZE_BYTES]);

            // Verify preadv_exact across 3 buffers
            let mut b0 = vec![0u8; 4096];
            let mut b1 = vec![0u8; 8192];
            let mut b2 = vec![0u8; 4096];
            let mut slices: [&mut [u8]; 3] = [&mut b0, &mut b1, &mut b2];
            let n = df
                .preadv_exact((2 * PAGE_SIZE_BYTES) as u64, &mut slices)
                .expect("preadv_exact");
            assert_eq!(n, PAGE_SIZE_BYTES);
            let mut joined = Vec::with_capacity(PAGE_SIZE_BYTES);
            joined.extend_from_slice(&b0);
            joined.extend_from_slice(&b1);
            joined.extend_from_slice(&b2);
            assert_eq!(joined, payload[2 * PAGE_SIZE_BYTES..3 * PAGE_SIZE_BYTES]);
        }

        // Verify 16 KiB-aligned mmap + release_page_cache
        let df_ro = DirectFile::open_readonly(&path).expect("open_readonly");
        let mapped =
            MappedRegion::map_file_readonly(df_ro.as_file(), 0, total).expect("map_file_readonly");
        assert_eq!((mapped.as_ptr() as usize) % PAGE_SIZE_BYTES, 0);
        assert_eq!(mapped.len(), total);
        assert_eq!(mapped.as_slice(), payload.as_slice());
        mapped.advise_sequential().expect("advise_sequential");
        mapped.release_page_cache().expect("release_page_cache");

        // Unaligned requests must fail cleanly
        assert!(MappedRegion::map_file_readonly(df_ro.as_file(), 4096, PAGE_SIZE_BYTES).is_err());
        assert!(MappedRegion::map_file_readonly(df_ro.as_file(), 0, 4096).is_err());
    }

    #[test]
    fn flock_mutual_exclusion() {
        let path = temp_path("flock");
        let _guard = Cleanup(path.clone());

        let f1 = DirectFile::create_readwrite(&path).expect("create");
        let f2 = DirectFile::open_readwrite(&path).expect("open");

        let g1 = FlockGuard::try_lock(f1.as_file(), FlockMode::Exclusive)
            .expect("try_lock 1")
            .expect("lock 1 should succeed");
        let g2 = FlockGuard::try_lock(f2.as_file(), FlockMode::Exclusive).expect("try_lock 2");
        assert!(g2.is_none(), "second exclusive lock on separate fd must block");
        drop(g1);

        let g3 = FlockGuard::try_lock(f2.as_file(), FlockMode::Exclusive)
            .expect("try_lock 3")
            .expect("lock 3 should succeed after g1 dropped");
        assert_eq!(g3.mode(), FlockMode::Exclusive);
    }

    #[test]
    fn mlock_anonymous_region() {
        let mut region = MappedRegion::map_anonymous(2 * PAGE_SIZE_BYTES).expect("map_anonymous");
        region.as_mut_slice().expect("writable").fill(0x5A);
        let locked = MlockGuard::new(&region).expect("MlockGuard::new");
        assert_eq!(locked.len(), 2 * PAGE_SIZE_BYTES);
        drop(locked);
    }
}
