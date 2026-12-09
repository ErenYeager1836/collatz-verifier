//! Checkpointed, resumable verification state.
//!
//! A long verification run persists its progress to a JSON file
//! periodically so it can be killed (crash, timeout, manual interrupt) and
//! resumed later without re-doing already-verified work and without
//! silently skipping a range. The write is atomic (write to a temp file,
//! `fsync`, then `rename` over the real path) so a kill mid-write cannot
//! leave a half-written, corrupt checkpoint — `rename` within the same
//! filesystem is atomic on Linux.

use serde::{Deserialize, Serialize};
use std::fs;
use std::io::Write;
use std::path::Path;

/// The persisted state of a verification run.
///
/// The invariant this type exists to protect: every integer in
/// `[1, next_start)` has been fully verified (by the accelerated engine,
/// itself gated by the cross-verification test) to reach 1. There is no
/// partially-verified gap below `next_start`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Checkpoint {
    /// All integers in `[1, next_start)` are fully verified. The next batch
    /// to run starts at `next_start`.
    pub next_start: u64,
    /// Window size of the lookup table used for this run (recorded so a
    /// resumed run can confirm it is reusing a compatible sieve).
    pub k: u32,
    /// Number of starting values verified per batch.
    pub batch_size: u64,
    /// Running total of numbers verified so far (== next_start - 1, kept
    /// separately as a redundant sanity check).
    pub total_checked: u64,
    /// Cumulative wall-clock seconds spent verifying (across all runs that
    /// contributed to this checkpoint, so throughput can be reported
    /// honestly even across a resumed, multi-session run).
    pub elapsed_seconds: f64,
    /// Highest stopping time (in shortcut-map steps) observed so far.
    ///
    /// No peak/path-record field is tracked here: the accelerated engine
    /// does not claim exact peak tracking (see
    /// [`crate::sieve::SieveResult`]), so a checkpoint for an accelerated
    /// run has nothing honest to report for that statistic.
    pub max_stopping_time_seen: u64,
}

impl Checkpoint {
    pub fn new(k: u32, batch_size: u64) -> Self {
        Checkpoint {
            next_start: 1,
            k,
            batch_size,
            total_checked: 0,
            elapsed_seconds: 0.0,
            max_stopping_time_seen: 0,
        }
    }

    pub fn load(path: &Path) -> std::io::Result<Option<Self>> {
        if !path.exists() {
            return Ok(None);
        }
        let data = fs::read_to_string(path)?;
        let cp: Checkpoint = serde_json::from_str(&data)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        Ok(Some(cp))
    }

    /// Atomically persist this checkpoint to `path`.
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let tmp_path = path.with_extension("json.tmp");
        let data = serde_json::to_string_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        {
            let mut f = fs::File::create(&tmp_path)?;
            f.write_all(data.as_bytes())?;
            f.sync_all()?;
        }
        fs::rename(&tmp_path, path)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn tmp_path(tag: &str) -> std::path::PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "collatz-checkpoint-test-{tag}-{n}-{}.json",
            std::process::id()
        ))
    }

    #[test]
    fn save_then_load_roundtrips_exactly() {
        let path = tmp_path("roundtrip");
        let cp = Checkpoint {
            next_start: 123_456,
            k: 20,
            batch_size: 1_000_000,
            total_checked: 123_455,
            elapsed_seconds: 42.5,
            max_stopping_time_seen: 321,
        };
        cp.save(&path).unwrap();
        let loaded = Checkpoint::load(&path).unwrap().unwrap();
        assert_eq!(loaded, cp);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn load_missing_file_returns_none() {
        let path = tmp_path("missing");
        assert!(Checkpoint::load(&path).unwrap().is_none());
    }

    #[test]
    fn repeated_sequential_saves_are_always_fully_readable() {
        // The realistic scenario this crate relies on: a single driving
        // thread calls save() repeatedly (once per completed batch) while
        // the process could be killed at any point between calls. Atomic
        // rename guarantees that at every point in time, the path either
        // holds the previous complete checkpoint or the new complete one -
        // never a half-written file. We simulate many successive
        // save-then-immediately-load cycles (the point at which a kill
        // would be most likely to race the write) and confirm every single
        // load succeeds and parses as fully valid JSON.
        let path = tmp_path("sequential");
        for i in 0..500u64 {
            let cp = Checkpoint {
                next_start: i,
                k: 16,
                batch_size: 1000,
                total_checked: i.saturating_sub(1),
                // A whole-number value (exactly representable in f64, so a
                // JSON round-trip can never introduce a spurious ULP
                // mismatch unrelated to what this test actually checks).
                elapsed_seconds: i as f64,
                max_stopping_time_seen: i,
            };
            cp.save(&path).unwrap();
            let loaded = Checkpoint::load(&path)
                .unwrap()
                .expect("checkpoint must always be readable");
            assert_eq!(loaded, cp);
        }
        let _ = fs::remove_file(&path);
    }
}
