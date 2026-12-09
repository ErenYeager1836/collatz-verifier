//! Parallel, checkpointed range verification.
//!
//! Every starting number's Collatz trajectory is independent of every other
//! one, so verifying a range embarrassingly parallelizes: we use
//! [`rayon`] to spread each batch across all available CPU cores. This is
//! the "primary, always-available" parallel path (as opposed to a GPU
//! path, which this crate does not ship — see the README for why).

use crate::checkpoint::Checkpoint;
use crate::collatz::trace_shortcut;
use crate::sieve::Sieve;
use rayon::prelude::*;
use std::path::Path;
use std::time::{Duration, Instant};

/// Summary of verifying one contiguous batch of starting values.
///
/// Scoped to exactly what this crate claims to verify: every number in the
/// batch reached 1 (`count` numbers checked, none panicked — a panic would
/// unwind out of the batch and prevent a `BatchReport` ever being
/// constructed) and the highest stopping time observed. No peak/path-record
/// field is reported here — see [`crate::sieve::SieveResult`] for why the
/// accelerated engine does not claim exact peak tracking.
#[derive(Debug, Clone, Copy)]
pub struct BatchReport {
    pub count: u64,
    pub max_stopping_time: u64,
}

/// Verify the half-open range `[lo, hi)` with the accelerated sieve, in
/// parallel across all available cores.
///
/// # Panics
/// Propagates any panic from [`Sieve::verify_one`] (overflow, or an
/// internal invariant violation) — on purpose: a batch that cannot be
/// verified must never be silently reported as verified.
pub fn verify_range_accelerated(sieve: &Sieve, lo: u64, hi: u64) -> BatchReport {
    let (max_stopping_time, count) = (lo..hi)
        .into_par_iter()
        .map(|n| {
            let r = sieve.verify_one(n as u128);
            (r.stopping_time, 1u64)
        })
        .reduce(|| (0u64, 0u64), |a, b| (a.0.max(b.0), a.1 + b.1));
    BatchReport {
        count,
        max_stopping_time,
    }
}

/// Verify the same range with the naive reference implementation (no
/// lookup table), still parallelized with rayon so it's fast enough to be
/// usable as a genuine cross-check over a meaningful range. This is the
/// "ground truth" the accelerated path is checked against — see
/// `tests/cross_verification.rs`.
pub fn verify_range_naive(lo: u64, hi: u64) -> BatchReport {
    let (max_stopping_time, count) = (lo..hi)
        .into_par_iter()
        .map(|n| {
            let t = trace_shortcut(n as u128);
            (t.stopping_time, 1u64)
        })
        .reduce(|| (0u64, 0u64), |a, b| (a.0.max(b.0), a.1 + b.1));
    BatchReport {
        count,
        max_stopping_time,
    }
}

/// Outcome of a (possibly time-bounded) checkpointed verification run.
#[derive(Debug, Clone, Copy)]
pub struct RunOutcome {
    pub checkpoint: Checkpoint,
    /// true if the run stopped because the time budget elapsed (there is
    /// more work left to do); false if it completed `target_hi` or was
    /// otherwise told to stop.
    pub stopped_on_time_budget: bool,
}

/// Run (or resume) a checkpointed verification of `[1, target_hi)`,
/// processing `checkpoint.batch_size`-sized batches with the accelerated
/// sieve, saving the checkpoint to `checkpoint_path` after every batch, and
/// stopping once `time_budget` of *this invocation's* wall-clock time has
/// elapsed (so a long verification can be safely bounded to a session, then
/// resumed later with another invocation).
///
/// Starting state is loaded from `checkpoint_path` if it exists and matches
/// `k`/`batch_size`; otherwise a fresh checkpoint is created. This is the
/// core of "kill mid-run and resume without gaps or double-counting":
/// since every batch is only ever marked done (via `next_start` advancing
/// and an atomic save) *after* it has been fully, successfully verified,
/// a kill at any point leaves `next_start` at the start of some
/// not-yet-completed batch, which is simply re-verified (never skipped,
/// never double-counted beyond harmlessly re-checking a batch that may have
/// partially finished in memory but was never persisted as done).
pub fn run_verification(
    sieve: &Sieve,
    checkpoint_path: &Path,
    k: u32,
    batch_size: u64,
    target_hi: u64,
    time_budget: Duration,
    on_batch: impl FnMut(&Checkpoint, &BatchReport),
) -> std::io::Result<RunOutcome> {
    run_verification_with(
        checkpoint_path,
        k,
        batch_size,
        target_hi,
        time_budget,
        |lo, hi| verify_range_accelerated(sieve, lo, hi),
        on_batch,
    )
}

/// Generalized version of [`run_verification`]: identical checkpoint/
/// resume machinery, but parameterized over *any* batch-verifying
/// function, so the same proven-correct resume logic is shared by every
/// engine (scalar accelerated, SIMD, ...) instead of being duplicated per
/// engine. `k` is only used as part of the checkpoint's identity (to
/// refuse resuming under mismatched parameters); it does not have to
/// literally be the lookup table's window size if `verify_batch` uses a
/// different engine's own notion of `k` - callers should pass whatever
/// value uniquely identifies the engine configuration in use.
pub fn run_verification_with(
    checkpoint_path: &Path,
    k: u32,
    batch_size: u64,
    target_hi: u64,
    time_budget: Duration,
    mut verify_batch: impl FnMut(u64, u64) -> BatchReport,
    mut on_batch: impl FnMut(&Checkpoint, &BatchReport),
) -> std::io::Result<RunOutcome> {
    let mut checkpoint = match Checkpoint::load(checkpoint_path)? {
        Some(cp) if cp.k == k && cp.batch_size == batch_size => cp,
        Some(_) => {
            // A checkpoint exists but for a different (k, batch_size); we
            // refuse to silently reinterpret it under new parameters.
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "existing checkpoint has a different k/batch_size than requested; refusing to resume under different parameters",
            ));
        }
        None => Checkpoint::new(k, batch_size),
    };

    let run_start = Instant::now();
    let mut stopped_on_time_budget = false;

    while checkpoint.next_start < target_hi {
        if run_start.elapsed() >= time_budget {
            stopped_on_time_budget = true;
            break;
        }
        let lo = checkpoint.next_start;
        let hi = (lo + batch_size).min(target_hi);

        let batch_start = Instant::now();
        let report = verify_batch(lo, hi);
        let batch_elapsed = batch_start.elapsed().as_secs_f64();

        // Only after the batch has fully, successfully completed (no
        // panic occurred above - a panic would unwind past this point and
        // never reach the checkpoint update) do we advance and persist.
        checkpoint.next_start = hi;
        checkpoint.total_checked += report.count;
        checkpoint.elapsed_seconds += batch_elapsed;
        checkpoint.max_stopping_time_seen = checkpoint
            .max_stopping_time_seen
            .max(report.max_stopping_time);
        checkpoint.save(checkpoint_path)?;

        on_batch(&checkpoint, &report);
    }

    Ok(RunOutcome {
        checkpoint,
        stopped_on_time_budget,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn tmp_path(tag: &str) -> std::path::PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "collatz-verify-test-{tag}-{n}-{}.json",
            std::process::id()
        ))
    }

    #[test]
    fn accelerated_and_naive_agree_on_small_range() {
        let sieve = Sieve::new(14);
        let a = verify_range_accelerated(&sieve, 1, 20_000);
        let b = verify_range_naive(1, 20_000);
        assert_eq!(a.count, b.count);
        assert_eq!(a.max_stopping_time, b.max_stopping_time);
    }

    #[test]
    fn resume_after_simulated_kill_covers_every_number_exactly_once() {
        // Run #1: a tiny time budget that only lets a couple of batches
        // complete, simulating being killed mid-run.
        let path = tmp_path("resume");
        let sieve = Sieve::new(12);
        let k = 12;
        let batch_size = 1000;
        let target = 10_000;

        let outcome1 = run_verification(
            &sieve,
            &path,
            k,
            batch_size,
            target,
            Duration::from_millis(1), // force it to stop after at most one batch
            |_, _| {},
        )
        .unwrap();
        assert!(
            outcome1.checkpoint.next_start < target,
            "test setup assumption: run #1 should not finish"
        );
        let resumed_from = outcome1.checkpoint.next_start;
        // Batches start at 1 (not 0 - Collatz is only defined for positive
        // integers), so a valid "stopped exactly on a batch boundary" state
        // is next_start == 1 + m*batch_size for some m >= 0 completed
        // batches (m=0 meaning the time budget expired before even the
        // first batch finished, which is a legitimate outcome of a 1ms
        // budget).
        assert_eq!(
            (resumed_from - 1) % batch_size,
            0,
            "must stop on a batch boundary, never mid-batch"
        );

        // Run #2: resume to completion with a generous budget.
        let outcome2 = run_verification(
            &sieve,
            &path,
            k,
            batch_size,
            target,
            Duration::from_secs(60),
            |_, _| {},
        )
        .unwrap();
        assert_eq!(
            outcome2.checkpoint.next_start, target,
            "resumed run must reach the target"
        );
        assert!(!outcome2.stopped_on_time_budget);

        // Cross-check: total_checked must equal exactly target-1 (every
        // number in [1, target) counted exactly once across both runs,
        // combined - no gap, no double count), and the combined max
        // stopping-time must equal what a single uninterrupted from-scratch
        // run over the whole range finds.
        assert_eq!(outcome2.checkpoint.total_checked, target - 1);

        let direct = verify_range_accelerated(&sieve, 1, target);
        assert_eq!(
            outcome2.checkpoint.max_stopping_time_seen,
            direct.max_stopping_time
        );

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn resuming_with_mismatched_params_is_rejected_not_silently_reinterpreted() {
        let path = tmp_path("mismatch");
        let sieve12 = Sieve::new(12);
        run_verification(
            &sieve12,
            &path,
            12,
            1000,
            2000,
            Duration::from_secs(10),
            |_, _| {},
        )
        .unwrap();

        let sieve14 = Sieve::new(14);
        let result = run_verification(
            &sieve14,
            &path,
            14,
            1000,
            2000,
            Duration::from_secs(10),
            |_, _| {},
        );
        assert!(
            result.is_err(),
            "resuming under a different k must be rejected, not silently accepted"
        );

        let _ = std::fs::remove_file(&path);
    }
}
