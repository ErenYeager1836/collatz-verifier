//! Parallel range verification.
//!
//! Every starting number's Collatz trajectory is independent of every other
//! one, so verifying a range embarrassingly parallelizes: we use
//! [`rayon`] to spread each batch across all available CPU cores. This is
//! the "primary, always-available" parallel path (as opposed to a GPU
//! path, which this crate does not ship — see the README for why).

use crate::collatz::trace_shortcut;
use crate::sieve::Sieve;
use rayon::prelude::*;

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accelerated_and_naive_agree_on_small_range() {
        let sieve = Sieve::new(14);
        let a = verify_range_accelerated(&sieve, 1, 20_000);
        let b = verify_range_naive(1, 20_000);
        assert_eq!(a.count, b.count);
        assert_eq!(a.max_stopping_time, b.max_stopping_time);
    }
}
