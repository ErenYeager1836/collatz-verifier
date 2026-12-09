//! THE mandatory cross-verification gate.
//!
//! Before the accelerated bit-batched lookup table path can be trusted for
//! *anything* — including the real, reported verification run — it must
//! agree exactly with the naive, obviously-correct reference implementation
//! over a meaningful range. This test is that gate. If it ever fails, no
//! result produced by [`collatz_verifier::sieve`] may be reported as a
//! verified range, full stop.
//!
//! Checks the gate two ways: directly, one number at a time (useful for
//! pinpointing exactly which `n` disagrees, if anything ever does), and via
//! the rayon-parallelized batch path in `src/verify.rs` (fast enough to
//! cover much larger ranges in the same CI time budget).

use collatz_verifier::collatz::trace_shortcut;
use collatz_verifier::sieve::Sieve;
use collatz_verifier::verify::{verify_range_accelerated, verify_range_naive};

fn assert_per_number_agreement(lo: u128, hi: u128, k: u32) {
    let sieve = Sieve::new(k);
    for n in lo..hi {
        let naive = trace_shortcut(n);
        let accel = sieve.verify_one(n);
        assert_eq!(
            naive.stopping_time, accel.stopping_time,
            "stopping time mismatch at n={n} (k={k}): naive={} accel={}",
            naive.stopping_time, accel.stopping_time
        );
    }
}

#[test]
fn cross_check_small_k_full_residue_coverage() {
    // k=8 means only 256 residues; a range of a few hundred thousand
    // exercises every residue many times over, across many sequential
    // table jumps per number (most numbers here need several k=8 jumps to
    // converge).
    assert_per_number_agreement(1, 300_000, 8);
}

#[test]
fn cross_check_medium_k() {
    assert_per_number_agreement(1, 200_000, 16);
}

#[test]
fn cross_check_offset_range_not_starting_at_one() {
    // Also check a range that does not start at 1, to make sure nothing
    // implicitly assumes lo==1.
    assert_per_number_agreement(1_000_000, 1_050_000, 18);
}

fn assert_batch_ranges_agree(lo: u64, hi: u64, k: u32) {
    let sieve = Sieve::new(k);
    let naive = verify_range_naive(lo, hi);
    let accel = verify_range_accelerated(&sieve, lo, hi);
    assert_eq!(
        naive.count, accel.count,
        "count mismatch for k={k} range [{lo},{hi})"
    );
    assert_eq!(
        naive.max_stopping_time, accel.max_stopping_time,
        "max stopping time mismatch for k={k} range [{lo},{hi}): naive={} accel={}",
        naive.max_stopping_time, accel.max_stopping_time
    );
}

/// Now that rayon-parallelized batch verification exists, re-run the gate
/// over a much larger, CI-appropriate range than the per-number checks
/// above could practically cover.
#[test]
fn cross_check_larger_range_via_parallel_batches() {
    assert_batch_ranges_agree(1, 2_000_000, 20);
}

#[test]
fn cross_check_parallel_offset_range() {
    assert_batch_ranges_agree(10_000_000, 10_300_000, 18);
}
