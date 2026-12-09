//! THE mandatory cross-verification gate for odd-only residue reduction.
//!
//! Skipping independent verification of even numbers (deriving their
//! stopping time/peak from their already-verified odd ancestor instead) is
//! only trustworthy if the derived statistics exactly match what
//! independently verifying every number - odd and even alike - would
//! report. This test is that gate, run over larger ranges than the
//! in-module unit tests in `src/odd_sieve.rs` (which check the same thing
//! at a smaller scale, closer to the math itself).

use collatz_verifier::odd_sieve::{verify_range_accelerated_odd_only, verify_range_naive_odd_only};
use collatz_verifier::sieve::Sieve;
use collatz_verifier::verify::{verify_range_accelerated, verify_range_naive};

#[test]
fn odd_only_naive_matches_full_naive_over_a_meaningful_range() {
    let lo = 1u64;
    let hi = 2_000_000u64;
    let full = verify_range_naive(lo, hi);
    let reduced = verify_range_naive_odd_only(lo, hi);
    assert_eq!(reduced.count, full.count);
    assert_eq!(reduced.max_stopping_time, full.max_stopping_time);
}

#[test]
fn odd_only_accelerated_matches_full_accelerated_over_a_meaningful_range() {
    let sieve = Sieve::new(20);
    let lo = 1u64;
    let hi = 2_000_000u64;
    let full = verify_range_accelerated(&sieve, lo, hi);
    let (count, max_stop) = verify_range_accelerated_odd_only(&sieve, lo, hi);
    assert_eq!(count, full.count);
    assert_eq!(max_stop, full.max_stopping_time);
}

#[test]
fn odd_only_agrees_across_several_offset_windows() {
    // Several non-trivial offsets, including windows whose low end lands
    // on an even number with a large number of trailing zero bits (forces
    // many ancestors to resolve from outside the window).
    let sieve = Sieve::new(18);
    for (lo, hi) in [
        (1u64, 500_000u64),
        (500_000, 1_000_000),
        (1_048_576, 1_148_576), // 2^20, highly divisible by 2
        (999_936, 1_000_064),   // straddles a power-of-two boundary
    ] {
        let full_naive = verify_range_naive(lo, hi);
        let reduced_naive = verify_range_naive_odd_only(lo, hi);
        assert_eq!(
            reduced_naive.count, full_naive.count,
            "naive count mismatch [{lo},{hi})"
        );
        assert_eq!(
            reduced_naive.max_stopping_time, full_naive.max_stopping_time,
            "naive max stopping time mismatch [{lo},{hi})"
        );

        let full_accel = verify_range_accelerated(&sieve, lo, hi);
        let (count, max_stop) = verify_range_accelerated_odd_only(&sieve, lo, hi);
        assert_eq!(
            count, full_accel.count,
            "accelerated count mismatch [{lo},{hi})"
        );
        assert_eq!(
            max_stop, full_accel.max_stopping_time,
            "accelerated max stopping time mismatch [{lo},{hi})"
        );
    }
}
