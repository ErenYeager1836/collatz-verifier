//! THE mandatory cross-verification gate.
//!
//! Before the accelerated bit-batched lookup table path can be trusted for
//! *anything* — including the real, reported verification run — it must
//! agree exactly with the naive, obviously-correct reference implementation
//! over a meaningful range. This test is that gate. If it ever fails, no
//! result produced by [`collatz_verifier::sieve`] may be reported as a
//! verified range, full stop.
//!
//! This first version checks the gate directly, one number at a time,
//! against several different table window sizes `k`, without relying on
//! any parallelism (that comes in a later commit, which extends this gate
//! to run efficiently over much larger ranges).

use collatz_verifier::collatz::trace_shortcut;
use collatz_verifier::sieve::Sieve;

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
