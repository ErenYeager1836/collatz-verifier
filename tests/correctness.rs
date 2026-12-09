//! Integration-level correctness tests: the reference implementation
//! against several independently-traceable / widely-published trajectories,
//! plus internal consistency checks that don't depend on trusting any
//! single external source.

use collatz_verifier::collatz::{trace_full, trace_shortcut};

/// The n=27 trajectory is the single most widely cited small example in
/// expositions of the Collatz conjecture: it climbs to a peak of 9232
/// across 111 steps (standard two-case map) before reaching 1. We treat
/// this as the primary literature cross-check.
#[test]
fn n27_peak_and_stopping_time_match_the_literature() {
    let t = trace_full(27);
    assert_eq!(t.peak, 9232);
    assert_eq!(t.stopping_time, 111);
}

/// A handful of small values whose full trajectories are short enough to
/// verify by hand, independent of any external source.
#[test]
fn hand_verifiable_small_trajectories() {
    // 6 -> 3 -> 10 -> 5 -> 16 -> 8 -> 4 -> 2 -> 1 : 8 steps, peak 16
    let t = trace_full(6);
    assert_eq!(t.stopping_time, 8);
    assert_eq!(t.peak, 16);

    // 9 -> 28 -> 14 -> 7 -> 22 -> 11 -> 34 -> 17 -> 52 -> 26 -> 13 -> 40
    //   -> 20 -> 10 -> 5 -> 16 -> 8 -> 4 -> 2 -> 1 : 19 steps, peak 52
    let t = trace_full(9);
    assert_eq!(t.stopping_time, 19);
    assert_eq!(t.peak, 52);
}

/// Every trajectory for n > 1 must strictly pass through at least one
/// smaller number before reaching 1 would be too strong a claim (that's
/// the unproven conjecture itself for an arbitrary n) - but for every
/// small n we test exhaustively here, we can at least assert the
/// mundane structural fact that both tracers actually terminate and that
/// peak is never smaller than n0 itself (n0 counts as part of its own
/// trajectory).
#[test]
fn peak_is_never_below_the_starting_value() {
    for n0 in 1u128..10_000 {
        let t = trace_full(n0);
        assert!(t.peak >= n0, "peak must be >= n0 for n0={n0}");
        let s = trace_shortcut(n0);
        assert!(s.peak >= n0, "shortcut peak must be >= n0 for n0={n0}");
    }
}

/// Every number of the form 2^m reaches 1 in exactly m steps with peak
/// exactly 2^m (the trajectory is strictly decreasing: 2^m -> 2^(m-1) ->
/// ... -> 1), a simple structural fact we can check exhaustively.
#[test]
fn powers_of_two_take_exactly_log2_steps() {
    let mut n: u128 = 1;
    for m in 0..40u64 {
        let t = trace_full(n);
        assert_eq!(t.stopping_time, m, "2^{m} should take exactly {m} steps");
        assert_eq!(
            t.peak, n,
            "2^{m}'s trajectory is monotonically decreasing, so peak == n0"
        );
        n *= 2;
    }
}
