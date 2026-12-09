//! Reference (obviously-correct, no cleverness) Collatz implementation.
//!
//! This module is the correctness baseline that every accelerated code path
//! (see [`crate::sieve`]) is cross-checked against. It deliberately favors
//! clarity and explicit, checked arithmetic over speed.
//!
//! ## The two maps
//!
//! The *standard* (textbook) Collatz map is:
//!
//! ```text
//! f(n) = n / 2        if n is even
//! f(n) = 3n + 1        if n is odd
//! ```
//!
//! The *shortcut* map combines an odd step with the even step that always
//! immediately follows it (3n+1 is always even when n is odd), into one step:
//!
//! ```text
//! g(n) = n / 2            if n is even
//! g(n) = (3n + 1) / 2      if n is odd
//! ```
//!
//! This is **not** an approximation: `(3n+1)/2` is exact integer division
//! because `3n+1` is guaranteed even whenever `n` is odd (odd*3 is odd, +1
//! makes it even). The shortcut map simply skips redundant bookkeeping of a
//! step whose outcome is forced. We implement both:
//!
//! - [`trace_full`] uses the standard two-case map and reports step counts
//!   and peaks in the units used by the published literature (e.g. OEIS
//!   A006577 "total stopping time", and the well-known n=27 trajectory).
//!   This is what the unit tests check against known published values.
//! - [`trace_shortcut`] uses the shortcut map and is the reference
//!   implementation that the accelerated lookup-table engine
//!   ([`crate::sieve`]) is cross-verified against, since the lookup table
//!   is built on top of the shortcut map's arithmetic identity.

/// Result of tracing a full trajectory with the standard two-case map.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FullTrace {
    /// Number of applications of the standard map needed to first reach 1.
    pub stopping_time: u64,
    /// The maximum value attained at any point in the trajectory (including n0).
    pub peak: u128,
}

/// Result of tracing a full trajectory with the shortcut map.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShortTrace {
    /// Number of applications of the shortcut map needed to first reach 1.
    pub stopping_time: u64,
    /// The maximum value attained at any point in the trajectory (including n0).
    pub peak: u128,
}

/// An error produced when a Collatz step would overflow the representable
/// range (see the overflow-safety discussion in the README). We never
/// silently wrap: every step is computed with checked arithmetic, and
/// overflow is reported explicitly so a caller can decide how to react
/// (e.g. abort verification of that range rather than report a false
/// result).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Overflow;

/// One application of the standard two-case Collatz map, `n > 1`.
///
/// Returns `Err(Overflow)` if `3n + 1` would overflow `u128` instead of
/// silently wrapping. At realistic verification ranges (far below 2^100)
/// this never triggers; the check exists purely so overflow is a loud,
/// explicit failure rather than a silent wraparound that could corrupt a
/// "verified" result.
#[inline]
pub fn step_full(n: u128) -> Result<u128, Overflow> {
    debug_assert!(n > 0);
    if n.is_multiple_of(2) {
        Ok(n / 2)
    } else {
        n.checked_mul(3)
            .and_then(|v| v.checked_add(1))
            .ok_or(Overflow)
    }
}

/// One application of the shortcut map, `n > 1`.
///
/// For odd `n`, computes `(3n+1)/2` directly via checked arithmetic (never
/// silently wraps on overflow). For even `n`, computes `n/2`.
#[inline]
pub fn step_shortcut(n: u128) -> Result<u128, Overflow> {
    debug_assert!(n > 0);
    if n.is_multiple_of(2) {
        Ok(n / 2)
    } else {
        n.checked_mul(3)
            .and_then(|v| v.checked_add(1))
            .map(|v| v / 2)
            .ok_or(Overflow)
    }
}

/// A safety cap on iteration count, used purely to turn "this would loop
/// forever" (which would indicate either an overflow bug or, hypothetically,
/// a genuine counterexample to the conjecture) into a loud panic instead of
/// an infinite hang. It is set far above any stopping time ever observed in
/// the literature for any verified range.
const MAX_STEPS: u64 = 10_000_000;

/// Trace a full trajectory using the standard two-case map until it first
/// reaches 1, recording the stopping time and peak value.
///
/// # Panics
/// Panics if a step overflows `u128`, or if more than [`MAX_STEPS`] steps
/// elapse without reaching 1 (both would indicate a serious bug or an
/// actual disproof of the conjecture at a scale where results must not be
/// silently swallowed).
pub fn trace_full(n0: u128) -> FullTrace {
    assert!(n0 >= 1, "Collatz is only defined for positive integers");
    let mut n = n0;
    let mut peak = n0;
    let mut steps: u64 = 0;
    while n != 1 {
        n = step_full(n).expect("overflow during trace_full: see Overflow docs");
        if n > peak {
            peak = n;
        }
        steps += 1;
        assert!(
            steps <= MAX_STEPS,
            "n0={n0} did not reach 1 within {MAX_STEPS} steps; this would be an extraordinary result"
        );
    }
    FullTrace {
        stopping_time: steps,
        peak,
    }
}

/// Trace a full trajectory using the shortcut map until it first reaches 1.
///
/// # Panics
/// Same panic conditions as [`trace_full`].
pub fn trace_shortcut(n0: u128) -> ShortTrace {
    assert!(n0 >= 1, "Collatz is only defined for positive integers");
    let mut n = n0;
    let mut peak = n0;
    let mut steps: u64 = 0;
    while n != 1 {
        n = step_shortcut(n).expect("overflow during trace_shortcut: see Overflow docs");
        if n > peak {
            peak = n;
        }
        steps += 1;
        assert!(
            steps <= MAX_STEPS,
            "n0={n0} did not reach 1 within {MAX_STEPS} steps; this would be an extraordinary result"
        );
    }
    ShortTrace {
        stopping_time: steps,
        peak,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // --- Known published trajectories (correctness baseline) ---
    //
    // n=27 is the canonical textbook example (e.g. cited on the Wikipedia
    // "Collatz conjecture" article and in countless expositions of the
    // problem): the trajectory climbs to a peak of 9232 before descending
    // to 1, in 111 steps of the standard two-case map. This is one of the
    // most widely cross-checked small examples in the literature, which is
    // exactly why we anchor our reference implementation against it.
    #[test]
    fn n27_matches_published_trajectory() {
        let t = trace_full(27);
        assert_eq!(
            t.peak, 9232,
            "27's trajectory peak is a widely documented value"
        );
        assert_eq!(
            t.stopping_time, 111,
            "27's total stopping time is a widely documented value"
        );
    }

    // Trivial cases, directly checkable by hand.
    #[test]
    fn n1_is_already_at_the_fixed_point() {
        let t = trace_full(1);
        assert_eq!(t.stopping_time, 0);
        assert_eq!(t.peak, 1);
    }

    #[test]
    fn n2_takes_one_step() {
        let t = trace_full(2);
        assert_eq!(t.stopping_time, 1);
        assert_eq!(t.peak, 2);
    }

    #[test]
    fn n4_takes_two_steps() {
        // 4 -> 2 -> 1
        let t = trace_full(4);
        assert_eq!(t.stopping_time, 2);
        assert_eq!(t.peak, 4);
    }

    // Hand-traceable: 3 -> 10 -> 5 -> 16 -> 8 -> 4 -> 2 -> 1 (7 steps, peak 16)
    #[test]
    fn n3_hand_traced() {
        let t = trace_full(3);
        assert_eq!(t.stopping_time, 7);
        assert_eq!(t.peak, 16);
    }

    // Hand-traceable: 7 -> 22 -> 11 -> 34 -> 17 -> 52 -> 26 -> 13 -> 40 -> 20
    //              -> 10 -> 5 -> 16 -> 8 -> 4 -> 2 -> 1 (16 steps, peak 52)
    #[test]
    fn n7_hand_traced() {
        let t = trace_full(7);
        assert_eq!(t.stopping_time, 16);
        assert_eq!(t.peak, 52);
    }

    // --- Internal consistency between the two maps ---
    //
    // Every odd step of the standard map is immediately followed by an even
    // step (since 3n+1 is even for odd n), so the shortcut's stopping time
    // must equal (standard stopping time) minus (number of odd steps in the
    // standard trajectory), since each shortcut step collapses one
    // odd-then-even pair into one step, while each lone even step stays a
    // single step in both. We check this derived invariant directly rather
    // than asserting a specific shortcut stopping time by hand.
    //
    // Peak is deliberately NOT asserted equal between the two maps: the
    // shortcut map computes `(3n+1)/2` directly for odd n, so it never
    // materializes the intermediate `3n+1` value the standard map visits as
    // its own separate step - that intermediate value can itself be the
    // trajectory's peak (e.g. n0=3: standard map visits ...,5,16,8,... with
    // peak 16, while the shortcut map goes straight from 5 to 8, so its
    // peak is only 8). This is an intrinsic property of the shortcut map,
    // not a bug - we instead assert the one direction that must always
    // hold: the shortcut map's peak can never exceed the standard map's.
    #[test]
    fn shortcut_stopping_time_consistent_with_full_for_small_n() {
        for n0 in 1u128..2000 {
            let full = trace_full(n0);
            let short = trace_shortcut(n0);
            assert!(
                short.peak <= full.peak,
                "shortcut peak must never exceed the full map's peak for n0={n0}: short={} full={}",
                short.peak,
                full.peak
            );

            // Recompute the number of odd steps taken under the full map,
            // independently, to check the derived step-count relationship.
            let mut n = n0;
            let mut odd_steps = 0u64;
            let mut full_steps = 0u64;
            while n != 1 {
                if n % 2 == 1 {
                    odd_steps += 1;
                }
                n = step_full(n).unwrap();
                full_steps += 1;
            }
            assert_eq!(full_steps, full.stopping_time);
            assert_eq!(
                short.stopping_time,
                full.stopping_time - odd_steps,
                "shortcut step count must equal full step count minus odd steps for n0={n0}"
            );
        }
    }

    #[test]
    #[should_panic(expected = "overflow")]
    fn step_full_overflow_panics_loudly_rather_than_wrapping() {
        // The largest odd u128 value: 3*n+1 overflows. step_full must
        // report Overflow (checked arithmetic), not silently wrap; we
        // confirm here that unwrapping that Err panics with our message
        // rather than producing a bogus wrapped value.
        step_full(u128::MAX).expect("overflow during step_full");
    }
}
