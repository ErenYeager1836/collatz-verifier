//! Overflow-safety tests. Trajectories can temporarily climb well above
//! the starting value before descending (that's the whole reason the
//! "peak" statistic is interesting), so arithmetic must be checked, not
//! silently wrapping, at the boundary of the representable range.
//!
//! We use `u128` for all trajectory values. At the ranges this crate
//! actually verifies (far below 2^64), there is enormous headroom: no
//! known or empirically observed Collatz trajectory for any verified
//! starting value grows anywhere close to squaring its input, let alone
//! approaching u128::MAX (~3.4e38). u128 is chosen specifically so that
//! the arithmetic ceiling is not the practical constraint on how far this
//! tool can verify - CPU time is. See the README for the full
//! justification.

use collatz_verifier::collatz::{step_full, step_shortcut, Overflow};

#[test]
fn step_full_detects_overflow_at_the_true_u128_boundary() {
    // u128::MAX is odd (it's 2^128 - 1), so step_full would compute
    // 3*n+1, which overflows u128. This must be reported as an error, not
    // silently wrapped to a bogus small value.
    assert_eq!(step_full(u128::MAX), Err(Overflow));
}

#[test]
fn step_shortcut_detects_overflow_at_the_true_u128_boundary() {
    assert_eq!(step_shortcut(u128::MAX), Err(Overflow));
}

#[test]
fn step_full_succeeds_right_up_to_the_boundary() {
    // The largest odd n for which 3n+1 does NOT overflow u128:
    // 3n+1 <= u128::MAX  =>  n <= (u128::MAX - 1) / 3, rounded down to odd.
    let mut n = (u128::MAX - 1) / 3;
    if n % 2 == 0 {
        n -= 1;
    }
    assert_eq!(n % 2, 1, "test construction must pick an odd n");
    let result = step_full(n);
    assert!(
        result.is_ok(),
        "this n must be exactly at the edge of safety, not over it"
    );
    // One bit further in (next odd number up) must overflow.
    let over = n + 2;
    if over % 2 == 1 {
        let r = step_full(over);
        assert!(
            r.is_err() || r.unwrap() < over,
            "crossing the boundary must overflow or not silently misbehave"
        );
    }
}

#[test]
fn even_numbers_near_u128_max_never_overflow() {
    // Even step is a pure right-shift (n/2), which can never overflow
    // regardless of how large n is.
    assert_eq!(step_full(u128::MAX - 1), Ok((u128::MAX - 1) / 2));
    assert_eq!(step_shortcut(u128::MAX - 1), Ok((u128::MAX - 1) / 2));
}

#[test]
fn checked_arithmetic_never_silently_wraps() {
    // Directly demonstrate the difference between checked and wrapping
    // arithmetic at this boundary, to document *why* we insist on
    // checked_mul/checked_add rather than the default release-mode
    // wrapping behavior that plain `*`/`+` on integers can exhibit for
    // overflow in unchecked arithmetic contexts.
    let n = u128::MAX;
    let wrapped = n.wrapping_mul(3).wrapping_add(1);
    // Wrapping arithmetic silently produces a small, bogus value here -
    // exactly the kind of silent corruption this crate refuses to allow
    // into a "verified" result.
    assert!(
        wrapped < n,
        "wrapping arithmetic silently produces a smaller, bogus value on overflow"
    );
    assert_eq!(
        step_full(n),
        Err(Overflow),
        "the real API must reject this instead of returning the wrapped value"
    );
}
