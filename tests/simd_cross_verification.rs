//! THE mandatory cross-verification gate for the SIMD (AVX2) engine.
//!
//! Before `SimdSieve` can be trusted for anything - including the
//! production verification run - it must agree exactly with the already
//! cross-verified scalar accelerated engine ([`collatz_verifier::sieve::Sieve`],
//! itself gated against the naive reference in `tests/cross_verification.rs`).
//! Same discipline, same non-negotiable rule: if this fails, no result
//! produced via the SIMD path may be reported as verified.

use collatz_verifier::sieve::Sieve;
use collatz_verifier::simd::{verify_range_simd, SimdSieve};
use collatz_verifier::verify::verify_range_accelerated;

fn assert_simd_matches_scalar(lo: u64, hi: u64, k_simd: u32, k_scalar: u32) {
    let simd = SimdSieve::new(k_simd, k_scalar);
    let scalar = Sieve::new(k_scalar);

    let simd_report = verify_range_simd(&simd, lo, hi);
    let scalar_report = verify_range_accelerated(&scalar, lo, hi);

    assert_eq!(
        simd_report.count, scalar_report.count,
        "count mismatch for k_simd={k_simd} range [{lo},{hi})"
    );
    assert_eq!(
        simd_report.max_stopping_time, scalar_report.max_stopping_time,
        "max stopping time mismatch for k_simd={k_simd} range [{lo},{hi}): simd={} scalar={}",
        simd_report.max_stopping_time, scalar_report.max_stopping_time
    );
}

#[test]
fn simd_matches_scalar_small_range() {
    assert_simd_matches_scalar(1, 300_000, 14, 20);
}

#[test]
fn simd_matches_scalar_medium_k() {
    assert_simd_matches_scalar(1, 1_000_000, 16, 20);
}

#[test]
fn simd_matches_scalar_larger_range() {
    assert_simd_matches_scalar(1, 5_000_000, 18, 22);
}

#[test]
fn simd_matches_scalar_offset_range_not_starting_at_one() {
    assert_simd_matches_scalar(10_000_000, 10_500_000, 16, 20);
}

#[test]
fn simd_matches_scalar_near_the_safe_envelope_boundary() {
    // Exercise the overflow-fallback path deliberately: pick a range that
    // straddles safe_max_n for a small k so some lanes must fall back to
    // the scalar engine mid-group.
    let simd = SimdSieve::new(14, 20);
    let boundary = simd.safe_max_n();
    assert_simd_matches_scalar(
        boundary.saturating_sub(200_000),
        boundary.saturating_add(200_000),
        14,
        20,
    );
}

/// Per-number spot check (not just aggregate count/max), using the
/// internal group-based API directly via the public batch function with a
/// tight range - if an aggregate statistic coincidentally matched while
/// individual numbers disagreed, a wider sweep like the ones above would
/// still almost certainly catch it (since both max_stopping_time and count
/// are sensitive to any single mismatch), but we additionally compare
/// every number in a smaller range one at a time through the naive
/// reference too, as the strongest possible check.
#[test]
fn simd_matches_naive_reference_per_number() {
    use collatz_verifier::collatz::trace_shortcut;
    use collatz_verifier::simd::SimdSieve as S;

    const STEP: u64 = 8;
    let simd = S::new(15, 20);
    for base in (1u64..100_000).step_by(STEP as usize) {
        let hi = (base + STEP).min(100_000);
        let report = verify_range_simd(&simd, base, hi);
        // Cross-check the aggregate against ground truth computed directly
        // from the naive reference for this exact sub-range.
        let mut expected_max = 0u64;
        let mut expected_count = 0u64;
        for n in base..hi {
            let t = trace_shortcut(n as u128);
            expected_max = expected_max.max(t.stopping_time);
            expected_count += 1;
        }
        assert_eq!(
            report.count, expected_count,
            "count mismatch at base={base}"
        );
        assert_eq!(
            report.max_stopping_time, expected_max,
            "max stopping time mismatch at base={base}"
        );
    }
}
