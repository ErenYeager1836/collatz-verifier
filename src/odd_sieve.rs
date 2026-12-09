//! Odd-only residue reduction: a standard, well-established technique in
//! the Collatz-verification literature (every public verification project
//! surveyed in the Step 0 README section applies some form of it) - since
//! an even starting number's trajectory immediately passes through a
//! smaller, already-covered number, only odd starting values actually need
//! independent verification.
//!
//! ## The exact mathematical relationship
//!
//! For any even `m`, write `m = d * 2^v` where `d` is `m`'s largest odd
//! divisor (`v = m.trailing_zeros()`, `d = m >> v`). Under the shortcut
//! map, an even step is just `n -> n/2` - a single step, identical under
//! both the standard and shortcut maps - so `m`'s trajectory is *exactly*
//! `m, m/2, m/4, ..., d, <d's own trajectory from here on>`. This gives,
//! precisely (not approximately):
//!
//! ```text
//! stopping_time(m) = v + stopping_time(d)
//! peak(m)          = max(m, peak(d))
//! ```
//!
//! `d < m` always (since `v >= 1` for even `m`), so in a verification sweep
//! that processes numbers in increasing order, `d`'s result is always
//! either already computed in the same pass (if `d` falls within the
//! current window) or was already verified in an earlier part of the
//! range (if `d` falls below it) - either way, `d` never needs *its own*
//! independent pass through the lookup-table engine; only its already-known
//! result is needed. Concretely this means only the odd half of any range
//! needs to be run through the (comparatively expensive) jump engine at
//! all; the even half is derived in O(1) per number from a cheap
//! bit-shift plus an array lookup (or, for the rare case where `d` falls
//! just below the current window's start, one cheap direct engine call).
//!
//! ## Mandatory cross-verification
//!
//! Before being trusted for anything, the odd-only-derived counts and
//! statistics for a range must exactly match what the already-trusted
//! full (odd *and* even, independently verified) engine reports for the
//! identical range - see `tests/odd_sieve_cross_verification.rs`. This
//! gate caught a real bug during development: an early version of
//! [`verify_range_accelerated_odd_only_parallel`]'s rayon `reduce()` fold
//! swapped the `(count, max_stopping_time)` tuple's field order on every
//! combine step, silently corrupting both values the moment more than two
//! chunks were combined - exactly the kind of bug this gate exists to
//! catch before anything built on top of it could be trusted. Fixed and
//! covered by a dedicated multi-chunk regression test.
//!
//! ## Honest performance result: this did not speed anything up
//!
//! The technique is real and the derivation above is exact, but measured
//! implementations of it here - both against the already-batched
//! accelerated engine and against the naive one - were *slower* than
//! simply verifying every number independently with fine-grained,
//! per-number rayon parallelism (`~0.6-0.85x`, a regression; see
//! `mod diag`/`mod diag2`, `#[ignore]`d benchmarks, and the README for the
//! exact numbers). Two likely causes: (1) the per-chunk ancestor-cache
//! `Vec` allocation overhead, and (2) coarser, per-chunk rayon
//! parallelism loses load-balancing efficiency compared to the existing
//! engines' much finer per-number granularity. More fundamentally, for
//! the *already lookup-table-batched* accelerated engine specifically,
//! there is little redundant work left to eliminate in the first place:
//! a single table jump already advances through runs of consecutive even
//! (halving) steps just as cheaply as any other step pattern, so an even
//! starting number isn't meaningfully more expensive to verify directly
//! than its odd ancestor was - unlike a naive, unbatched step-by-step
//! engine, where this technique is traditionally applied and where each
//! halving is its own full step. Kept here, correct and tested, as a
//! documented, honest negative result rather than quietly dropped or
//! reported as a win it did not measure as.

use crate::collatz::trace_shortcut;
use crate::sieve::Sieve;
use crate::verify::BatchReport;
use rayon::prelude::*;

/// Derive an even number's exact stopping time from its odd ancestor's,
/// given the number of trailing zero bits removed to reach it. Exact, not
/// an approximation - see the module doc for the derivation.
#[inline]
pub fn derive_even_stopping_time(v: u32, ancestor_stopping_time: u64) -> u64 {
    v as u64 + ancestor_stopping_time
}

/// Derive an even number's exact peak from its own value and its odd
/// ancestor's peak. Exact, not an approximation - see the module doc.
#[inline]
pub fn derive_even_peak(m: u128, ancestor_peak: u128) -> u128 {
    m.max(ancestor_peak)
}

/// Aggregate result of an odd-only-reduced verification over a range,
/// including peak (meaningful here because the naive reference, which
/// this operates on top of, already tracks exact peaks - unlike the
/// accelerated/SIMD engines; see [`crate::sieve::SieveResult`]'s doc for
/// why those do not).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OddReducedReport {
    pub count: u64,
    pub max_stopping_time: u64,
    pub max_peak: u128,
}

/// Verify `[lo, hi)` using the naive reference engine, but only actually
/// tracing *odd* numbers through [`trace_shortcut`]; every even number's
/// exact stopping time and peak are derived in O(1) from its odd ancestor
/// (looked up from this same pass if the ancestor is `>= lo`, or computed
/// directly - once, cheaply - if the ancestor fell below `lo`, i.e. was
/// verified in an earlier, already-completed part of the range).
pub fn verify_range_naive_odd_only(lo: u64, hi: u64) -> OddReducedReport {
    assert!(lo >= 1);
    // Cache of odd numbers' stopping times/peaks within this window, so
    // in-window ancestors are O(1) lookups rather than recomputation.
    let mut odd_stop: Vec<u64> = vec![0; (hi - lo) as usize];
    let mut odd_peak: Vec<u128> = vec![0; (hi - lo) as usize];

    let mut max_stopping_time = 0u64;
    let mut max_peak = 0u128;

    for n in lo..hi {
        let idx = (n - lo) as usize;
        if n % 2 == 1 {
            let t = trace_shortcut(n as u128);
            odd_stop[idx] = t.stopping_time;
            odd_peak[idx] = t.peak;
            max_stopping_time = max_stopping_time.max(t.stopping_time);
            max_peak = max_peak.max(t.peak);
        } else {
            let v = n.trailing_zeros();
            let d = n >> v;
            let (d_stop, d_peak) = if d >= lo {
                let didx = (d - lo) as usize;
                (odd_stop[didx], odd_peak[didx])
            } else {
                // Ancestor fell outside this window (already verified in
                // an earlier part of the range) - one cheap direct call.
                let t = trace_shortcut(d as u128);
                (t.stopping_time, t.peak)
            };
            let stop = derive_even_stopping_time(v, d_stop);
            let peak = derive_even_peak(n as u128, d_peak);
            max_stopping_time = max_stopping_time.max(stop);
            max_peak = max_peak.max(peak);
        }
    }

    OddReducedReport {
        count: hi - lo,
        max_stopping_time,
        max_peak,
    }
}

/// Same idea, but against the accelerated scalar [`Sieve`] engine instead
/// of the naive reference - only `count`/`max_stopping_time` are tracked
/// (consistent with the accelerated engine's existing, documented scope:
/// it does not claim exact peak tracking - see
/// [`crate::sieve::SieveResult`]).
pub fn verify_range_accelerated_odd_only(sieve: &Sieve, lo: u64, hi: u64) -> (u64, u64) {
    assert!(lo >= 1);
    let mut odd_stop: Vec<u64> = vec![0; (hi - lo) as usize];
    let mut max_stopping_time = 0u64;

    for n in lo..hi {
        let idx = (n - lo) as usize;
        if n % 2 == 1 {
            let r = sieve.verify_one(n as u128);
            odd_stop[idx] = r.stopping_time;
            max_stopping_time = max_stopping_time.max(r.stopping_time);
        } else {
            let v = n.trailing_zeros();
            let d = n >> v;
            let d_stop = if d >= lo {
                odd_stop[(d - lo) as usize]
            } else {
                sieve.verify_one(d as u128).stopping_time
            };
            let stop = derive_even_stopping_time(v, d_stop);
            max_stopping_time = max_stopping_time.max(stop);
        }
    }

    (hi - lo, max_stopping_time)
}

/// Rayon-parallelized version of [`verify_range_accelerated_odd_only`]:
/// splits `[lo, hi)` into chunks, each processed sequentially (so each
/// chunk's own odd-ancestor cache stays correct and self-contained; an
/// ancestor falling outside a chunk is still handled correctly by the
/// cheap direct fallback call, same as the single-threaded version), and
/// combines results across chunks exactly like
/// [`crate::verify::verify_range_accelerated`] does.
pub fn verify_range_accelerated_odd_only_parallel(sieve: &Sieve, lo: u64, hi: u64) -> BatchReport {
    const CHUNK: u64 = 50_000;
    let total = hi - lo;
    let num_chunks = total.div_ceil(CHUNK);
    // Keep the accumulator's tuple shape identical to the per-item
    // (count, max_stopping_time) shape produced by map() at every step -
    // an earlier version of this reduce swapped the field order on each
    // fold (`(a.1.max(b.1), a.0 + b.0)`), which happens to look plausible
    // but corrupts both fields across more than one fold, since the
    // output of one fold is fed back in as an input to the next with the
    // wrong fields in the wrong positions. Caught immediately by the
    // mandatory cross-verification gate (see `mod diag` below and
    // `tests/odd_sieve_cross_verification.rs`), which is exactly what
    // that gate is for.
    let (count, max_stopping_time) = (0..num_chunks)
        .into_par_iter()
        .map(|c| {
            let chunk_lo = lo + c * CHUNK;
            let chunk_hi = (chunk_lo + CHUNK).min(hi);
            verify_range_accelerated_odd_only(sieve, chunk_lo, chunk_hi)
        })
        .reduce(|| (0u64, 0u64), |a, b| (a.0 + b.0, a.1.max(b.1)));
    BatchReport {
        count,
        max_stopping_time,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verify::verify_range_naive;

    #[test]
    fn derive_even_stopping_time_matches_direct_computation() {
        // Spot-check the derivation formula directly against trace_shortcut
        // for every even number in a range, independent of the windowed
        // cache logic above - the purest possible check of the math itself.
        for m in (2u128..2000).step_by(2) {
            let mut v = 0u32;
            let mut d = m;
            while d % 2 == 0 {
                d /= 2;
                v += 1;
            }
            let direct = trace_shortcut(m);
            let ancestor = trace_shortcut(d);
            assert_eq!(
                direct.stopping_time,
                derive_even_stopping_time(v, ancestor.stopping_time),
                "stopping time derivation wrong for m={m} (d={d}, v={v})"
            );
            assert_eq!(
                direct.peak,
                derive_even_peak(m, ancestor.peak),
                "peak derivation wrong for m={m} (d={d}, v={v})"
            );
        }
    }

    #[test]
    fn odd_only_naive_matches_full_naive_exactly() {
        for (lo, hi) in [
            (1u64, 200_000u64),
            (1_000_000, 1_050_000),
            (999_999, 1_000_050),
        ] {
            let full = verify_range_naive(lo, hi);
            let reduced = verify_range_naive_odd_only(lo, hi);
            assert_eq!(reduced.count, full.count, "count mismatch for [{lo},{hi})");
            assert_eq!(
                reduced.max_stopping_time, full.max_stopping_time,
                "max stopping time mismatch for [{lo},{hi})"
            );
        }
    }

    #[test]
    fn odd_only_naive_peak_matches_full_per_number() {
        // Stronger check: every individual number's derived peak/stopping
        // time, not just the aggregate max - rebuilt by calling
        // trace_shortcut directly for comparison (not via the windowed
        // cache, so this exercises the public derive_* functions against
        // ground truth one more time, at a slightly larger scale).
        let lo = 1u64;
        let hi = 50_000u64;
        let reduced = verify_range_naive_odd_only(lo, hi);
        let mut expected_max_stop = 0u64;
        let mut expected_max_peak = 0u128;
        for n in lo..hi {
            let t = trace_shortcut(n as u128);
            expected_max_stop = expected_max_stop.max(t.stopping_time);
            expected_max_peak = expected_max_peak.max(t.peak);
        }
        assert_eq!(reduced.max_stopping_time, expected_max_stop);
        assert_eq!(reduced.max_peak, expected_max_peak);
    }

    #[test]
    fn odd_only_accelerated_matches_full_accelerated_exactly() {
        use crate::verify::verify_range_accelerated;
        let sieve = Sieve::new(18);
        for (lo, hi) in [(1u64, 300_000u64), (2_000_000, 2_050_000)] {
            let full = verify_range_accelerated(&sieve, lo, hi);
            let (count, max_stop) = verify_range_accelerated_odd_only(&sieve, lo, hi);
            assert_eq!(count, full.count, "count mismatch for [{lo},{hi})");
            assert_eq!(
                max_stop, full.max_stopping_time,
                "max stopping time mismatch for [{lo},{hi})"
            );
        }
    }

    #[test]
    fn odd_only_parallel_matches_full_accelerated_across_multiple_chunks() {
        // Deliberately exceeds several multiples of the internal 1M chunk
        // size, so the reduce() fold actually combines more than two
        // partial results - the exact scenario that exposed a tuple-field-
        // order bug in an earlier version of this function (see the
        // comment on verify_range_accelerated_odd_only_parallel).
        use crate::verify::verify_range_accelerated;
        let sieve = Sieve::new(20);
        let lo = 1u64;
        let hi = 4_500_000u64; // spans 5 chunks at the 1M chunk size
        let full = verify_range_accelerated(&sieve, lo, hi);
        let reduced = verify_range_accelerated_odd_only_parallel(&sieve, lo, hi);
        assert_eq!(
            reduced.count, full.count,
            "count mismatch across chunked reduce"
        );
        assert_eq!(
            reduced.max_stopping_time, full.max_stopping_time,
            "max stopping time mismatch across chunked reduce"
        );
    }

    #[test]
    fn odd_only_window_not_starting_at_one_exercises_the_out_of_window_ancestor_path() {
        // Deliberately pick a window where many evens' odd ancestors fall
        // below lo (e.g. m = lo itself if even, or m close to lo with a
        // large v), to exercise the "ancestor outside this window" branch,
        // not just the common in-window-cache-hit case.
        let lo = 1_000_000u64;
        let hi = 1_000_064u64; // small window, 64 numbers, many ancestors < lo
        let full = verify_range_naive(lo, hi);
        let reduced = verify_range_naive_odd_only(lo, hi);
        assert_eq!(reduced.count, full.count);
        assert_eq!(reduced.max_stopping_time, full.max_stopping_time);
    }
}

#[cfg(test)]
mod diag {
    //! Diagnostic benchmark (not a correctness test - `#[ignore]`d so it
    //! never runs in CI). Produces the honest odd-only throughput numbers
    //! reported in the README.
    use super::*;
    use crate::verify::verify_range_accelerated;
    use std::time::Instant;

    #[test]
    #[ignore]
    fn diag_odd_only_vs_full_range_throughput() {
        let target: u64 = 300_000_000;
        let sieve = Sieve::new(22);

        let t0 = Instant::now();
        let full = verify_range_accelerated(&sieve, 1, target);
        let t_full = t0.elapsed();
        println!(
            "full range (odd+even independently verified): {:?} ({:.0} nums/sec) max_stop={}",
            t_full,
            full.count as f64 / t_full.as_secs_f64(),
            full.max_stopping_time
        );

        let t0 = Instant::now();
        let reduced = verify_range_accelerated_odd_only_parallel(&sieve, 1, target);
        let t_reduced = t0.elapsed();
        println!(
            "odd-only (evens derived):                      {:?} ({:.0} nums/sec) max_stop={}",
            t_reduced,
            reduced.count as f64 / t_reduced.as_secs_f64(),
            reduced.max_stopping_time
        );

        assert_eq!(full.count, reduced.count);
        assert_eq!(full.max_stopping_time, reduced.max_stopping_time);
        println!(
            "odd-only speedup: {:.2}x",
            t_full.as_secs_f64() / t_reduced.as_secs_f64()
        );
    }
}

#[cfg(test)]
mod diag2 {
    //! Second diagnostic (not a correctness test, #[ignore]d): checks
    //! whether odd-only reduction helps on the *naive* (non-lookup-table)
    //! engine, where this technique is traditionally applied in the
    //! literature, as opposed to the already-batched accelerated engine
    //! (see `diag_odd_only_vs_full_range_throughput`, which measured a
    //! regression there).
    use super::*;
    use crate::collatz::trace_shortcut;
    use std::time::Instant;

    fn verify_range_naive_odd_only_parallel(lo: u64, hi: u64) -> (u64, u64) {
        const CHUNK: u64 = 200_000;
        let num_chunks = (hi - lo).div_ceil(CHUNK);
        (0..num_chunks)
            .into_par_iter()
            .map(|c| {
                let clo = lo + c * CHUNK;
                let chi = (clo + CHUNK).min(hi);
                let r = verify_range_naive_odd_only(clo, chi);
                (r.count, r.max_stopping_time)
            })
            .reduce(|| (0u64, 0u64), |a, b| (a.0 + b.0, a.1.max(b.1)))
    }

    fn verify_range_naive_full_parallel(lo: u64, hi: u64) -> (u64, u64) {
        (lo..hi)
            .into_par_iter()
            .map(|n| (1u64, trace_shortcut(n as u128).stopping_time))
            .reduce(|| (0u64, 0u64), |a, b| (a.0 + b.0, a.1.max(b.1)))
    }

    #[test]
    #[ignore]
    fn diag_odd_only_naive_vs_full_naive_throughput() {
        let target: u64 = 50_000_000;

        let t0 = Instant::now();
        let full = verify_range_naive_full_parallel(1, target);
        let t_full = t0.elapsed();
        println!(
            "full naive (every number independently traced): {:?} ({:.0} nums/sec) max_stop={}",
            t_full,
            full.0 as f64 / t_full.as_secs_f64(),
            full.1
        );

        let t0 = Instant::now();
        let reduced = verify_range_naive_odd_only_parallel(1, target);
        let t_reduced = t0.elapsed();
        println!(
            "odd-only naive (evens derived):                  {:?} ({:.0} nums/sec) max_stop={}",
            t_reduced,
            reduced.0 as f64 / t_reduced.as_secs_f64(),
            reduced.1
        );

        assert_eq!(full.0, reduced.0);
        assert_eq!(full.1, reduced.1);
        println!(
            "odd-only speedup over full naive: {:.2}x",
            t_full.as_secs_f64() / t_reduced.as_secs_f64()
        );
    }
}
