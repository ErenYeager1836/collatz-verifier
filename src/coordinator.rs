//! Distributed/multi-machine work coordination: a simple work-assignment
//! protocol so several machines could, in principle, verify different
//! parts of a range in parallel and merge their results into one
//! authoritative checkpoint - the only way to meaningfully close an
//! eleven-orders-of-magnitude gap to the published record (see README).
//!
//! Deliberately simple, not over-engineered: no Byzantine fault tolerance,
//! no leader election, no distributed consensus protocol. A single
//! in-memory coordinator hands out non-overlapping ranges on request,
//! receives completed-range reports, and merges them - exactly the kind
//! of centralized task assignment the actual published distributed
//! Collatz verification effort (Barina 2025, cited in the README) uses.
//!
//! ## What's verified here vs. what isn't
//!
//! This module's protocol *logic* - claiming ranges, detecting conflicting
//! or overlapping reports, merging completed work into a contiguous
//! verified prefix - is fully tested in isolation with local fixtures
//! simulating multiple clients (see the tests below and
//! `src/distributed.rs`'s own test module, which additionally drives the real
//! HTTP server in `crate::distributed` over a real TCP loopback connection
//! within this same process). **What is honestly not verified**: this has
//! not been run across two physically separate machines, or over a real
//! network, in this session - there is no second machine available here.
//! Same honesty pattern as this portfolio's culprit project's untested
//! Windows binary: built and tested what is genuinely verifiable in this
//! environment, explicit about the boundary of what that is.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

/// How long a worker may hold a claimed range before it is handed to someone
/// else. Without a lease, a worker that crashed after `/claim` left a hole that
/// no one would ever fill, so the verified prefix stopped there for good.
pub const DEFAULT_LEASE: Duration = Duration::from_secs(600);

/// A range `[lo, hi)` that was reported as fully verified, along with the
/// statistics computed for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompletedRange {
    pub lo: u64,
    pub hi: u64,
    pub count: u64,
    pub max_stopping_time: u64,
}

/// Why a reported completion was rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReportError {
    /// This exact `[lo, hi)` was never handed out by [`Coordinator::claim`]
    /// (or was already reported and completed) - the client is reporting
    /// something the coordinator didn't ask for.
    NotClaimed,
    /// `count` must equal `hi - lo`: every integer in the range was checked.
    /// Anything else is a partial or broken run and must not count as verified.
    CountMismatch { expected: u64, got: u64 },
    /// This exact `[lo, hi)` was already reported complete, but with
    /// *different* statistics than this report - a genuine conflict. This
    /// should never happen with correctly-implemented, non-buggy workers
    /// (every worker computes the same deterministic function of the same
    /// range), but the coordinator checks for it explicitly rather than
    /// silently trusting the newest report.
    ConflictingDuplicate { existing: CompletedRange },
    /// This `[lo, hi)` partially overlaps an already-completed range with
    /// *different* boundaries (not an exact match) - the coordinator has
    /// no way to reconcile partial overlaps with potentially different
    /// internal statistics, so it refuses rather than guessing.
    OverlapsExistingRange { existing: CompletedRange },
}

/// Centralized, in-memory work coordinator. Thread-safety for concurrent
/// HTTP requests is the HTTP server's job (see `crate::distributed`), which
/// wraps one of these in a `Mutex`; this type itself is plain, single-
/// threaded logic, which is exactly what makes it simple to test in
/// isolation.
pub struct Coordinator {
    target: u64,
    batch_size: u64,
    next_unclaimed: u64,
    lease: Duration,
    /// Ranges handed out via `claim` that haven't been reported complete
    /// yet, keyed by `lo` (ranges are disjoint by construction, so `lo`
    /// uniquely identifies one), with the instant their lease expires.
    claimed: BTreeMap<u64, (u64, Instant)>,
    /// Ranges reported complete, keyed by `lo`.
    completed: BTreeMap<u64, CompletedRange>,
}

impl Coordinator {
    pub fn new(target: u64, batch_size: u64) -> Self {
        Coordinator {
            target,
            batch_size,
            next_unclaimed: 1,
            lease: DEFAULT_LEASE,
            claimed: BTreeMap::new(),
            completed: BTreeMap::new(),
        }
    }

    /// Hand out the next unclaimed range, or `None` if the whole target
    /// has already been claimed (not necessarily *completed* - see
    /// [`Coordinator::contiguous_verified_prefix`] for that).
    /// Sets how long a claim stays reserved for the worker that took it.
    pub fn with_lease(mut self, lease: Duration) -> Self {
        self.lease = lease;
        self
    }

    pub fn claim(&mut self) -> Option<(u64, u64)> {
        self.claim_at(Instant::now())
    }

    /// Hands out the oldest expired lease first, then fresh work. The original
    /// holder of a re-issued range may still report it: the first report wins and
    /// a second, identical one is an idempotent duplicate (a different one is a
    /// conflict, which is exactly the signal a nondeterministic worker should give).
    pub fn claim_at(&mut self, now: Instant) -> Option<(u64, u64)> {
        let expired = self
            .claimed
            .iter()
            .find(|(_, &(_, expiry))| expiry <= now)
            .map(|(&lo, &(hi, _))| (lo, hi));
        if let Some((lo, hi)) = expired {
            self.claimed.insert(lo, (hi, now + self.lease));
            return Some((lo, hi));
        }
        if self.next_unclaimed >= self.target {
            return None;
        }
        let lo = self.next_unclaimed;
        let hi = lo.saturating_add(self.batch_size).min(self.target);
        self.next_unclaimed = hi;
        self.claimed.insert(lo, (hi, now + self.lease));
        Some((lo, hi))
    }

    /// Ranges handed out and not yet reported.
    pub fn outstanding(&self) -> usize {
        self.claimed.len()
    }

    /// Record a completed range, checking for conflicts first. See
    /// [`ReportError`] for what's checked.
    pub fn report(
        &mut self,
        lo: u64,
        hi: u64,
        count: u64,
        max_stopping_time: u64,
    ) -> Result<(), ReportError> {
        if hi <= lo || count != hi - lo {
            return Err(ReportError::CountMismatch {
                expected: hi.saturating_sub(lo),
                got: count,
            });
        }
        let candidate = CompletedRange {
            lo,
            hi,
            count,
            max_stopping_time,
        };

        // Exact match against an already-completed range: must agree
        // exactly, or it's a genuine conflict - never silently overwritten.
        if let Some(existing) = self.completed.get(&lo) {
            if existing.hi == hi {
                return if *existing == candidate {
                    Ok(()) // idempotent duplicate report (e.g. a retried request) - harmless
                } else {
                    Err(ReportError::ConflictingDuplicate {
                        existing: *existing,
                    })
                };
            }
        }

        // Any partial overlap with a *different*-boundaried completed
        // range is unreconcilable - reject rather than guess.
        for existing in self.completed.values() {
            let overlaps = lo < existing.hi && existing.lo < hi;
            let exact_match = existing.lo == lo && existing.hi == hi;
            if overlaps && !exact_match {
                return Err(ReportError::OverlapsExistingRange {
                    existing: *existing,
                });
            }
        }

        // Must correspond to an outstanding claim (exact boundaries) -
        // refuses to accept a report for work that was never handed out.
        match self.claimed.get(&lo) {
            Some(&(claimed_hi, _)) if claimed_hi == hi => {
                self.claimed.remove(&lo);
                self.completed.insert(lo, candidate);
                Ok(())
            }
            _ => Err(ReportError::NotClaimed),
        }
    }

    /// The largest `N` such that `[1, N)` is fully, contiguously covered
    /// by completed ranges - i.e. the honest "verified so far" boundary a
    /// checkpoint should report. Completed ranges can arrive in any
    /// order (a worker assigned a *later* range may finish before one
    /// assigned an *earlier* range), so this is **not** simply the
    /// largest `hi` among completed ranges - it's the first gap, scanning
    /// from 1.
    pub fn contiguous_verified_prefix(&self) -> u64 {
        let mut prefix = 1u64;
        for range in self.completed.values() {
            if range.lo > prefix {
                break; // gap - stop here, this is the honest boundary
            }
            if range.hi > prefix {
                prefix = range.hi;
            }
        }
        prefix
    }

    /// Total count and max stopping time across every completed range
    /// (not limited to the contiguous prefix - this is a diagnostic
    /// aggregate, not the authoritative "verified so far" claim, which is
    /// [`Coordinator::contiguous_verified_prefix`]).
    pub fn completed_summary(&self) -> (u64, u64) {
        let mut total_count = 0u64;
        let mut max_stop = 0u64;
        for r in self.completed.values() {
            total_count += r.count;
            max_stop = max_stop.max(r.max_stopping_time);
        }
        (total_count, max_stop)
    }

    pub fn target(&self) -> u64 {
        self.target
    }

    pub fn batch_size(&self) -> u64 {
        self.batch_size
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_simulated_clients_claim_disjoint_ranges() {
        let mut coord = Coordinator::new(1_000, 100);
        let a = coord.claim().unwrap();
        let b = coord.claim().unwrap();
        assert_eq!(a, (1, 101));
        assert_eq!(b, (101, 201));
        assert!(a.1 <= b.0, "claims must never overlap");
    }

    #[test]
    fn two_simulated_clients_report_non_overlapping_ranges_and_merge_correctly() {
        let mut coord = Coordinator::new(1_000, 100);
        let (lo1, hi1) = coord.claim().unwrap(); // client A: [1, 101)
        let (lo2, hi2) = coord.claim().unwrap(); // client B: [101, 201)

        // Client B finishes first (out of order) - must not corrupt the
        // contiguous-prefix calculation.
        coord.report(lo2, hi2, hi2 - lo2, 50).unwrap();
        assert_eq!(
            coord.contiguous_verified_prefix(),
            1,
            "a later range completing first must not advance the prefix past a gap"
        );

        coord.report(lo1, hi1, hi1 - lo1, 30).unwrap();
        assert_eq!(
            coord.contiguous_verified_prefix(),
            201,
            "once both are in, the prefix must cover the full contiguous span"
        );

        let (total_count, max_stop) = coord.completed_summary();
        assert_eq!(total_count, 200);
        assert_eq!(max_stop, 50);
    }

    #[test]
    fn claiming_exhausts_at_target_not_before_or_after() {
        let mut coord = Coordinator::new(250, 100);
        assert_eq!(coord.claim(), Some((1, 101)));
        assert_eq!(coord.claim(), Some((101, 201)));
        assert_eq!(coord.claim(), Some((201, 250))); // final partial batch
        assert_eq!(coord.claim(), None, "nothing left to claim");
    }

    #[test]
    fn reporting_a_range_that_was_never_claimed_is_rejected() {
        let mut coord = Coordinator::new(1_000, 100);
        // Never called claim() - this range was invented by the client.
        assert_eq!(coord.report(1, 101, 100, 10), Err(ReportError::NotClaimed));
    }

    #[test]
    fn reporting_the_same_range_twice_with_identical_stats_is_idempotent() {
        let mut coord = Coordinator::new(1_000, 100);
        let (lo, hi) = coord.claim().unwrap();
        coord.report(lo, hi, 100, 42).unwrap();
        // A retried/duplicate report with the exact same stats must be
        // harmlessly accepted, not treated as a conflict.
        assert_eq!(coord.report(lo, hi, 100, 42), Ok(()));
    }

    #[test]
    fn reporting_the_same_range_twice_with_different_stats_is_a_conflict() {
        // This "should never happen" (every worker computes the same
        // deterministic function of the same range), but the coordinator
        // must be able to detect it if it somehow did - e.g. a buggy or
        // corrupted worker.
        let mut coord = Coordinator::new(1_000, 100);
        let (lo, hi) = coord.claim().unwrap();
        coord.report(lo, hi, 100, 42).unwrap();
        let result = coord.report(lo, hi, 100, 999); // different max_stopping_time
        assert!(matches!(
            result,
            Err(ReportError::ConflictingDuplicate { .. })
        ));
    }

    #[test]
    fn reporting_a_range_that_partially_overlaps_a_completed_one_is_rejected() {
        let mut coord = Coordinator::new(1_000, 100);
        let (lo, hi) = coord.claim().unwrap(); // [1, 101)
        coord.report(lo, hi, 100, 10).unwrap();

        // A different, unclaimed range straddling the already-completed
        // one - not an exact duplicate, can't be reconciled.
        let result = coord.report(50, 150, 100, 10);
        assert!(matches!(
            result,
            Err(ReportError::OverlapsExistingRange { .. })
        ));
    }

    #[test]
    fn many_simulated_clients_fully_cover_a_target_with_no_gap_and_no_double_count() {
        // Simulate several workers claiming and reporting in a shuffled
        // (non-sequential) order, and confirm the final merged state is
        // exactly as if one worker had done it all in order: no gap, no
        // double count.
        let target = 10_007; // not a multiple of batch_size, exercises the final partial batch
        let batch_size = 777;
        let mut coord = Coordinator::new(target, batch_size);

        let mut claims = Vec::new();
        while let Some(c) = coord.claim() {
            claims.push(c);
        }
        // Report in reverse order (last-claimed finishes first), the
        // most adversarial ordering for the contiguous-prefix logic.
        for &(lo, hi) in claims.iter().rev() {
            coord.report(lo, hi, hi - lo, ((lo * 7) % 500) + 1).unwrap();
        }

        assert_eq!(coord.contiguous_verified_prefix(), target);
        let (total_count, _) = coord.completed_summary();
        assert_eq!(
            total_count,
            target - 1,
            "every integer in [1, target) counted exactly once"
        );
    }

    #[test]
    fn a_report_that_did_not_check_every_integer_is_rejected() {
        let mut coord = Coordinator::new(1_000, 100);
        let (lo, hi) = coord.claim().unwrap();
        assert_eq!(
            coord.report(lo, hi, 0, 0),
            Err(ReportError::CountMismatch {
                expected: 100,
                got: 0
            })
        );
        assert_eq!(
            coord.contiguous_verified_prefix(),
            1,
            "nothing was verified"
        );
        assert_eq!(coord.report(lo, hi, 100, 7), Ok(()));
        assert_eq!(coord.contiguous_verified_prefix(), 101);
    }

    #[test]
    fn a_claim_abandoned_by_a_crashed_worker_is_reissued_after_its_lease() {
        let t0 = Instant::now();
        let lease = Duration::from_secs(60);
        let mut coord = Coordinator::new(201, 100).with_lease(lease);
        let crashed = coord.claim_at(t0).unwrap(); // [1, 101): worker dies
        let other = coord.claim_at(t0).unwrap(); // [101, 201)
        assert_eq!(coord.claim_at(t0 + Duration::from_secs(59)), None);

        coord.report(other.0, other.1, 100, 3).unwrap();
        let reissued = coord.claim_at(t0 + lease).unwrap();
        assert_eq!(reissued, crashed);
        coord.report(reissued.0, reissued.1, 100, 5).unwrap();
        assert_eq!(coord.contiguous_verified_prefix(), 201);
        assert_eq!(coord.outstanding(), 0);

        // The original worker comes back and reports the same result: harmless.
        assert_eq!(coord.report(crashed.0, crashed.1, 100, 5), Ok(()));
    }
}
