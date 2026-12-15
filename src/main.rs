use clap::{Parser, Subcommand, ValueEnum};
use collatz_verifier::checkpoint::Checkpoint;
use collatz_verifier::sieve::Sieve;
use collatz_verifier::simd::{verify_range_simd_with_engine, ActiveEngine, SimdSieve};
use collatz_verifier::verify::{
    run_verification, run_verification_with, verify_range_accelerated, verify_range_naive,
};
use std::path::PathBuf;
use std::time::{Duration, Instant};

/// Which top-level engine to use for a verification run: the original
/// u128 bit-batched lookup table (one number at a time), or the newer
/// refill-based `SimdSieve` engine (see `--vector` for which specific
/// vector width it uses underneath).
#[derive(Copy, Clone, Debug, ValueEnum)]
enum Engine {
    Scalar,
    Simd,
}

/// Which vector width the `simd` engine should use underneath.
/// `fastest` (the default) picks whatever was *measured* fastest on this
/// machine, not just whatever is newest - see the README/`src/simd.rs`
/// for why that is deliberately *not* always the widest instruction set
/// available (AVX-512/AVX2's gather-instruction latency on this specific
/// hardware made them measurably slower than plain scalar refill code).
#[derive(Copy, Clone, Debug, ValueEnum)]
enum VectorArg {
    Fastest,
    Avx512,
    Avx2,
    Scalar,
}

impl VectorArg {
    fn resolve(self) -> ActiveEngine {
        match self {
            // Measured fastest on this machine (see README) - not
            // necessarily the newest instruction set.
            VectorArg::Fastest => ActiveEngine::Scalar,
            VectorArg::Avx512 => ActiveEngine::Avx512,
            VectorArg::Avx2 => ActiveEngine::Avx2,
            VectorArg::Scalar => ActiveEngine::Scalar,
        }
    }
}

#[derive(Parser)]
#[command(
    name = "collatz-verifier",
    about = "Computational verification of the Collatz conjecture up to a bound."
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run (or resume) a checkpointed verification of [1, target) using the
    /// accelerated bit-batched lookup table engine.
    Verify {
        /// Upper bound (exclusive) to verify up to.
        #[arg(long)]
        target: u64,
        /// Lookup table window size (bits). 20-24 is a reasonable range.
        #[arg(long, default_value_t = 22)]
        k: u32,
        /// Numbers verified per batch / per checkpoint save.
        #[arg(long, default_value_t = 50_000_000)]
        batch_size: u64,
        /// Stop after this many seconds (checkpoint is saved; re-run the
        /// same command to resume).
        #[arg(long, default_value_t = 60)]
        seconds: u64,
        /// Path to the checkpoint file.
        #[arg(long, default_value = "collatz_checkpoint.json")]
        checkpoint: PathBuf,
        /// Which top-level engine to use: scalar (original u128 lookup
        /// table, one number at a time) or simd (refill-based SimdSieve
        /// engine - see --vector for which width it uses underneath).
        #[arg(long, value_enum, default_value_t = Engine::Scalar)]
        engine: Engine,
        /// Only used when --engine simd: which vector width to use.
        /// "fastest" (default) picks whatever was measured fastest on
        /// this machine - see the README for why that isn't always the
        /// widest instruction set available.
        #[arg(long, value_enum, default_value_t = VectorArg::Fastest)]
        vector: VectorArg,
    },
    /// Report the current checkpoint's progress without running anything.
    Status {
        #[arg(long, default_value = "collatz_checkpoint.json")]
        checkpoint: PathBuf,
    },
    /// Cross-verify the naive reference implementation against the
    /// accelerated sieve over [1, target) and assert they agree exactly.
    CrossCheck {
        #[arg(long)]
        target: u64,
        #[arg(long, default_value_t = 20)]
        k: u32,
    },
    /// Cross-verify the SIMD (AVX2) engine against the scalar accelerated
    /// engine over [1, target) and assert they agree exactly, then report
    /// both throughputs and the real measured speedup.
    CrossCheckSimd {
        #[arg(long)]
        target: u64,
        #[arg(long, default_value_t = 16)]
        k_simd: u32,
        #[arg(long, default_value_t = 22)]
        k_scalar: u32,
        /// Which vector width of the SimdSieve engine to compare against
        /// scalar accelerated. Defaults to "fastest" (measured, not just
        /// newest - see the README).
        #[arg(long, value_enum, default_value_t = VectorArg::Fastest)]
        vector: VectorArg,
    },
    /// Run a distributed-coordination server: hands out ranges to workers
    /// over HTTP, merges their reports into one authoritative checkpoint.
    /// See the README's honesty note on what this has and hasn't been
    /// tested across.
    ServeCoordinator {
        #[arg(long)]
        target: u64,
        #[arg(long, default_value_t = 50_000_000)]
        batch_size: u64,
        #[arg(long, default_value = "127.0.0.1:7878")]
        bind: String,
        /// Stop the server after this many seconds (for bounded demo
        /// runs; omit for a long-running server).
        #[arg(long)]
        seconds: Option<u64>,
        /// Re-issue a claimed range to another worker if it is not reported
        /// within this many seconds (covers crashed or disconnected workers).
        #[arg(long, default_value_t = 600)]
        lease_secs: u64,
    },
    /// Run a distributed-coordination worker: repeatedly claims a range
    /// from --addr, verifies it locally, and reports back, until the
    /// coordinator has nothing left to hand out.
    RunWorker {
        #[arg(long, default_value = "127.0.0.1:7878")]
        addr: String,
        #[arg(long, default_value_t = 16)]
        k: u32,
    },
}

impl std::fmt::Display for Engine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Engine::Scalar => write!(f, "scalar"),
            Engine::Simd => write!(f, "simd"),
        }
    }
}

fn main() {
    let cli = Cli::parse();
    match cli.command {
        Commands::Verify {
            target,
            k,
            batch_size,
            seconds,
            checkpoint,
            engine,
            vector,
        } => {
            let resolved_vector = vector.resolve();
            println!(
                "Building lookup table (k={k}, engine={engine}, vector={resolved_vector:?})..."
            );
            let build_start = Instant::now();
            // k_for_checkpoint identifies the engine configuration in the
            // persisted checkpoint - distinct values per engine+vector so
            // a checkpoint can never be silently resumed under a different
            // engine than it was started with (run_verification_with's
            // existing k-mismatch rejection covers this for free).
            let (k_for_checkpoint, on_batch_log): (u32, String) = match engine {
                Engine::Scalar => (k, "scalar".to_string()),
                Engine::Simd => (
                    k + 1_000_000 + (resolved_vector as u32) * 1000,
                    format!("simd:{resolved_vector:?}"),
                ),
            };

            let outcome = match engine {
                Engine::Scalar => {
                    let sieve = Sieve::new(k);
                    println!(
                        "Table built in {:.2?} ({} entries).",
                        build_start.elapsed(),
                        1u64 << k
                    );
                    run_verification(
                        &sieve,
                        &checkpoint,
                        k_for_checkpoint,
                        batch_size,
                        target,
                        Duration::from_secs(seconds),
                        |cp, report| {
                            println!(
                                "batch done [{on_batch_log}]: next_start={} total_checked={} batch_count={} max_stop_seen={} elapsed_s={:.2}",
                                cp.next_start, cp.total_checked, report.count, cp.max_stopping_time_seen, cp.elapsed_seconds
                            );
                        },
                    )
                }
                Engine::Simd => {
                    let simd = SimdSieve::new(k, 22);
                    println!("Table built in {:.2?}.", build_start.elapsed());
                    run_verification_with(
                        &checkpoint,
                        k_for_checkpoint,
                        batch_size,
                        target,
                        Duration::from_secs(seconds),
                        |lo, hi| verify_range_simd_with_engine(&simd, lo, hi, resolved_vector),
                        |cp, report| {
                            println!(
                                "batch done [{on_batch_log}]: next_start={} total_checked={} batch_count={} max_stop_seen={} elapsed_s={:.2}",
                                cp.next_start, cp.total_checked, report.count, cp.max_stopping_time_seen, cp.elapsed_seconds
                            );
                        },
                    )
                }
            }
            .expect("verification run failed");

            let cp = outcome.checkpoint;
            let rate = if cp.elapsed_seconds > 0.0 {
                cp.total_checked as f64 / cp.elapsed_seconds
            } else {
                0.0
            };
            println!("---");
            println!(
                "Verified [1, {}) -- {} integers, max stopping time {} steps.",
                cp.next_start, cp.total_checked, cp.max_stopping_time_seen
            );
            println!(
                "Cumulative elapsed: {:.2}s, throughput: {:.0} numbers/sec.",
                cp.elapsed_seconds, rate
            );
            if outcome.stopped_on_time_budget {
                println!("Stopped on time budget ({seconds}s). Re-run the same command to resume from the checkpoint.");
            } else {
                println!("Reached target {target}.");
            }
        }
        Commands::Status { checkpoint } => {
            match Checkpoint::load(&checkpoint).expect("failed to read checkpoint") {
                Some(cp) => {
                    let rate = if cp.elapsed_seconds > 0.0 {
                        cp.total_checked as f64 / cp.elapsed_seconds
                    } else {
                        0.0
                    };
                    println!("{cp:#?}");
                    println!("throughput so far: {rate:.0} numbers/sec");
                }
                None => println!("No checkpoint at {checkpoint:?} yet."),
            }
        }
        Commands::CrossCheck { target, k } => {
            println!("Cross-checking naive vs accelerated (k={k}) over [1, {target})...");
            let sieve = Sieve::new(k);
            let naive_start = Instant::now();
            let naive = verify_range_naive(1, target);
            let naive_elapsed = naive_start.elapsed();

            let accel_start = Instant::now();
            let accel = verify_range_accelerated(&sieve, 1, target);
            let accel_elapsed = accel_start.elapsed();

            assert_eq!(naive.count, accel.count, "count mismatch");
            assert_eq!(
                naive.max_stopping_time, accel.max_stopping_time,
                "max stopping time mismatch"
            );

            println!("AGREEMENT CONFIRMED over {} integers.", naive.count);
            println!(
                "naive:       {naive_elapsed:.2?} ({:.0} nums/sec)",
                naive.count as f64 / naive_elapsed.as_secs_f64()
            );
            println!(
                "accelerated: {accel_elapsed:.2?} ({:.0} nums/sec)",
                accel.count as f64 / accel_elapsed.as_secs_f64()
            );
            println!(
                "speedup: {:.1}x",
                naive_elapsed.as_secs_f64() / accel_elapsed.as_secs_f64()
            );
        }
        Commands::CrossCheckSimd {
            target,
            k_simd,
            k_scalar,
            vector,
        } => {
            let resolved_vector = vector.resolve();
            println!(
                "Cross-checking SIMD (k={k_simd}, vector={resolved_vector:?}) vs scalar accelerated (k={k_scalar}) over [1, {target})..."
            );
            let scalar = Sieve::new(k_scalar);
            let simd = SimdSieve::new(k_simd, k_scalar);

            let scalar_start = Instant::now();
            let scalar_report = verify_range_accelerated(&scalar, 1, target);
            let scalar_elapsed = scalar_start.elapsed();

            let simd_start = Instant::now();
            let simd_report = verify_range_simd_with_engine(&simd, 1, target, resolved_vector);
            let simd_elapsed = simd_start.elapsed();

            assert_eq!(scalar_report.count, simd_report.count, "count mismatch");
            assert_eq!(
                scalar_report.max_stopping_time, simd_report.max_stopping_time,
                "max stopping time mismatch"
            );

            println!("AGREEMENT CONFIRMED over {} integers.", scalar_report.count);
            println!(
                "scalar accelerated:    {scalar_elapsed:.2?} ({:.0} nums/sec)",
                scalar_report.count as f64 / scalar_elapsed.as_secs_f64()
            );
            println!(
                "simd (vector={resolved_vector:?}): {simd_elapsed:.2?} ({:.0} nums/sec)",
                simd_report.count as f64 / simd_elapsed.as_secs_f64()
            );
            println!(
                "additional speedup over scalar accelerated: {:.2}x",
                scalar_elapsed.as_secs_f64() / simd_elapsed.as_secs_f64()
            );
        }
        Commands::ServeCoordinator {
            target,
            batch_size,
            bind,
            seconds,
            lease_secs,
        } => {
            use collatz_verifier::coordinator::Coordinator;
            use std::net::TcpListener;
            use std::sync::{Arc, Mutex};
            use std::time::Instant;

            let listener = TcpListener::bind(&bind).expect("failed to bind");
            println!("Coordinator listening on {bind}, target={target}, batch_size={batch_size}");
            let coord = Arc::new(Mutex::new(
                Coordinator::new(target, batch_size)
                    .with_lease(std::time::Duration::from_secs(lease_secs)),
            ));
            let start = Instant::now();
            collatz_verifier::distributed::serve(listener, Arc::clone(&coord), || {
                seconds.is_some_and(|s| start.elapsed().as_secs() >= s)
            });
            let c = coord.lock().unwrap_or_else(|p| p.into_inner());
            let prefix = c.contiguous_verified_prefix();
            let (total_count, max_stop) = c.completed_summary();
            println!("Coordinator stopped. Contiguous verified prefix: [1, {prefix}).");
            println!("Total reported count: {total_count}, max stopping time seen: {max_stop}.");
        }
        Commands::RunWorker { addr, k } => {
            let simd = SimdSieve::new(k, 22);
            println!("Worker starting, connecting to coordinator at {addr}...");
            let total =
                collatz_verifier::distributed::run_worker(&addr, &simd).expect("worker failed");
            println!("Worker done: verified {total} integers, no more work from coordinator.");
        }
    }
}
