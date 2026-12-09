use clap::{Parser, Subcommand};
use collatz_verifier::checkpoint::Checkpoint;
use collatz_verifier::sieve::Sieve;
use collatz_verifier::verify::{run_verification, verify_range_accelerated, verify_range_naive};
use std::path::PathBuf;
use std::time::{Duration, Instant};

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
        } => {
            println!("Building lookup table (k={k})...");
            let build_start = Instant::now();
            let sieve = Sieve::new(k);
            println!(
                "Table built in {:.2?} ({} entries).",
                build_start.elapsed(),
                1u64 << k
            );

            let outcome = run_verification(
                &sieve,
                &checkpoint,
                k,
                batch_size,
                target,
                Duration::from_secs(seconds),
                |cp, report| {
                    println!(
                        "batch done: next_start={} total_checked={} batch_count={} max_stop_seen={} elapsed_s={:.2}",
                        cp.next_start, cp.total_checked, report.count, cp.max_stopping_time_seen, cp.elapsed_seconds
                    );
                },
            )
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
    }
}
