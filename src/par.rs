//! Thread control for the CPU stages, and the data-parallel helpers they use
//! (scoped `std` threads).
//!
//! Work is cut into fixed-size blocks that do not depend on the thread count,
//! and per-block results come back in block order, so floating-point sums
//! combined from them are identical however many threads ran.

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

static MAX_THREADS: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    /// A tighter cap for work started from this thread, set by [`with_budget`].
    static BUDGET: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Cap the threads the CPU stages use. `0` (the default) uses every core the
/// machine reports; `1` runs everything on the calling thread. Results do not
/// depend on this setting: work is split the same way however many threads
/// run it.
pub fn set_threads(n: usize) {
    MAX_THREADS.store(n, Ordering::Relaxed);
}

/// Threads the CPU stages will use, after [`set_threads`]. Always 1 on wasm
/// without thread support, where spawning a thread panics.
pub fn threads() -> usize {
    if cfg!(all(target_arch = "wasm32", not(target_feature = "atomics"))) {
        return 1;
    }
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let global = match MAX_THREADS.load(Ordering::Relaxed) {
        0 => cores,
        n => n.min(cores),
    };
    match BUDGET.with(|b| b.get()) {
        0 => global,
        n => n.min(global),
    }
}

/// Run `f` with the stages it calls limited to `n` threads, on this thread
/// only. Used where several stages already run side by side, so their own
/// splitting does not multiply the thread count.
pub(crate) fn with_budget<R>(n: usize, f: impl FnOnce() -> R) -> R {
    let prev = BUDGET.with(|b| b.replace(n.max(1)));
    let out = f();
    BUDGET.with(|b| b.set(prev));
    out
}

/// Run `f(first_index, block)` over `out` in blocks of `block` elements, spread
/// across threads, and return each block's result in block order. Blocks are
/// handed out one at a time, so uneven work balances.
pub(crate) fn map_blocks<T: Send, R: Send>(
    out: &mut [T],
    block: usize,
    f: impl Fn(usize, &mut [T]) -> R + Sync,
) -> Vec<R> {
    let block = block.max(1);
    let count = out.len().div_ceil(block);
    let workers = threads().min(count);
    if workers <= 1 {
        return out
            .chunks_mut(block)
            .enumerate()
            .map(|(k, c)| f(k * block, c))
            .collect();
    }
    let queue = Mutex::new(out.chunks_mut(block).enumerate());
    let results: Vec<Mutex<Option<R>>> = (0..count).map(|_| Mutex::new(None)).collect();
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                loop {
                    let next = queue.lock().unwrap().next();
                    let Some((k, c)) = next else { break };
                    *results[k].lock().unwrap() = Some(f(k * block, c));
                }
            });
        }
    });
    results
        .into_iter()
        .map(|r| r.into_inner().unwrap().expect("every block ran"))
        .collect()
}

/// [`map_blocks`] without a result.
pub(crate) fn for_blocks<T: Send>(out: &mut [T], block: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    map_blocks(out, block, f);
}

/// `f(index, item)` for every item, spread across threads, results in input
/// order. Items are handed out one at a time, so uneven work balances.
pub(crate) fn map<T: Sync, R: Send>(items: &[T], f: impl Fn(usize, &T) -> R + Sync) -> Vec<R> {
    let workers = threads().min(items.len());
    if workers <= 1 {
        return items.iter().enumerate().map(|(i, t)| f(i, t)).collect();
    }
    let next = AtomicUsize::new(0);
    let results: Vec<Mutex<Option<R>>> = items.iter().map(|_| Mutex::new(None)).collect();
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(item) = items.get(i) else { break };
                    *results[i].lock().unwrap() = Some(f(i, item));
                }
            });
        }
    });
    results
        .into_iter()
        .map(|r| r.into_inner().unwrap().expect("every item ran"))
        .collect()
}
