// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

//! Process-wide accounting of outstanding Rust allocator bytes.
//!
//! The standalone executor and scheduler install [`AccountingAllocator`] around their
//! allocators. Library users keep their own global allocator unless they explicitly install this wrapper.
//! Accounting is observational: it never rejects allocations or enforces a memory limit.
//!
//! This counts requested `Layout` bytes, not RSS or memory pool reservations. It excludes
//! allocator fragmentation, retained pages, memory mappings, and allocations made directly
//! by native libraries. Like Comet, updates are batched per thread to reduce contention.

use std::alloc::{GlobalAlloc, Layout};
use std::cell::Cell;
use std::sync::atomic::{AtomicIsize, Ordering};

const SETTLE_THRESHOLD: isize = 64 * 1024;
static BALANCE: AtomicIsize = AtomicIsize::new(0);

thread_local! {
    static LOCAL_DRIFT: ThreadDrift = const { ThreadDrift(Cell::new(0)) };
}

struct ThreadDrift(Cell<isize>);

impl Drop for ThreadDrift {
    fn drop(&mut self) {
        let drift = self.0.replace(0);
        if drift != 0 {
            BALANCE.fetch_add(drift, Ordering::Relaxed);
        }
    }
}

/// Returns the approximate outstanding bytes handed out by the accounting allocator.
///
/// Each live thread can hold less than 64 KiB of unsettled accounting in either direction.
/// Thread exit settles the remainder. Transient negative balances, caused by cross-thread
/// allocations and frees settling out of order, are reported as zero.
pub fn current_balance() -> usize {
    BALANCE.load(Ordering::Relaxed).max(0) as usize
}

fn settle(local_drift: &Cell<isize>, delta: isize) {
    let drift = local_drift.get().wrapping_add(delta);
    if drift.unsigned_abs() >= SETTLE_THRESHOLD as usize {
        local_drift.set(0);
        BALANCE.fetch_add(drift, Ordering::Relaxed);
    } else {
        local_drift.set(drift);
    }
}

#[inline]
fn track(delta: isize) {
    if delta == 0 {
        return;
    }

    if LOCAL_DRIFT
        .try_with(|thread_drift| settle(&thread_drift.0, delta))
        .is_err()
    {
        BALANCE.fetch_add(delta, Ordering::Relaxed);
    }
}

/// Wraps a global allocator with process-wide, thread-batched allocation accounting.
///
/// Allocations are counted only when successful; reallocations count the size difference.
/// Frees are accounted before delegating, and successful reallocations afterwards.
/// All instances share the same balance; install the wrapper only once around the backend.
pub struct AccountingAllocator<Allocator: GlobalAlloc> {
    inner: Allocator,
}

impl<Allocator: GlobalAlloc> AccountingAllocator<Allocator> {
    /// Creates a wrapper without allocating or changing the backend's behavior.
    pub const fn new(inner: Allocator) -> Self {
        Self { inner }
    }
}

unsafe impl<Allocator: GlobalAlloc> GlobalAlloc for AccountingAllocator<Allocator> {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { self.inner.alloc(layout) };
        if !pointer.is_null() {
            track(layout.size() as isize);
        }
        pointer
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { self.inner.alloc_zeroed(layout) };
        if !pointer.is_null() {
            track(layout.size() as isize);
        }
        pointer
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        track(-(layout.size() as isize));
        unsafe { self.inner.dealloc(pointer, layout) };
    }

    unsafe fn realloc(
        &self,
        pointer: *mut u8,
        layout: Layout,
        new_size: usize,
    ) -> *mut u8 {
        let new_pointer = unsafe { self.inner.realloc(pointer, layout, new_size) };
        if !new_pointer.is_null() {
            track(new_size as isize - layout.size() as isize);
        }
        new_pointer
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::alloc::System;
    use std::ptr;
    use std::sync::Mutex;

    static SERIAL: Mutex<()> = Mutex::new(());
    const SIZE: usize = SETTLE_THRESHOLD as usize * 2;

    struct RecordingAllocator {
        balance_at_dealloc: AtomicIsize,
        balance_at_realloc: AtomicIsize,
        fail_realloc: bool,
    }

    impl RecordingAllocator {
        fn new(fail_realloc: bool) -> Self {
            Self {
                balance_at_dealloc: AtomicIsize::new(0),
                balance_at_realloc: AtomicIsize::new(0),
                fail_realloc,
            }
        }
    }

    unsafe impl GlobalAlloc for RecordingAllocator {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            unsafe { System.alloc(layout) }
        }

        unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
            self.balance_at_dealloc
                .store(BALANCE.load(Ordering::Relaxed), Ordering::Relaxed);
            unsafe { System.dealloc(pointer, layout) };
        }

        unsafe fn realloc(
            &self,
            pointer: *mut u8,
            layout: Layout,
            new_size: usize,
        ) -> *mut u8 {
            self.balance_at_realloc
                .store(BALANCE.load(Ordering::Relaxed), Ordering::Relaxed);
            if self.fail_realloc {
                ptr::null_mut()
            } else {
                unsafe { System.realloc(pointer, layout, new_size) }
            }
        }
    }

    struct FailingAllocator;

    unsafe impl GlobalAlloc for FailingAllocator {
        unsafe fn alloc(&self, _layout: Layout) -> *mut u8 {
            ptr::null_mut()
        }

        unsafe fn dealloc(&self, _pointer: *mut u8, _layout: Layout) {}
    }

    struct TeardownAllocation;

    impl Drop for TeardownAllocation {
        fn drop(&mut self) {
            let allocator = AccountingAllocator::new(System);
            let layout = Layout::from_size_align(1024, 8).unwrap();
            let pointer = unsafe { allocator.alloc(layout) };
            assert!(!pointer.is_null());
            unsafe { allocator.dealloc(pointer, layout) };
        }
    }

    thread_local! {
        static TEARDOWN_ALLOCATION: TeardownAllocation = const { TeardownAllocation };
    }

    #[test]
    fn batches_positive_and_negative_deltas() {
        let _guard = SERIAL.lock().unwrap();
        let before = BALANCE.load(Ordering::Relaxed);
        let drift = Cell::new(0);
        settle(&drift, SETTLE_THRESHOLD - 1);
        assert_eq!(drift.get(), SETTLE_THRESHOLD - 1);
        assert_eq!(BALANCE.load(Ordering::Relaxed), before);
        settle(&drift, 1);
        assert_eq!(drift.get(), 0);
        assert_eq!(BALANCE.load(Ordering::Relaxed), before + SETTLE_THRESHOLD);
        settle(&drift, -SETTLE_THRESHOLD + 1);
        assert_eq!(drift.get(), -SETTLE_THRESHOLD + 1);
        settle(&drift, -1);
        assert_eq!(drift.get(), 0);
        assert_eq!(BALANCE.load(Ordering::Relaxed), before);
    }

    #[test]
    fn counts_allocations_and_accounts_before_freeing() {
        let _guard = SERIAL.lock().unwrap();
        let allocator = AccountingAllocator::new(RecordingAllocator::new(false));
        let layout = Layout::from_size_align(SIZE, 64).unwrap();
        let before = current_balance();
        let pointer = unsafe { allocator.alloc(layout) };
        assert!(!pointer.is_null());
        assert_eq!(pointer as usize % layout.align(), 0);
        assert_eq!(current_balance(), before + SIZE);
        unsafe { allocator.dealloc(pointer, layout) };
        assert_eq!(current_balance(), before);
        assert_eq!(
            allocator.inner.balance_at_dealloc.load(Ordering::Relaxed),
            before as isize
        );
    }

    #[test]
    fn counts_zeroed_allocations() {
        let _guard = SERIAL.lock().unwrap();
        let allocator = AccountingAllocator::new(System);
        let layout = Layout::from_size_align(SIZE, 8).unwrap();
        let before = current_balance();
        let pointer = unsafe { allocator.alloc_zeroed(layout) };
        assert!(!pointer.is_null());
        assert_eq!(current_balance(), before + SIZE);
        let bytes = unsafe { std::slice::from_raw_parts(pointer, SIZE) };
        assert!(bytes.iter().all(|byte| *byte == 0));
        unsafe { allocator.dealloc(pointer, layout) };
        assert_eq!(current_balance(), before);
    }

    #[test]
    fn failed_allocations_do_not_change_balance() {
        let _guard = SERIAL.lock().unwrap();
        let allocator = AccountingAllocator::new(FailingAllocator);
        let layout = Layout::from_size_align(SIZE, 8).unwrap();
        let before = current_balance();
        assert!(unsafe { allocator.alloc(layout) }.is_null());
        assert!(unsafe { allocator.alloc_zeroed(layout) }.is_null());
        assert_eq!(current_balance(), before);
    }

    #[test]
    fn realloc_counts_size_differences_after_delegating() {
        let _guard = SERIAL.lock().unwrap();
        let allocator = AccountingAllocator::new(RecordingAllocator::new(false));
        let layout = Layout::from_size_align(SIZE, 8).unwrap();
        let before = current_balance();
        let pointer = unsafe { allocator.alloc(layout) };
        assert!(!pointer.is_null());
        let pointer = unsafe { allocator.realloc(pointer, layout, SIZE * 2) };
        assert!(!pointer.is_null());
        assert_eq!(current_balance(), before + SIZE * 2);
        assert_eq!(
            allocator.inner.balance_at_realloc.load(Ordering::Relaxed),
            (before + SIZE) as isize
        );
        let layout = Layout::from_size_align(SIZE * 2, 8).unwrap();
        let pointer = unsafe { allocator.realloc(pointer, layout, SIZE) };
        assert!(!pointer.is_null());
        assert_eq!(current_balance(), before + SIZE);
        assert_eq!(
            allocator.inner.balance_at_realloc.load(Ordering::Relaxed),
            (before + SIZE * 2) as isize
        );
        let layout = Layout::from_size_align(SIZE, 8).unwrap();
        unsafe { allocator.dealloc(pointer, layout) };
        assert_eq!(current_balance(), before);
    }

    #[test]
    fn failed_realloc_keeps_original_allocation_accounted() {
        let _guard = SERIAL.lock().unwrap();
        let allocator = AccountingAllocator::new(RecordingAllocator::new(true));
        let layout = Layout::from_size_align(SIZE, 8).unwrap();
        let before = current_balance();
        let pointer = unsafe { allocator.alloc(layout) };
        assert!(!pointer.is_null());
        assert!(unsafe { allocator.realloc(pointer, layout, SIZE * 2) }.is_null());
        assert_eq!(current_balance(), before + SIZE);
        unsafe { allocator.dealloc(pointer, layout) };
        assert_eq!(current_balance(), before);
    }

    #[test]
    fn thread_exit_settles_small_allocations() {
        let _guard = SERIAL.lock().unwrap();
        let before = current_balance();
        let pointer = std::thread::spawn(|| {
            let allocator = AccountingAllocator::new(System);
            let layout = Layout::from_size_align(1024, 8).unwrap();
            let pointer = unsafe { allocator.alloc(layout) };
            assert!(!pointer.is_null());
            pointer as usize
        })
        .join()
        .unwrap();
        assert_eq!(current_balance(), before + 1024);
        std::thread::spawn(move || {
            let allocator = AccountingAllocator::new(System);
            let layout = Layout::from_size_align(1024, 8).unwrap();
            unsafe { allocator.dealloc(pointer as *mut u8, layout) };
        })
        .join()
        .unwrap();
        assert_eq!(current_balance(), before);
    }

    #[test]
    fn negative_balances_are_reported_as_zero() {
        let _guard = SERIAL.lock().unwrap();
        let before = BALANCE.load(Ordering::Relaxed);
        BALANCE.store(-1, Ordering::Relaxed);
        assert_eq!(current_balance(), 0);
        BALANCE.store(before, Ordering::Relaxed);
    }

    #[test]
    fn allocations_after_accounting_tls_teardown_do_not_panic() {
        let _guard = SERIAL.lock().unwrap();
        let before = current_balance();
        std::thread::spawn(|| {
            TEARDOWN_ALLOCATION.with(|_| {});
            LOCAL_DRIFT.with(|_| {});
        })
        .join()
        .unwrap();
        assert_eq!(current_balance(), before);
    }
}
