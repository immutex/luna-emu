//! The one lock-acquisition idiom: take the lock, and if a previous holder
//! panicked while holding it, keep going with the guard it left rather than
//! propagating the poison. Every lock site in the workspace used to spell
//! `.lock().unwrap_or_else(|e| e.into_inner())` by hand (~1,100 copies);
//! the policy now lives here, auditable in one place.

/// `lock_or_poison` on a [`std::sync::Mutex`].
pub trait LockOrPoison<T: ?Sized> {
    fn lock_or_poison(&self) -> std::sync::MutexGuard<'_, T>;
}

/// `read_or_poison` / `write_or_poison` on a [`std::sync::RwLock`].
pub trait RwLockOrPoison<T: ?Sized> {
    fn read_or_poison(&self) -> std::sync::RwLockReadGuard<'_, T>;
    fn write_or_poison(&self) -> std::sync::RwLockWriteGuard<'_, T>;
}

impl<T: ?Sized> LockOrPoison<T> for std::sync::Mutex<T> {
    fn lock_or_poison(&self) -> std::sync::MutexGuard<'_, T> {
        self.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl<T: ?Sized> RwLockOrPoison<T> for std::sync::RwLock<T> {
    fn read_or_poison(&self) -> std::sync::RwLockReadGuard<'_, T> {
        self.read().unwrap_or_else(|e| e.into_inner())
    }

    fn write_or_poison(&self) -> std::sync::RwLockWriteGuard<'_, T> {
        self.write().unwrap_or_else(|e| e.into_inner())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Mutex, RwLock};

    #[test]
    fn locks_recover_from_poison() {
        let mutex = Mutex::new(1);
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = mutex.lock_or_poison();
            panic!("poison it");
        }));
        assert!(panicked.is_err());
        *mutex.lock_or_poison() = 2;
        assert_eq!(*mutex.lock_or_poison(), 2);

        let rw = RwLock::new(3);
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = rw.write_or_poison();
            panic!("poison it");
        }));
        assert!(panicked.is_err());
        assert_eq!(*rw.read_or_poison(), 3);
        *rw.write_or_poison() = 4;
        assert_eq!(*rw.read_or_poison(), 4);
    }
}
