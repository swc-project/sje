//! Byte buffers that the results of long string concatenations share.
//!
//! Strings are immutable, so `a + b` may reuse the bytes of `a` when `a` ends at
//! the used end of its buffer and the buffer has room for `b`. The result is a new
//! string over the same buffer, and `a` keeps its own length. Appending to a string
//! in a loop then copies each piece once instead of the whole string every time.
//! A buffer is freed when the garbage collector has swept the last string over it.

use core::mem::MaybeUninit;
use core::ptr::NonNull;

struct SharedStringBuf {
    ptr: NonNull<u8>,
    cap: usize,
    /// Bytes that some string may read. Bytes from `used` to `cap` are free.
    used: usize,
    /// Number of heap strings that point into the buffer.
    live: u32,
}

impl Drop for SharedStringBuf {
    fn drop(&mut self) {
        // SAFETY: `ptr` came from `Box::into_raw` of a boxed slice of `cap` bytes.
        unsafe {
            let slice = core::ptr::slice_from_raw_parts_mut(
                self.ptr.as_ptr().cast::<MaybeUninit<u8>>(),
                self.cap,
            );
            drop(Box::from_raw(slice));
        }
    }
}

/// Registry of the shared buffers of one heap. A string names its buffer by id.
#[derive(Default)]
pub(crate) struct SharedStringBufs {
    bufs: Vec<Option<SharedStringBuf>>,
    free_ids: Vec<u32>,
}

impl SharedStringBufs {
    /// Allocates a buffer of `cap` bytes with one live string and no used bytes.
    pub(crate) fn alloc(&mut self, cap: usize) -> (u32, NonNull<u8>) {
        debug_assert!(cap > 0);
        let boxed = Box::<[MaybeUninit<u8>]>::new_uninit_slice(cap);
        let raw = Box::into_raw(boxed) as *mut u8;
        // SAFETY: `Box::into_raw` of a non-empty boxed slice is non-null.
        let ptr = unsafe { NonNull::new_unchecked(raw) };
        let buf = SharedStringBuf {
            ptr,
            cap,
            used: 0,
            live: 1,
        };
        let id = if let Some(id) = self.free_ids.pop() {
            self.bufs[id as usize] = Some(buf);
            id
        } else {
            let id = u32::try_from(self.bufs.len()).expect("too many shared string buffers");
            self.bufs.push(Some(buf));
            id
        };
        (id, ptr)
    }

    /// Marks the first `used` bytes of buffer `id` as readable.
    pub(crate) fn set_used(&mut self, id: u32, used: usize) {
        let buf = self.bufs[id as usize].as_mut().expect("valid buffer id");
        debug_assert!(used <= buf.cap);
        buf.used = used;
    }

    /// Claims `len` bytes after the used end of buffer `id` for one more string, if
    /// `end` is that used end and the buffer has room. Returns the first claimed byte.
    pub(crate) fn try_extend(
        &mut self,
        id: u32,
        end: *const u8,
        len: usize,
    ) -> Option<NonNull<u8>> {
        let buf = self.bufs[id as usize].as_mut().expect("valid buffer id");
        // SAFETY: `used <= cap`, so the result stays within or at the end of the buffer.
        let used_end = unsafe { buf.ptr.as_ptr().add(buf.used) };
        if !core::ptr::eq(used_end, end) || buf.cap - buf.used < len {
            return None;
        }
        buf.used += len;
        buf.live += 1;
        NonNull::new(used_end)
    }

    /// Drops one string of buffer `id` and frees the buffer after the last one.
    pub(crate) fn release(&mut self, id: u32) {
        let slot = &mut self.bufs[id as usize];
        let buf = slot.as_mut().expect("valid buffer id");
        buf.live -= 1;
        if buf.live == 0 {
            *slot = None;
            self.free_ids.push(id);
        }
    }

    /// Returns the number of buffers that are in use.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.bufs.len() - self.free_ids.len()
    }
}
