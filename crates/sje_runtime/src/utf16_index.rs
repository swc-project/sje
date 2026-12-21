//! UTF-16 length and index conversion for non-ASCII strings.
//!
//! Strings are stored as UTF-8, so the UTF-16 length of a non-ASCII string and the byte
//! offset of a UTF-16 index need a scan of the string. A loop that reads `length` or
//! one character per index would scan the string again for every call and take
//! quadratic time. For a long non-ASCII string, the heap therefore keeps a small
//! table of positions at every [`CHECKPOINT_STEP`] code units. The table makes the
//! length free and bounds the scan of a lookup to one step. The table is built by the
//! first lookup and lives in a small cache that the garbage collector prunes.

use core::cell::{Cell, RefCell};

use sje_value::StrId;

use crate::heap::{Heap, JsString, STRING_ARENA_MAX_LEN};

/// The distance, in UTF-16 code units, between two entries of a position table.
const CHECKPOINT_STEP: usize = 128;

/// Strings of at most this many bytes are scanned for each lookup, which is as fast as
/// the cache lookup.
const MAX_SCANNED_BYTES: usize = STRING_ARENA_MAX_LEN;

/// The number of position tables that the cache keeps.
const MAX_ENTRIES: usize = 8;

/// Returns the number of UTF-16 code units of `s`.
#[inline]
pub(crate) fn utf16_count(s: &str) -> usize {
    s.bytes()
        .map(|b| usize::from((b as i8) >= -0x40) + usize::from(b >= 0xF0))
        .sum()
}

/// Returns the byte offset of the UTF-16 index `idx` in `s`, and whether `idx` falls
/// between the two halves of a surrogate pair. In that case the offset is that of the
/// pair. An index past the end maps to `s.len()`.
pub(crate) fn utf16_to_byte(s: &str, idx: usize) -> (usize, bool) {
    let mut pos = 0;
    for (byte, ch) in s.char_indices() {
        if pos == idx {
            return (byte, false);
        }
        pos += ch.len_utf16();
        if pos > idx {
            return (byte, true);
        }
    }
    (s.len(), false)
}

/// Positions in one string. Entry `k` is the character that contains the UTF-16 index
/// `k * CHECKPOINT_STEP`, as a byte offset and the UTF-16 index at which it starts.
struct Utf16Index {
    sid: StrId,
    ptr: *const u8,
    len: usize,
    utf16_len: usize,
    checkpoints: Box<[(u32, u32)]>,
}

impl Utf16Index {
    fn build(sid: StrId, js: &JsString) -> Self {
        let mut checkpoints = Vec::with_capacity(js.len() / CHECKPOINT_STEP + 1);
        let mut pos = 0usize;
        let mut next = 0usize;
        for (byte, ch) in js.as_str().char_indices() {
            let end = pos + ch.len_utf16();
            while next < end {
                checkpoints.push((byte as u32, pos as u32));
                next += CHECKPOINT_STEP;
            }
            pos = end;
        }
        Self {
            sid,
            ptr: js.as_bytes().as_ptr(),
            len: js.len(),
            utf16_len: pos,
            checkpoints: checkpoints.into_boxed_slice(),
        }
    }

    /// Returns the byte offset and UTF-16 index of a character start at or before `idx`.
    fn checkpoint(&self, idx: usize) -> (usize, usize) {
        let k = (idx / CHECKPOINT_STEP).min(self.checkpoints.len() - 1);
        let (byte, unit) = self.checkpoints[k];
        (byte as usize, unit as usize)
    }

    /// Returns the byte offset and UTF-16 index of a character start at or before `byte`.
    fn checkpoint_of_byte(&self, byte: usize) -> (usize, usize) {
        let k = self
            .checkpoints
            .partition_point(|&(b, _)| b as usize <= byte)
            .saturating_sub(1);
        let (byte, unit) = self.checkpoints[k];
        (byte as usize, unit as usize)
    }
}

/// Position tables of the long non-ASCII strings that were indexed lately.
#[derive(Default)]
pub(crate) struct Utf16IndexCache {
    entries: RefCell<Vec<Utf16Index>>,
    next_evicted: Cell<usize>,
}

impl Utf16IndexCache {
    fn with<R>(&self, sid: StrId, js: &JsString, f: impl FnOnce(&Utf16Index) -> R) -> R {
        let mut entries = self.entries.borrow_mut();
        let ptr = js.as_bytes().as_ptr();
        let found = entries
            .iter()
            .position(|e| e.sid == sid && e.ptr == ptr && e.len == js.len());
        let i = match found {
            Some(i) => i,
            None if entries.len() < MAX_ENTRIES => {
                entries.push(Utf16Index::build(sid, js));
                entries.len() - 1
            }
            None => {
                let i = self.next_evicted.get() % MAX_ENTRIES;
                self.next_evicted.set(i + 1);
                entries[i] = Utf16Index::build(sid, js);
                i
            }
        };
        f(&entries[i])
    }

    /// Drops the tables of strings that the garbage collector freed.
    pub(crate) fn retain_live(&self, strings: &[Option<JsString>]) {
        self.entries.borrow_mut().retain(|e| {
            strings
                .get(e.sid.index())
                .and_then(Option::as_ref)
                .is_some_and(|js| js.as_bytes().as_ptr() == e.ptr && js.len() == e.len)
        });
    }
}

impl Heap {
    /// Returns the length of the string `sid` in UTF-16 code units.
    #[inline]
    pub fn string_utf16_len(&self, sid: StrId) -> usize {
        let js = self.get_string(sid);
        if js.is_ascii() {
            return js.len();
        }
        if js.len() <= MAX_SCANNED_BYTES {
            return utf16_count(js.as_str());
        }
        self.utf16_index.with(sid, js, |index| index.utf16_len)
    }

    /// Returns the byte offset and UTF-16 index of a character start in the non-ASCII
    /// string `sid` at or before the UTF-16 index `idx`. A scan from there to `idx`
    /// is short.
    pub(crate) fn string_utf16_checkpoint(&self, sid: StrId, idx: usize) -> (usize, usize) {
        let js = self.get_string(sid);
        if js.len() <= MAX_SCANNED_BYTES {
            return (0, 0);
        }
        self.utf16_index
            .with(sid, js, |index| index.checkpoint(idx))
    }

    /// Returns the byte offset of the UTF-16 index `idx` in the string `sid`, and
    /// whether `idx` falls between the two halves of a surrogate pair. In that case the
    /// offset is that of the pair. An index past the end maps to the byte length.
    pub(crate) fn string_utf16_to_byte(&self, sid: StrId, idx: usize) -> (usize, bool) {
        let js = self.get_string(sid);
        if js.is_ascii() {
            return (idx.min(js.len()), false);
        }
        let (byte, unit) = self.string_utf16_checkpoint(sid, idx);
        let (offset, split) = utf16_to_byte(&js.as_str()[byte..], idx - unit);
        (byte + offset, split)
    }

    /// Returns the UTF-16 index of the byte offset `byte`, which must be at a
    /// character start, in the string `sid`.
    pub(crate) fn string_byte_to_utf16(&self, sid: StrId, byte: usize) -> usize {
        let js = self.get_string(sid);
        if js.is_ascii() {
            return byte;
        }
        let (start, unit) = if js.len() <= MAX_SCANNED_BYTES {
            (0, 0)
        } else {
            self.utf16_index
                .with(sid, js, |index| index.checkpoint_of_byte(byte))
        };
        unit + utf16_count(&js.as_str()[start..byte])
    }

    /// Returns the UTF-16 code unit at `idx` of the string `sid`, if any. The string
    /// must not have unpaired surrogates.
    pub(crate) fn string_code_unit_at(&self, sid: StrId, idx: usize) -> Option<u16> {
        let js = self.get_string(sid);
        if js.is_ascii() {
            return js.as_bytes().get(idx).map(|&b| u16::from(b));
        }
        let (byte, unit) = self.string_utf16_checkpoint(sid, idx);
        js.as_str()[byte..].encode_utf16().nth(idx - unit)
    }
}
