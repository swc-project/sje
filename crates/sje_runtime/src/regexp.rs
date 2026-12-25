//! Full ECMAScript RegExp engine with SIMD ASCII prefix acceleration,
//! all modern flags (`d/g/i/m/s/u/v/y`), lookbehind, named/duplicate capture
//! groups, inline modifiers (`(?i:...)`), Unicode property escapes, and `RegExp.escape`.

use std::{borrow::Cow, cell::Cell, sync::Arc};

use rustc_hash::FxHashSet;
use sje_value::{JsValue, ObjId, StrId, simd_str};

use crate::{
    error::{JsError, JsResult},
    exotic::ExoticObject,
    heap::{Heap, JsInvoker, NativeCallSlots, PropKey, PropKind},
    regexp_protocol, regexp_unicode_tables as unicode_tables,
};

/// Parsed RegExp flags bitmask.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RegExpFlags {
    pub has_indices: bool,  // d
    pub global: bool,       // g
    pub ignore_case: bool,  // i
    pub multiline: bool,    // m
    pub dot_all: bool,      // s
    pub unicode: bool,      // u
    pub unicode_sets: bool, // v
    pub sticky: bool,       // y
}

impl RegExpFlags {
    pub fn parse(s: &str) -> JsResult<Self> {
        let mut f = Self::default();
        for ch in s.chars() {
            let slot = match ch {
                'd' => &mut f.has_indices,
                'g' => &mut f.global,
                'i' => &mut f.ignore_case,
                'm' => &mut f.multiline,
                's' => &mut f.dot_all,
                'u' => &mut f.unicode,
                'v' => &mut f.unicode_sets,
                'y' => &mut f.sticky,
                _ => {
                    return Err(JsError::syntax_error(format!(
                        "Invalid regular expression flag '{ch}'"
                    )));
                }
            };
            if *slot {
                return Err(JsError::syntax_error(format!(
                    "Duplicate regular expression flag '{ch}'"
                )));
            }
            *slot = true;
        }
        if f.unicode && f.unicode_sets {
            return Err(JsError::syntax_error(
                "Invalid regular expression flags: 'u' and 'v' cannot both be set",
            ));
        }
        Ok(f)
    }

    pub fn canonical_string(self) -> String {
        let mut out = String::with_capacity(8);
        if self.has_indices {
            out.push('d');
        }
        if self.global {
            out.push('g');
        }
        if self.ignore_case {
            out.push('i');
        }
        if self.multiline {
            out.push('m');
        }
        if self.dot_all {
            out.push('s');
        }
        if self.unicode {
            out.push('u');
        }
        if self.unicode_sets {
            out.push('v');
        }
        if self.sticky {
            out.push('y');
        }
        out
    }
}

/// Active modifier state propagated through AST nodes (supports ES2025 `(?ims-ims:...)`).
#[derive(Clone, Copy, Debug)]
struct ModFlags {
    ignore_case: bool,
    /// The `u` or `v` flag; with `ignore_case`, characters compare by simple case folding.
    unicode: bool,
    multiline: bool,
    dot_all: bool,
}

/// How characters compare under `ignore_case`: the spec's `Canonicalize` for the active flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fold {
    /// Exact comparison.
    Exact,
    /// `i` without `u` or `v`: the single-code-unit uppercase mapping.
    Upper,
    /// `i` with `u` or `v`: simple case folding.
    Simple,
}

impl ModFlags {
    #[inline(always)]
    fn fold(self) -> Fold {
        match (self.ignore_case, self.unicode) {
            (false, _) => Fold::Exact,
            (true, false) => Fold::Upper,
            (true, true) => Fold::Simple,
        }
    }
}

#[derive(Clone, Debug)]
enum CharClassAtom {
    Single(u32),
    /// A one-code-point alternative of `\q{...}`. Class strings only exist with the `v`
    /// flag, so it matches by simple case folding under `i`, like longer class strings.
    StringChar(u32),
    Range(u32, u32),
    Digit(bool), // true = \d, false = \D
    Word(bool),  // true = \w, false = \W
    Space(bool), // true = \s, false = \S
    /// `\p{...}` or `\P{...}`. `unicode_sets` selects the `v`-flag complement semantics
    /// under `i`: the complement of the case-folded set rather than the case-folded
    /// complement.
    UnicodeProp {
        set: UnicodePropSet,
        negated: bool,
        unicode_sets: bool,
    },
    /// A `v`-flag class set expression.
    Expr(Box<ClassExpr>),
}

/// Single code points of a `v`-flag class set expression.
#[derive(Clone, Debug)]
enum ClassExpr {
    Union(Vec<CharClassAtom>),
    /// A nested `[^...]` class.
    Not(Box<ClassExpr>),
    Intersection(Vec<ClassExpr>),
    Subtraction(Box<ClassExpr>, Vec<ClassExpr>),
}

/// A `v`-flag class set operand or expression: code points plus strings whose length is
/// not one.
struct ClassSet {
    chars: ClassExpr,
    strings: Vec<Vec<u32>>,
    /// The static MayContainStrings value.
    may_contain_strings: bool,
}

/// A parsed `v`-flag ClassSetOperand.
enum Operand {
    Char(u32),
    Set(ClassSet),
}

impl Operand {
    fn into_set(self) -> ClassSet {
        match self {
            Self::Char(c) => ClassSet {
                chars: ClassExpr::Union(vec![CharClassAtom::Single(c)]),
                strings: Vec::new(),
                may_contain_strings: false,
            },
            Self::Set(set) => set,
        }
    }
}

/// Code points that a Unicode property escape matches.
#[derive(Clone, Debug)]
enum UnicodePropSet {
    Any,
    /// Union of the tables.
    Tables(Vec<unicode_tables::Ranges>),
}

impl UnicodePropSet {
    fn contains(&self, cp: u32) -> bool {
        match self {
            Self::Any => true,
            Self::Tables(tables) => tables.iter().any(|t| ranges_contain(t, cp)),
        }
    }
}

#[derive(Clone, Debug)]
struct QuantNode {
    body: Box<Node>,
    min: usize,
    max: Option<usize>,
    greedy: bool,
    capture_range: (usize, usize),
    deterministic: bool,
}

#[derive(Clone, Debug)]
enum Node {
    Empty,
    Literal(u32),
    Dot,
    Class {
        negated: bool,
        atoms: Vec<CharClassAtom>,
    },
    AnchorStart,
    AnchorEnd,
    WordBoundary(bool), // true = \b, false = \B
    Seq(Vec<Node>),
    Alt(Vec<Node>),
    Group {
        index: Option<usize>, // Some(1..) for capturing, None for non-capturing
        body: Box<Node>,
        mods: Option<ModFlags>,
    },
    Quant(QuantNode),
    Backref(usize),
    NamedBackref(String),
    Lookahead {
        body: Box<Node>,
        positive: bool,
    },
    Lookbehind {
        body: Box<Node>,
        positive: bool,
    },
    /// A `v`-flag class or property of strings.
    ClassStrings(Box<ClassStrings>),
}

/// The strings and single code points of a `v`-flag class or property of strings.
#[derive(Clone, Debug)]
struct ClassStrings {
    /// Strings of two or more code points, grouped by the simple case folding of their
    /// first code point. The groups are sorted by that key, and each group is sorted
    /// longest first.
    groups: Vec<(u32, Vec<Box<[u32]>>)>,
    singles: CharClassAtom,
    has_empty: bool,
}

/// Compiled ECMAScript regular expression shared behind `Arc`.
#[derive(Clone, Debug)]
pub struct CompiledRegExp {
    pub source: String,
    unpaired_source: Option<Box<[u16]>>,
    pub flags: RegExpFlags,
    root: Node,
    pub num_captures: usize,
    /// Maps each capture group name to all group indices with that name (ES2025 duplicate named groups).
    pub named_groups: Vec<(String, Vec<usize>)>,
    /// Optional literal ASCII prefix for SIMD fast-forward candidate search.
    ascii_prefix: Option<Vec<u8>>,
    /// Whether failed quantifier states can be memoized: no backreference lets a capture
    /// change what the rest of the pattern matches.
    memoizable: bool,
}

/// Result of a single RegExp match execution.
#[derive(Clone, Debug)]
pub struct RegExpMatch {
    /// UTF-16 code-unit offsets `(start, end)` in the input string for group 0 (full match) and 1..=N.
    pub captures: Vec<Option<(usize, usize)>>,
}

/// Exotic payload attached to a JS `RegExp` object.
#[derive(Clone, Debug)]
pub struct RegExpState {
    pub compiled: Arc<CompiledRegExp>,
    /// `[[LegacyFeaturesEnabled]]`: `true` if `%RegExp%` itself was the
    /// `new.target` that created the object. A match by an object without
    /// legacy features invalidates the legacy static properties of `RegExp`,
    /// and `RegExp.prototype.compile` rejects the object.
    pub legacy_features: bool,
}

/// UTF-16 code units, and for `u`/`v` mode the `(u16_offset, code_point)` table, of one
/// non-ASCII string.
#[derive(Debug)]
struct CachedInput {
    str_id: StrId,
    units: Vec<u16>,
    has_surrogates: bool,
    unicode: Option<Vec<(u32, u32)>>,
}

/// The largest raw string, in bytes, that goes to the single scratch slot of
/// [`RegExpInputCache`] instead of the recency list.
const SMALL_INPUT_BYTES: usize = 1024;
/// The number of long non-ASCII strings that [`RegExpInputCache`] keeps.
const LONG_INPUT_SLOTS: usize = 4;

/// Cached [`CachedInput`] entries, so that a loop over a long non-ASCII string does not
/// prepare it again after a RegExp ran on another string.
///
/// Short strings share one scratch slot: they are cheap to prepare again, and they must
/// not push the long string of an enclosing loop out of the cache.
#[derive(Debug, Default)]
pub(crate) struct RegExpInputCache {
    scratch: Option<CachedInput>,
    /// Entries for long strings, least recently used first.
    long: Vec<CachedInput>,
}

impl RegExpInputCache {
    /// Clears cached entries whose backing `StrId` slot was swept by GC.
    #[inline]
    pub(crate) fn invalidate_dead(&mut self, strings: &[Option<crate::heap::JsString>]) {
        let alive = |entry: &CachedInput| {
            strings
                .get(entry.str_id.index())
                .and_then(Option::as_ref)
                .is_some()
        };
        if self.scratch.as_ref().is_some_and(|entry| !alive(entry)) {
            self.scratch = None;
        }
        self.long.retain(alive);
    }

    fn get(&self, str_id: StrId) -> Option<&CachedInput> {
        self.scratch
            .as_ref()
            .filter(|entry| entry.str_id == str_id)
            .or_else(|| self.long.iter().find(|entry| entry.str_id == str_id))
    }

    /// Returns the entry for `str_id` and marks it as the most recently used.
    fn touch(&mut self, str_id: StrId) -> Option<&mut CachedInput> {
        if self.scratch.as_ref().is_some_and(|e| e.str_id == str_id) {
            return self.scratch.as_mut();
        }
        let i = self.long.iter().position(|e| e.str_id == str_id)?;
        let entry = self.long.remove(i);
        self.long.push(entry);
        self.long.last_mut()
    }

    fn insert(&mut self, entry: CachedInput, long: bool) -> &mut CachedInput {
        if !long {
            return self.scratch.insert(entry);
        }
        if self.long.len() == LONG_INPUT_SLOTS {
            self.long.remove(0);
        }
        self.long.push(entry);
        self.long.last_mut().expect("entry just pushed")
    }
}

#[inline]
fn ascii_prefix_len(bytes: &[u8]) -> usize {
    const HIGH_BITS: u64 = 0x8080_8080_8080_8080;
    let mut i = 0;
    for &chunk in bytes.as_chunks::<8>().0 {
        if (u64::from_ne_bytes(chunk) & HIGH_BITS) != 0 {
            while i < bytes.len() && bytes[i] < 0x80 {
                i += 1;
            }
            return i;
        }
        i += 8;
    }
    while i < bytes.len() && bytes[i] < 0x80 {
        i += 1;
    }
    i
}

fn build_utf16_units(raw: &str) -> (Vec<u16>, bool) {
    let bytes = raw.as_bytes();
    let mut units = Vec::with_capacity(bytes.len());
    let mut has_surrogates = false;
    let mut i = 0;
    while i < bytes.len() {
        let run = ascii_prefix_len(&bytes[i..]);
        if run > 0 {
            units.extend(bytes[i..i + run].iter().map(|&b| b as u16));
            i += run;
            continue;
        }
        let ch = raw[i..].chars().next().unwrap();
        let mut buf = [0u16; 2];
        let encoded = ch.encode_utf16(&mut buf);
        if encoded.len() == 2 {
            has_surrogates = true;
        }
        units.extend_from_slice(encoded);
        i += ch.len_utf8();
    }
    (units, has_surrogates)
}

fn build_unicode_table(units: &[u16]) -> Vec<(u32, u32)> {
    assert!(units.len() <= u32::MAX as usize);
    let mut table = Vec::with_capacity(units.len());
    let mut offset = 0u32;
    for decoded in char::decode_utf16(units.iter().copied()) {
        let point = decoded.map_or_else(|err| u32::from(err.unpaired_surrogate()), u32::from);
        table.push((offset, point));
        offset += if point > 0xffff { 2 } else { 1 };
    }
    table
}

/// Ensures the required non-ASCII lookup table for `input_sid` is cached on `heap`.
fn ensure_heap_input_cache(heap: &mut Heap, input_sid: StrId, need_unicode: bool) {
    let js_str = heap.get_string(input_sid);
    if js_str.is_ascii() {
        return;
    }
    let long = js_str.as_str().len() > SMALL_INPUT_BYTES;
    if heap.regexp_input_cache.touch(input_sid).is_none() {
        let (units, has_surrogates) = match heap.unpaired_units(input_sid) {
            Some(units) => (units.to_vec(), true),
            None => build_utf16_units(heap.get_str(input_sid)),
        };
        heap.regexp_input_cache.insert(
            CachedInput {
                str_id: input_sid,
                units,
                has_surrogates,
                unicode: None,
            },
            long,
        );
    }
    let entry = heap
        .regexp_input_cache
        .touch(input_sid)
        .expect("input cache populated");
    if need_unicode && entry.has_surrogates && entry.unicode.is_none() {
        entry.unicode = Some(build_unicode_table(&entry.units));
    }
}

/// Returns a zero-copy `Utf16Input` borrowing from `heap`.
/// Callers must call [`ensure_heap_input_cache`] for `(input_sid, need_unicode)`
/// with no intervening JavaScript execution or GC.
#[inline]
fn borrow_heap_input(heap: &Heap, input_sid: StrId, need_unicode: bool) -> Utf16Input<'_> {
    let js_str = heap.get_string(input_sid);
    let raw = js_str.as_str();
    if js_str.is_ascii() {
        return Utf16Input {
            raw,
            is_ascii: true,
            units: None,
            unicode: None,
            u16_len: raw.len(),
        };
    }
    let entry = heap
        .regexp_input_cache
        .get(input_sid)
        .expect("input cache populated");
    let unicode = if need_unicode && entry.has_surrogates {
        Some(entry.unicode.as_deref().expect("unicode cache populated"))
    } else {
        None
    };
    Utf16Input {
        raw,
        is_ascii: false,
        units: Some(entry.units.as_slice()),
        unicode,
        u16_len: entry.units.len(),
    }
}

#[inline]
fn alloc_heap_input_slice(
    heap: &mut Heap,
    input_sid: StrId,
    need_unicode: bool,
    start: usize,
    end: usize,
) -> StrId {
    if start >= end {
        return heap.well_known.empty;
    }
    let input = borrow_heap_input(heap, input_sid, need_unicode);
    if let Some(units) = input.units {
        let slice = &units[start..end];
        return match String::from_utf16(slice) {
            Ok(s) => heap.alloc_string(s),
            Err(_) => heap.alloc_unpaired_string(slice.into()),
        };
    }
    heap.alloc_string_with_ascii(input.raw[start..end].to_owned(), true)
}

/// Borrowed ASCII / UTF-16 / Unicode view of a JS string for zero-copy matching and slicing.
#[derive(Clone, Copy)]
struct Utf16Input<'a> {
    raw: &'a str,
    is_ascii: bool,
    units: Option<&'a [u16]>,
    unicode: Option<&'a [(u32, u32)]>,
    u16_len: usize,
}

impl<'a> Utf16Input<'a> {
    #[inline(always)]
    fn len(&self) -> usize {
        self.u16_len
    }
}

/// Accumulates replacement output while preserving raw UTF-16 code units until assembly completes.
enum ReplaceOutput {
    Ascii(String),
    Utf16(Vec<u16>),
}

impl ReplaceOutput {
    #[inline]
    fn for_input(input: &Utf16Input<'_>) -> Self {
        if input.is_ascii {
            Self::Ascii(String::with_capacity(input.raw.len()))
        } else {
            Self::Utf16(Vec::with_capacity(input.len()))
        }
    }

    #[inline]
    fn push_input_slice(&mut self, input: &Utf16Input<'_>, start: usize, end: usize) {
        if start >= end {
            return;
        }
        match (self, input.units) {
            (Self::Ascii(out), None) => out.push_str(&input.raw[start..end]),
            (Self::Utf16(out), Some(u)) => out.extend_from_slice(&u[start..end]),
            (Self::Utf16(out), None) => out.extend(input.raw[start..end].encode_utf16()),
            (Self::Ascii(out), Some(u)) => out.push_str(&String::from_utf16_lossy(&u[start..end])),
        }
    }

    #[inline]
    fn push_str(&mut self, s: &str) {
        match self {
            Self::Ascii(out) => out.push_str(s),
            Self::Utf16(out) => out.extend(s.encode_utf16()),
        }
    }

    #[inline]
    fn push_char(&mut self, ch: char) {
        match self {
            Self::Ascii(out) => out.push(ch),
            Self::Utf16(out) => {
                let mut buf = [0u16; 2];
                out.extend_from_slice(ch.encode_utf16(&mut buf));
            }
        }
    }

    #[inline]
    fn allocate(self, heap: &mut Heap) -> StrId {
        match self {
            Self::Ascii(out) => heap.alloc_string(out),
            Self::Utf16(units) => heap.alloc_utf16(&units),
        }
    }
}

impl CompiledRegExp {
    pub fn compile(pattern: &str, flags_str: &str) -> JsResult<Self> {
        Self::compile_pattern(pattern, None, flags_str)
    }

    /// RegExpInitialize converts the pattern before flags. Keep its string
    /// rooted while a user-defined flags conversion can run JavaScript.
    pub(crate) fn from_values(
        heap: &mut Heap,
        inv: &mut dyn JsInvoker,
        pattern: JsValue,
        flags: JsValue,
    ) -> JsResult<Arc<Self>> {
        let pattern = if pattern.is_undefined() {
            heap.well_known.empty
        } else {
            heap.to_string_checked(inv, pattern)?
        };
        let mark = heap.push_gc_root(JsValue::from_str_id(pattern));
        let flags = if flags.is_undefined() {
            Ok(heap.well_known.empty)
        } else {
            heap.to_string_checked(inv, flags)
        };
        heap.truncate_gc_roots(mark);
        Self::compile_pattern(
            heap.get_str(pattern),
            heap.unpaired_units(pattern),
            heap.get_str(flags?),
        )
        .map(Arc::new)
    }

    fn with_flags(&self, flags: &str) -> JsResult<Arc<Self>> {
        Self::compile_pattern(&self.source, self.unpaired_source.as_deref(), flags).map(Arc::new)
    }

    fn compile_pattern(pattern: &str, raw: Option<&[u16]>, flags_str: &str) -> JsResult<Self> {
        let flags = RegExpFlags::parse(flags_str)?;
        let mut parser = Parser::new(pattern, raw, flags);
        let root = parser.parse_alt()?;
        if parser.pos < parser.units.len() {
            return Err(JsError::syntax_error("Unmatched ')' in regular expression"));
        }
        let ascii_prefix = if !flags.ignore_case && !flags.sticky {
            extract_ascii_prefix(&root)
        } else {
            None
        };
        Ok(Self {
            unpaired_source: raw.map(Into::into),
            source: if pattern.is_empty() {
                "(?:)".to_owned()
            } else {
                pattern.to_owned()
            },
            flags,
            memoizable: !contains_backref(&root),
            root,
            num_captures: parser.capture_count,
            named_groups: parser.named_groups,
            ascii_prefix,
        })
    }

    /// Executes the compiled RegExp on `input` starting at UTF-16 code-unit offset `start_u16`.
    pub fn exec_at(&self, input: &str, start_u16: usize) -> Option<RegExpMatch> {
        let is_ascii = simd_str::is_ascii(input.as_bytes());
        let need_unicode = self.flags.unicode || self.flags.unicode_sets;
        let units_buf;
        let unicode_buf;
        let u16_input = if is_ascii {
            Utf16Input {
                raw: input,
                is_ascii: true,
                units: None,
                unicode: None,
                u16_len: input.len(),
            }
        } else {
            let (units, has_surrogates) = build_utf16_units(input);
            units_buf = units;
            let unicode = if need_unicode && has_surrogates {
                unicode_buf = build_unicode_table(&units_buf);
                Some(unicode_buf.as_slice())
            } else {
                None
            };
            Utf16Input {
                raw: input,
                is_ascii: false,
                units: Some(&units_buf),
                unicode,
                u16_len: units_buf.len(),
            }
        };
        self.exec_at_input(&u16_input, start_u16)
    }

    fn exec_at_input(&self, input: &Utf16Input<'_>, start_u16: usize) -> Option<RegExpMatch> {
        let (chars, u16_len) = if input.is_ascii {
            (InputChars::Ascii(input.raw.as_bytes()), input.raw.len())
        } else if let Some(uni) = input.unicode {
            (InputChars::Unicode(uni), input.u16_len)
        } else {
            let units = input.units.expect("utf16 units populated");
            (InputChars::Utf16(units), units.len())
        };
        if start_u16 > u16_len {
            return None;
        }
        let char_len = chars.len();
        let start_char = if start_u16 == u16_len {
            char_len
        } else {
            chars.u16_to_idx(start_u16)
        };

        let mods = ModFlags {
            ignore_case: self.flags.ignore_case,
            unicode: self.flags.unicode || self.flags.unicode_sets,
            multiline: self.flags.multiline,
            dot_all: self.flags.dot_all,
        };

        let mut caps = vec![None; self.num_captures + 1];

        if self.flags.sticky {
            let actual_u16 = if start_char >= char_len {
                u16_len
            } else {
                chars.u16_at(start_char)
            };
            if actual_u16 != start_u16 {
                return None;
            }
            return self
                .match_from(chars, u16_len, start_char, mods, &mut caps)
                .ok()
                .flatten();
        }

        // SIMD ASCII prefix fast-forward when applicable.
        if let Some(ref prefix) = self.ascii_prefix
            && !prefix.is_empty()
            && input.is_ascii
        {
            let bytes = input.raw.as_bytes();
            let mut bpos = start_u16;
            while bpos <= bytes.len() {
                let rel = simd_str::find_bytes(&bytes[bpos..], prefix)?;
                let cand = bpos + rel;
                if let Some(m) = self
                    .match_from(chars, u16_len, cand, mods, &mut caps)
                    .ok()?
                {
                    return Some(m);
                }
                bpos = cand + 1;
            }
            return None;
        }

        for pos in start_char..=char_len {
            if let Some(m) = self.match_from(chars, u16_len, pos, mods, &mut caps).ok()? {
                return Some(m);
            }
        }
        None
    }

    /// Tries to match at `start_char`. `Err` means the attempt used up its step budget,
    /// so the caller gives up on the whole search.
    fn match_from(
        &self,
        chars: InputChars<'_>,
        u16_len: usize,
        start_char: usize,
        mods: ModFlags,
        caps: &mut Vec<Option<(usize, usize)>>,
    ) -> Result<Option<RegExpMatch>, StepLimit> {
        caps.fill(None);
        let mut matcher = Matcher {
            chars,
            u16_len,
            named_groups: &self.named_groups,
            steps: 0,
            max_steps: Matcher::BASE_STEPS + Matcher::STEPS_PER_UNIT * u16_len,
            memo_after: self
                .memoizable
                .then_some(Matcher::MEMO_BASE_STEPS + Matcher::MEMO_STEPS_PER_UNIT * u16_len),
        };
        let Some(end_char) = matcher.eval(&self.root, start_char, mods, caps, false, &Cont::Done)
        else {
            return if matcher.steps > matcher.max_steps {
                Err(StepLimit)
            } else {
                Ok(None)
            };
        };
        let start_u = matcher.idx_to_u16(start_char);
        let end_u = matcher.idx_to_u16(end_char);
        caps[0] = Some((start_u, end_u));
        Ok(Some(RegExpMatch {
            captures: std::mem::take(caps),
        }))
    }
}

fn extract_ascii_prefix(node: &Node) -> Option<Vec<u8>> {
    match node {
        Node::Literal(c) if *c < 128 => Some(vec![*c as u8]),
        Node::Seq(items) => {
            let mut out = Vec::new();
            for item in items {
                if let Node::Literal(c) = item
                    && *c < 128
                {
                    out.push(*c as u8);
                } else {
                    break;
                }
            }
            if out.is_empty() { None } else { Some(out) }
        }
        Node::Group {
            body, mods: None, ..
        } => extract_ascii_prefix(body),
        _ => None,
    }
}

// ============================================================================
// Recursive-Descent RegExp Parser
// ============================================================================

fn parse_decimal_units(units: &[u32]) -> usize {
    let mut val = 0usize;
    for &u in units {
        val = val
            .saturating_mul(10)
            .saturating_add((u - '0' as u32) as usize);
    }
    val
}

/// Counts the capturing groups of a pattern and reports whether any of them is named.
///
/// Annex B decides between a backreference and a legacy escape with these totals,
/// so a group that appears after the escape counts too.
fn scan_capture_groups(units: &[u32], unicode_sets: bool) -> (usize, bool) {
    let at = |i: usize| units.get(i).copied().and_then(char::from_u32);
    let mut count = 0;
    let mut has_named = false;
    let mut class_depth = 0usize;
    let mut i = 0;
    // Without `u` or `v`, `units` holds UTF-16 code units, so a lone surrogate is not a
    // `char`. Treat it as an ordinary character instead of the end of the pattern.
    while i < units.len() {
        match at(i) {
            Some('\\') => i += 1,
            Some('[') if class_depth == 0 || unicode_sets => class_depth += 1,
            Some(']') if class_depth > 0 => class_depth -= 1,
            Some('(') if class_depth == 0 => {
                if at(i + 1) != Some('?') {
                    count += 1;
                } else if at(i + 2) == Some('<') && !matches!(at(i + 3), Some('=' | '!')) {
                    count += 1;
                    has_named = true;
                }
            }
            _ => {}
        }
        i += 1;
    }
    (count, has_named)
}

struct Parser {
    units: Vec<u32>,
    pos: usize,
    flags: RegExpFlags,
    active_mods: ModFlags,
    capture_count: usize,
    /// Number of capturing groups in the whole pattern.
    total_captures: usize,
    /// Whether the pattern has a named capturing group.
    has_named_groups: bool,
    named_groups: Vec<(String, Vec<usize>)>,
    /// The alternatives that contain the cursor, from the outermost
    /// disjunction: `(disjunction id, alternative index)` pairs.
    alt_path: Vec<(usize, usize)>,
    /// The number of disjunctions that the parser has started.
    alt_count: usize,
    /// The name and the `alt_path` of each named capturing group.
    named_group_paths: Vec<(String, Vec<(usize, usize)>)>,
}

impl Parser {
    fn new(pattern: &str, raw: Option<&[u16]>, flags: RegExpFlags) -> Self {
        let units: Vec<u32> = match (raw, flags.unicode || flags.unicode_sets) {
            (None, true) => pattern.chars().map(u32::from).collect(),
            (None, false) => pattern.encode_utf16().map(u32::from).collect(),
            (Some(raw), false) => raw.iter().copied().map(u32::from).collect(),
            (Some(raw), true) => char::decode_utf16(raw.iter().copied())
                .map(|r| r.map_or_else(|err| u32::from(err.unpaired_surrogate()), u32::from))
                .collect(),
        };
        let (total_captures, has_named_groups) = scan_capture_groups(&units, flags.unicode_sets);
        Self {
            units,
            pos: 0,
            flags,
            active_mods: ModFlags {
                ignore_case: flags.ignore_case,
                unicode: flags.unicode || flags.unicode_sets,
                multiline: flags.multiline,
                dot_all: flags.dot_all,
            },
            capture_count: 0,
            total_captures,
            has_named_groups,
            named_groups: Vec::new(),
            alt_path: Vec::new(),
            alt_count: 0,
            named_group_paths: Vec::new(),
        }
    }

    fn peek(&self) -> Option<u32> {
        self.units.get(self.pos).copied()
    }

    fn peek_is(&self, ch: char) -> bool {
        self.peek() == Some(ch as u32)
    }

    fn next(&mut self) -> Option<u32> {
        let u = self.units.get(self.pos).copied()?;
        self.pos += 1;
        Some(u)
    }

    fn units_to_string(&self, units: &[u32]) -> String {
        if self.flags.unicode || self.flags.unicode_sets {
            units.iter().filter_map(|&u| char::from_u32(u)).collect()
        } else {
            let u16s: Vec<u16> = units.iter().map(|&u| u as u16).collect();
            String::from_utf16_lossy(&u16s)
        }
    }

    fn parse_alt(&mut self) -> JsResult<Node> {
        // Only the check of duplicate group names reads `alt_path`.
        let track = self.has_named_groups;
        if track {
            self.alt_path.push((self.alt_count, 0));
            self.alt_count += 1;
        }
        let mut branches = vec![self.parse_seq()?];
        while self.peek_is('|') {
            self.pos += 1;
            if track && let Some(last) = self.alt_path.last_mut() {
                last.1 += 1;
            }
            branches.push(self.parse_seq()?);
        }
        if track {
            self.alt_path.pop();
        }
        if branches.len() == 1 {
            Ok(branches.pop().unwrap())
        } else {
            Ok(Node::Alt(branches))
        }
    }

    fn parse_seq(&mut self) -> JsResult<Node> {
        let mut items = Vec::new();
        while let Some(u) = self.peek() {
            if u == ')' as u32 || u == '|' as u32 {
                break;
            }
            let cap_before = self.capture_count;
            let atom = self.parse_atom()?;
            let cap_after = self.capture_count;
            let quantified = self.parse_quantifier(atom, (cap_before + 1, cap_after))?;
            items.push(quantified);
        }
        if items.is_empty() {
            Ok(Node::Empty)
        } else if items.len() == 1 {
            Ok(items.pop().unwrap())
        } else {
            Ok(Node::Seq(items))
        }
    }

    fn parse_quantifier(&mut self, atom: Node, capture_range: (usize, usize)) -> JsResult<Node> {
        let Some(u) = self.peek() else {
            return Ok(atom);
        };
        let (min, max) = match char::from_u32(u) {
            Some('*') => {
                self.pos += 1;
                (0, None)
            }
            Some('+') => {
                self.pos += 1;
                (1, None)
            }
            Some('?') => {
                self.pos += 1;
                (0, Some(1))
            }
            Some('{') => {
                let save = self.pos;
                if let Some((mn, mx)) = self.try_parse_brace_quant()? {
                    (mn, mx)
                } else {
                    self.pos = save;
                    return Ok(atom);
                }
            }
            _ => return Ok(atom),
        };
        let greedy = if self.peek_is('?') {
            self.pos += 1;
            false
        } else {
            true
        };
        let deterministic = is_deterministic(&atom);
        Ok(Node::Quant(QuantNode {
            body: Box::new(atom),
            min,
            max,
            greedy,
            capture_range,
            deterministic,
        }))
    }

    fn try_parse_brace_quant(&mut self) -> JsResult<Option<(usize, Option<usize>)>> {
        self.pos += 1; // skip '{'
        let start = self.pos;
        while self
            .peek()
            .is_some_and(|u| u < 128 && (u as u8).is_ascii_digit())
        {
            self.pos += 1;
        }
        if self.pos == start {
            return Ok(None);
        }
        let min = parse_decimal_units(&self.units[start..self.pos]);
        if self.peek_is('}') {
            self.pos += 1;
            return Ok(Some((min, Some(min))));
        }
        if !self.peek_is(',') {
            return Ok(None);
        }
        self.pos += 1; // skip ','
        if self.peek_is('}') {
            self.pos += 1;
            return Ok(Some((min, None)));
        }
        let max_start = self.pos;
        while self
            .peek()
            .is_some_and(|u| u < 128 && (u as u8).is_ascii_digit())
        {
            self.pos += 1;
        }
        if self.pos == max_start || !self.peek_is('}') {
            return Ok(None);
        }
        let max = parse_decimal_units(&self.units[max_start..self.pos]);
        self.pos += 1; // skip '}'
        if max < min {
            return Err(JsError::syntax_error(
                "Numbers out of order in {} quantifier",
            ));
        }
        Ok(Some((min, Some(max))))
    }

    fn parse_atom(&mut self) -> JsResult<Node> {
        let u = self.next().unwrap();
        match char::from_u32(u) {
            Some('^') => Ok(Node::AnchorStart),
            Some('$') => Ok(Node::AnchorEnd),
            Some('.') => Ok(Node::Dot),
            Some('\\') => self.parse_escape(),
            Some('[') => self.parse_char_class(),
            Some('(') => self.parse_group(),
            Some(c @ ('*' | '+' | '?')) => Err(JsError::syntax_error(format!(
                "Nothing to repeat before '{c}'"
            ))),
            _ => Ok(Node::Literal(u)),
        }
    }

    fn parse_group(&mut self) -> JsResult<Node> {
        if self.peek_is('?') {
            self.pos += 1;
            match self.peek().and_then(char::from_u32) {
                Some(':') => {
                    self.pos += 1;
                    let body = self.parse_alt()?;
                    self.expect_char(')')?;
                    return Ok(Node::Group {
                        index: None,
                        body: Box::new(body),
                        mods: None,
                    });
                }
                Some('=') => {
                    self.pos += 1;
                    let body = self.parse_alt()?;
                    self.expect_char(')')?;
                    return Ok(Node::Lookahead {
                        body: Box::new(body),
                        positive: true,
                    });
                }
                Some('!') => {
                    self.pos += 1;
                    let body = self.parse_alt()?;
                    self.expect_char(')')?;
                    return Ok(Node::Lookahead {
                        body: Box::new(body),
                        positive: false,
                    });
                }
                Some('<') => {
                    self.pos += 1;
                    match self.peek().and_then(char::from_u32) {
                        Some('=') => {
                            self.pos += 1;
                            let body = self.parse_alt()?;
                            self.expect_char(')')?;
                            return Ok(Node::Lookbehind {
                                body: Box::new(body),
                                positive: true,
                            });
                        }
                        Some('!') => {
                            self.pos += 1;
                            let body = self.parse_alt()?;
                            self.expect_char(')')?;
                            return Ok(Node::Lookbehind {
                                body: Box::new(body),
                                positive: false,
                            });
                        }
                        _ => {
                            let name = self.parse_group_name()?;
                            self.capture_count += 1;
                            let idx = self.capture_count;
                            self.add_named_group(name, idx)?;
                            let body = self.parse_alt()?;
                            self.expect_char(')')?;
                            return Ok(Node::Group {
                                index: Some(idx),
                                body: Box::new(body),
                                mods: None,
                            });
                        }
                    }
                }
                // ES2025 inline modifier groups: `(?ims-ims:...)`
                Some('i' | 'm' | 's' | '-') => {
                    let prev_mods = self.active_mods;
                    let mut mods = prev_mods;
                    let mut setting = true;
                    let mut seen_colon = false;
                    while let Some(mc) = self.peek().and_then(char::from_u32) {
                        match mc {
                            'i' => {
                                self.pos += 1;
                                mods.ignore_case = setting;
                            }
                            'm' => {
                                self.pos += 1;
                                mods.multiline = setting;
                            }
                            's' => {
                                self.pos += 1;
                                mods.dot_all = setting;
                            }
                            '-' if setting => {
                                self.pos += 1;
                                setting = false;
                            }
                            ':' => {
                                self.pos += 1;
                                seen_colon = true;
                                break;
                            }
                            _ => {
                                return Err(JsError::syntax_error(
                                    "Invalid inline modifier group in regular expression",
                                ));
                            }
                        }
                    }
                    if !seen_colon {
                        return Err(JsError::syntax_error(
                            "Invalid inline modifier group in regular expression",
                        ));
                    }
                    self.active_mods = mods;
                    let body = self.parse_alt();
                    self.active_mods = prev_mods;
                    let body = body?;
                    self.expect_char(')')?;
                    return Ok(Node::Group {
                        index: None,
                        body: Box::new(body),
                        mods: Some(mods),
                    });
                }
                _ => {
                    return Err(JsError::syntax_error("Invalid group in regular expression"));
                }
            }
        }
        self.capture_count += 1;
        let idx = self.capture_count;
        let body = self.parse_alt()?;
        self.expect_char(')')?;
        Ok(Node::Group {
            index: Some(idx),
            body: Box::new(body),
            mods: None,
        })
    }

    fn parse_group_name(&mut self) -> JsResult<String> {
        let mut units = Vec::new();
        while let Some(u) = self.next() {
            if u == '>' as u32 {
                if units.is_empty() {
                    return Err(JsError::syntax_error("Empty capture group name"));
                }
                return Ok(self.units_to_string(&units));
            }
            units.push(u);
        }
        Err(JsError::syntax_error("Unterminated capture group name"))
    }

    fn expect_char(&mut self, expected: char) -> JsResult<()> {
        if self.next() == Some(expected as u32) {
            Ok(())
        } else {
            Err(JsError::syntax_error(format!(
                "Unterminated group: expected '{expected}'"
            )))
        }
    }

    fn parse_escape(&mut self) -> JsResult<Node> {
        let Some(u) = self.next() else {
            return Err(JsError::syntax_error("Trailing backslash in RegExp"));
        };
        match char::from_u32(u) {
            Some('b') => Ok(Node::WordBoundary(true)),
            Some('B') => Ok(Node::WordBoundary(false)),
            Some('d') => Ok(Node::Class {
                negated: false,
                atoms: vec![CharClassAtom::Digit(true)],
            }),
            Some('D') => Ok(Node::Class {
                negated: false,
                atoms: vec![CharClassAtom::Digit(false)],
            }),
            Some('w') => Ok(Node::Class {
                negated: false,
                atoms: vec![CharClassAtom::Word(true)],
            }),
            Some('W') => Ok(Node::Class {
                negated: false,
                atoms: vec![CharClassAtom::Word(false)],
            }),
            Some('s') => Ok(Node::Class {
                negated: false,
                atoms: vec![CharClassAtom::Space(true)],
            }),
            Some('S') => Ok(Node::Class {
                negated: false,
                atoms: vec![CharClassAtom::Space(false)],
            }),
            Some(c @ ('p' | 'P')) if self.is_unicode() => {
                match self.parse_property_escape(c == 'P')? {
                    PropertyEscape::Chars(atom) => Ok(Node::Class {
                        negated: false,
                        atoms: vec![atom],
                    }),
                    PropertyEscape::Strings { singles, strings } => {
                        Ok(class_strings(singles, strings))
                    }
                }
            }
            Some('k') if self.peek_is('<') && (self.is_unicode() || self.has_named_groups) => {
                self.pos += 1;
                let name = self.parse_group_name()?;
                Ok(Node::NamedBackref(name))
            }
            Some('1'..='9') => {
                let start = self.pos - 1;
                let mut end = self.pos;
                while self
                    .units
                    .get(end)
                    .is_some_and(|&d| (u32::from(b'0')..=u32::from(b'9')).contains(&d))
                {
                    end += 1;
                }
                let n = parse_decimal_units(&self.units[start..end]);
                if n <= self.total_captures {
                    self.pos = end;
                    return Ok(Node::Backref(n));
                }
                if self.is_unicode() {
                    return Err(JsError::syntax_error(
                        "Backreference to a nonexistent capturing group",
                    ));
                }
                // Annex B: a decimal escape that exceeds the number of groups
                // is a legacy octal or identity escape.
                Ok(Node::Literal(self.decode_char_escape(u, false)?))
            }
            _ => Ok(Node::Literal(self.decode_char_escape(u, false)?)),
        }
    }

    /// Records the named capturing group `name` with index `idx`. Two groups
    /// can have the same name only when they are in different alternatives
    /// of one disjunction, so that at most one of them can participate in a
    /// match.
    fn add_named_group(&mut self, name: String, idx: usize) -> JsResult<()> {
        let path = self.alt_path.clone();
        // Two paths are exclusive when they first differ in the alternative
        // of one disjunction.
        let exclusive = |other: &[(usize, usize)]| {
            path.iter()
                .zip(other)
                .find(|(a, b)| a != b)
                .is_some_and(|((id_a, _), (id_b, _))| id_a == id_b)
        };
        if self
            .named_group_paths
            .iter()
            .any(|(n, other)| *n == name && !exclusive(other))
        {
            return Err(JsError::syntax_error("Duplicate capture group name"));
        }
        if let Some(entry) = self.named_groups.iter_mut().find(|(n, _)| *n == name) {
            entry.1.push(idx);
        } else {
            self.named_groups.push((name.clone(), vec![idx]));
        }
        self.named_group_paths.push((name, path));
        Ok(())
    }

    fn is_unicode(&self) -> bool {
        self.flags.unicode || self.flags.unicode_sets
    }

    /// Decodes the character escape whose first unit after `\` is `u`.
    ///
    /// Without the `u` or `v` flag, Annex B semantics apply: `\0`-`\7` start a legacy
    /// octal escape, and `\c` that is not followed by a control letter is a literal
    /// backslash (the `c` is read again as the next atom).
    fn decode_char_escape(&mut self, u: u32, in_class: bool) -> JsResult<u32> {
        match char::from_u32(u) {
            Some('n') => Ok('\n' as u32),
            Some('r') => Ok('\r' as u32),
            Some('t') => Ok('\t' as u32),
            Some('f') => Ok('\x0C' as u32),
            Some('v') => Ok('\x0B' as u32),
            Some(c @ '0'..='7') if !self.is_unicode() => {
                let max_digits = if c <= '3' { 3 } else { 2 };
                let mut val = u - u32::from(b'0');
                let mut digits = 1;
                while digits < max_digits
                    && let Some(d) = self
                        .peek()
                        .filter(|d| (u32::from(b'0')..=u32::from(b'7')).contains(d))
                {
                    val = val * 8 + (d - u32::from(b'0'));
                    self.pos += 1;
                    digits += 1;
                }
                Ok(val)
            }
            Some('0') => Ok(0),
            Some('c') => {
                let control = self.peek().and_then(char::from_u32).filter(|ch| {
                    ch.is_ascii_alphabetic()
                        || (in_class && !self.is_unicode() && (ch.is_ascii_digit() || *ch == '_'))
                });
                if let Some(ch) = control {
                    self.pos += 1;
                    Ok(u32::from(ch) % 32)
                } else if self.is_unicode() {
                    Err(JsError::syntax_error("Invalid control escape in RegExp"))
                } else {
                    // Leave `c` to be read as the next atom.
                    self.pos -= 1;
                    Ok(u32::from(b'\\'))
                }
            }
            Some('x') => Ok(self.try_read_hex(2).unwrap_or('x' as u32)),
            Some('u') => {
                if self.peek_is('{') && (self.flags.unicode || self.flags.unicode_sets) {
                    let hex = self.parse_braced_ident()?;
                    let cp = u32::from_str_radix(&hex, 16)
                        .map_err(|_| JsError::syntax_error("Invalid Unicode escape"))?;
                    if cp > 0x10_FFFF {
                        return Err(JsError::syntax_error("Invalid Unicode code point"));
                    }
                    Ok(cp)
                } else if let Some(val) = self.try_read_hex(4) {
                    if (self.flags.unicode || self.flags.unicode_sets)
                        && (0xD800..=0xDBFF).contains(&val)
                        && self.units.get(self.pos) == Some(&('\\' as u32))
                        && self.units.get(self.pos + 1) == Some(&('u' as u32))
                    {
                        let save = self.pos;
                        self.pos += 2;
                        if let Some(low) = self.try_read_hex(4)
                            && (0xDC00..=0xDFFF).contains(&low)
                        {
                            let cp = 0x10000 + (((val - 0xD800) << 10) | (low - 0xDC00));
                            return Ok(cp);
                        }
                        self.pos = save;
                    }
                    Ok(val)
                } else {
                    Ok('u' as u32)
                }
            }
            _ => Ok(u),
        }
    }

    fn try_read_hex(&mut self, count: usize) -> Option<u32> {
        if self.pos + count > self.units.len() {
            return None;
        }
        let mut val = 0u32;
        for &u in &self.units[self.pos..self.pos + count] {
            let d = char::from_u32(u)?.to_digit(16)?;
            val = (val << 4) | d;
        }
        self.pos += count;
        Some(val)
    }

    fn parse_braced_ident(&mut self) -> JsResult<String> {
        self.expect_char('{')?;
        let mut units = Vec::new();
        while let Some(u) = self.next() {
            if u == '}' as u32 {
                return Ok(self.units_to_string(&units));
            }
            units.push(u);
        }
        Err(JsError::syntax_error("Unterminated '{...}' escape"))
    }

    /// Parses the `{...}` part of `\p{...}` or `\P{...}`.
    fn parse_property_escape(&mut self, negated: bool) -> JsResult<PropertyEscape> {
        let text = self.parse_braced_ident()?;
        let invalid = || JsError::syntax_error(format!("Invalid property name '{text}'"));
        let (name, value) = match text.split_once('=') {
            Some((name, value)) => (Some(name), value),
            None => (None, text.as_str()),
        };
        let is_name_char = |c: char| c.is_ascii_alphabetic() || c == '_';
        if value.is_empty()
            || !value.chars().all(|c| is_name_char(c) || c.is_ascii_digit())
            || name.is_some_and(|n| n.is_empty() || !n.chars().all(is_name_char))
        {
            return Err(invalid());
        }
        let set = match name {
            Some("General_Category" | "gc") => general_category(value),
            Some("Script" | "sc") => {
                lookup(unicode_tables::SCRIPT, value).map(|t| UnicodePropSet::Tables(vec![t]))
            }
            Some("Script_Extensions" | "scx") => lookup(unicode_tables::SCRIPT_EXTENSIONS, value)
                .map(|t| UnicodePropSet::Tables(vec![t])),
            Some(_) => None,
            None if value == "Any" => Some(UnicodePropSet::Any),
            None => general_category(value).or_else(|| {
                lookup(unicode_tables::BINARY, value).map(|t| UnicodePropSet::Tables(vec![t]))
            }),
        };
        if let Some(set) = set {
            return Ok(PropertyEscape::Chars(CharClassAtom::UnicodeProp {
                set,
                negated,
                unicode_sets: self.flags.unicode_sets,
            }));
        }
        if name.is_none()
            && self.flags.unicode_sets
            && !negated
            && let Some(escape) = string_property(value)
        {
            return Ok(escape);
        }
        Err(invalid())
    }

    fn parse_char_class(&mut self) -> JsResult<Node> {
        let negated = if self.peek_is('^') {
            self.pos += 1;
            true
        } else {
            false
        };
        if self.flags.unicode_sets {
            let set = self.parse_class_set_contents(negated)?;
            if set.strings.is_empty() {
                return Ok(Node::Class {
                    negated: false,
                    atoms: vec![CharClassAtom::Expr(Box::new(set.chars))],
                });
            }
            return Ok(class_strings(
                CharClassAtom::Expr(Box::new(set.chars)),
                set.strings,
            ));
        }
        let mut atoms = Vec::new();
        while let Some(u) = self.peek() {
            if u == ']' as u32 {
                self.pos += 1;
                return Ok(Node::Class { negated, atoms });
            }
            let atom = self.parse_class_atom()?;
            let is_range = self.peek_is('-')
                && self
                    .units
                    .get(self.pos + 1)
                    .is_some_and(|&nu| nu != ']' as u32);
            if !is_range {
                atoms.push(atom);
                continue;
            }
            self.pos += 1;
            let hi_atom = self.parse_class_atom()?;
            match (atom, hi_atom) {
                (CharClassAtom::Single(lo), CharClassAtom::Single(hi)) => {
                    if hi < lo {
                        return Err(JsError::syntax_error(
                            "Range out of order in character class",
                        ));
                    }
                    atoms.push(CharClassAtom::Range(lo, hi));
                }
                _ if self.is_unicode() => {
                    return Err(JsError::syntax_error(
                        "Invalid character class range with a class escape",
                    ));
                }
                // Annex B `CharacterRangeOrUnion`: a range with a class escape
                // at either end is the union of both ends and `-`.
                (lo_atom, hi_atom) => {
                    atoms.push(lo_atom);
                    atoms.push(CharClassAtom::Single('-' as u32));
                    atoms.push(hi_atom);
                }
            }
        }
        Err(JsError::syntax_error("Unterminated character class"))
    }

    /// Returns whether the two units at the cursor are `op` twice, such as `&&`.
    fn peek_double(&self, op: char) -> bool {
        self.peek_is(op) && self.units.get(self.pos + 1) == Some(&(op as u32))
    }

    /// Parses `v`-flag ClassContents after `[` or `[^`, through the closing `]`.
    fn parse_class_set_contents(&mut self, negated: bool) -> JsResult<ClassSet> {
        let unterminated = || JsError::syntax_error("Unterminated character class");
        let invalid = || JsError::syntax_error("Invalid set operation in character class");
        let ic = self.active_mods.ignore_case;
        if self.peek_is(']') {
            self.pos += 1;
            let empty = ClassExpr::Union(Vec::new());
            return Ok(ClassSet {
                chars: if negated {
                    ClassExpr::Not(Box::new(empty))
                } else {
                    empty
                },
                strings: Vec::new(),
                may_contain_strings: false,
            });
        }
        let first = self.parse_class_set_operand()?;
        let result = if self.peek_double('&') || self.peek_double('-') {
            let op = self.units[self.pos];
            let mut acc = first.into_set();
            let mut operands = Vec::new();
            loop {
                if self.peek_is(']') {
                    break;
                }
                if !(self.units.get(self.pos) == Some(&op)
                    && self.units.get(self.pos + 1) == Some(&op))
                {
                    return Err(invalid());
                }
                self.pos += 2;
                if op == '&' as u32 && self.peek_is('&') {
                    return Err(invalid());
                }
                let operand = self.parse_class_set_operand()?.into_set();
                operands.push(operand);
            }
            if op == '&' as u32 {
                let mut ops = vec![acc.chars];
                for o in &operands {
                    acc.strings
                        .retain(|s| o.strings.iter().any(|t| strings_equal(s, t, ic)));
                }
                acc.may_contain_strings &= operands.iter().all(|o| o.may_contain_strings);
                ops.extend(operands.into_iter().map(|o| o.chars));
                ClassSet {
                    chars: ClassExpr::Intersection(ops),
                    strings: acc.strings,
                    may_contain_strings: acc.may_contain_strings,
                }
            } else {
                for o in &operands {
                    acc.strings
                        .retain(|s| !o.strings.iter().any(|t| strings_equal(s, t, ic)));
                }
                ClassSet {
                    chars: ClassExpr::Subtraction(
                        Box::new(acc.chars),
                        operands.into_iter().map(|o| o.chars).collect(),
                    ),
                    strings: acc.strings,
                    may_contain_strings: acc.may_contain_strings,
                }
            }
        } else {
            // ClassUnion: operands and ranges.
            let mut atoms = Vec::new();
            let mut strings: Vec<Vec<u32>> = Vec::new();
            let mut may_contain_strings = false;
            let mut operand = first;
            loop {
                match operand {
                    Operand::Char(lo) if self.peek_is('-') && !self.peek_double('-') => {
                        self.pos += 1;
                        let Operand::Char(hi) = self.parse_class_set_operand()? else {
                            return Err(invalid());
                        };
                        if hi < lo {
                            return Err(JsError::syntax_error(
                                "Range out of order in character class",
                            ));
                        }
                        atoms.push(CharClassAtom::Range(lo, hi));
                    }
                    Operand::Char(c) => atoms.push(CharClassAtom::Single(c)),
                    Operand::Set(set) => {
                        may_contain_strings |= set.may_contain_strings;
                        for s in set.strings {
                            if !strings.contains(&s) {
                                strings.push(s);
                            }
                        }
                        atoms.push(match set.chars {
                            ClassExpr::Union(mut inner) if inner.len() == 1 => inner.pop().unwrap(),
                            chars => CharClassAtom::Expr(Box::new(chars)),
                        });
                    }
                }
                if self.peek_is(']') {
                    break;
                }
                if self.peek().is_none() {
                    return Err(unterminated());
                }
                if self.peek_double('&') || self.peek_double('-') {
                    return Err(invalid());
                }
                operand = self.parse_class_set_operand()?;
            }
            ClassSet {
                chars: ClassExpr::Union(atoms),
                strings,
                may_contain_strings,
            }
        };
        self.pos += 1; // `]`
        if negated {
            if result.may_contain_strings {
                return Err(JsError::syntax_error(
                    "Negated character class may contain strings",
                ));
            }
            return Ok(ClassSet {
                chars: ClassExpr::Not(Box::new(result.chars)),
                strings: Vec::new(),
                may_contain_strings: false,
            });
        }
        Ok(result)
    }

    /// Parses one `v`-flag ClassSetOperand (or the first character of a range).
    fn parse_class_set_operand(&mut self) -> JsResult<Operand> {
        let Some(u) = self.next() else {
            return Err(JsError::syntax_error("Unterminated character class"));
        };
        let invalid = || JsError::syntax_error("Invalid character in character class");
        match char::from_u32(u) {
            Some('[') => {
                let negated = if self.peek_is('^') {
                    self.pos += 1;
                    true
                } else {
                    false
                };
                Ok(Operand::Set(self.parse_class_set_contents(negated)?))
            }
            Some('\\') => {
                let Some(eu) = self.next() else {
                    return Err(JsError::syntax_error(
                        "Trailing backslash in character class",
                    ));
                };
                let ec = char::from_u32(eu);
                let class_escape = |atom| {
                    Ok(Operand::Set(ClassSet {
                        chars: ClassExpr::Union(vec![atom]),
                        strings: Vec::new(),
                        may_contain_strings: false,
                    }))
                };
                match ec {
                    Some('d') => class_escape(CharClassAtom::Digit(true)),
                    Some('D') => class_escape(CharClassAtom::Digit(false)),
                    Some('w') => class_escape(CharClassAtom::Word(true)),
                    Some('W') => class_escape(CharClassAtom::Word(false)),
                    Some('s') => class_escape(CharClassAtom::Space(true)),
                    Some('S') => class_escape(CharClassAtom::Space(false)),
                    Some(c @ ('p' | 'P')) => match self.parse_property_escape(c == 'P')? {
                        PropertyEscape::Chars(atom) => class_escape(atom),
                        PropertyEscape::Strings { singles, strings } => {
                            Ok(Operand::Set(ClassSet {
                                chars: ClassExpr::Union(vec![singles]),
                                strings,
                                may_contain_strings: true,
                            }))
                        }
                    },
                    Some('q') if self.peek_is('{') => {
                        self.pos += 1;
                        self.parse_class_string_disjunction().map(Operand::Set)
                    }
                    Some('b') => Ok(Operand::Char(0x08)),
                    Some(
                        c @ ('&' | '-' | '!' | '#' | '%' | ',' | ':' | ';' | '<' | '=' | '>' | '@'
                        | '`' | '~'),
                    ) => Ok(Operand::Char(c as u32)),
                    _ => Ok(Operand::Char(self.decode_char_escape(eu, true)?)),
                }
            }
            Some('(' | ')' | ']' | '{' | '}' | '/' | '-' | '|') => Err(invalid()),
            Some(
                c @ ('&' | '!' | '#' | '$' | '%' | '*' | '+' | ',' | '.' | ':' | ';' | '<' | '='
                | '>' | '?' | '@' | '^' | '`' | '~'),
            ) if self.peek_is(c) => Err(invalid()),
            _ => Ok(Operand::Char(u)),
        }
    }

    /// Parses the body of `\q{...}` after `{`.
    fn parse_class_string_disjunction(&mut self) -> JsResult<ClassSet> {
        let mut singles = Vec::new();
        let mut strings: Vec<Vec<u32>> = Vec::new();
        let mut current = Vec::new();
        loop {
            let Some(u) = self.peek() else {
                return Err(JsError::syntax_error("Unterminated '\\q{...}' escape"));
            };
            if u == '|' as u32 || u == '}' as u32 {
                self.pos += 1;
                let s = std::mem::take(&mut current);
                if s.len() == 1 {
                    singles.push(CharClassAtom::StringChar(s[0]));
                } else if !strings.contains(&s) {
                    strings.push(s);
                }
                if u == '}' as u32 {
                    break;
                }
                continue;
            }
            match self.parse_class_set_operand()? {
                Operand::Char(c) => current.push(c),
                Operand::Set(_) => {
                    return Err(JsError::syntax_error(
                        "Invalid character in '\\q{...}' escape",
                    ));
                }
            }
        }
        let may_contain_strings = !strings.is_empty();
        Ok(ClassSet {
            chars: ClassExpr::Union(singles),
            strings,
            may_contain_strings,
        })
    }

    fn parse_class_atom(&mut self) -> JsResult<CharClassAtom> {
        let u = self.next().unwrap();
        if u == '\\' as u32 {
            let Some(eu) = self.next() else {
                return Err(JsError::syntax_error(
                    "Trailing backslash in character class",
                ));
            };
            match char::from_u32(eu) {
                Some('d') => Ok(CharClassAtom::Digit(true)),
                Some('D') => Ok(CharClassAtom::Digit(false)),
                Some('w') => Ok(CharClassAtom::Word(true)),
                Some('W') => Ok(CharClassAtom::Word(false)),
                Some('s') => Ok(CharClassAtom::Space(true)),
                Some('S') => Ok(CharClassAtom::Space(false)),
                Some('b') => Ok(CharClassAtom::Single('\x08' as u32)),
                Some(ec @ ('p' | 'P')) if self.is_unicode() => {
                    match self.parse_property_escape(ec == 'P')? {
                        PropertyEscape::Chars(atom) => Ok(atom),
                        PropertyEscape::Strings { .. } => Err(JsError::syntax_error(
                            "Properties of strings are not supported in character classes",
                        )),
                    }
                }
                _ => Ok(CharClassAtom::Single(self.decode_char_escape(eu, true)?)),
            }
        } else {
            Ok(CharClassAtom::Single(u))
        }
    }
}

// ============================================================================
// Backtracking Matcher
// ============================================================================

#[derive(Clone, Copy)]
enum InputChars<'a> {
    Ascii(&'a [u8]),
    Utf16(&'a [u16]),
    Unicode(&'a [(u32, u32)]),
}

impl<'a> InputChars<'a> {
    #[inline(always)]
    fn len(self) -> usize {
        match self {
            Self::Ascii(b) => b.len(),
            Self::Utf16(u) => u.len(),
            Self::Unicode(v) => v.len(),
        }
    }

    #[inline(always)]
    fn unit_at(self, idx: usize) -> u32 {
        match self {
            Self::Ascii(b) => b[idx] as u32,
            Self::Utf16(u) => u[idx] as u32,
            Self::Unicode(v) => v[idx].1,
        }
    }

    #[inline(always)]
    fn u16_at(self, idx: usize) -> usize {
        match self {
            Self::Ascii(_) | Self::Utf16(_) => idx,
            Self::Unicode(v) => v[idx].0 as usize,
        }
    }

    #[inline]
    fn u16_to_idx(self, u16_off: usize) -> usize {
        match self {
            Self::Ascii(b) => u16_off.min(b.len()),
            Self::Utf16(u) => u16_off.min(u.len()),
            Self::Unicode(v) => v
                .binary_search_by_key(&(u16_off as u32), |&(u, _)| u)
                .unwrap_or_else(|i| i),
        }
    }
}

/// Returns whether `node` contains a numbered or named backreference.
fn contains_backref(node: &Node) -> bool {
    match node {
        Node::Backref(_) | Node::NamedBackref(_) => true,
        Node::Seq(items) | Node::Alt(items) => items.iter().any(contains_backref),
        Node::Group { body, .. } | Node::Lookahead { body, .. } | Node::Lookbehind { body, .. } => {
            contains_backref(body)
        }
        Node::Quant(quant) => contains_backref(&quant.body),
        Node::Empty
        | Node::Literal(_)
        | Node::Dot
        | Node::Class { .. }
        | Node::AnchorStart
        | Node::AnchorEnd
        | Node::WordBoundary(_)
        | Node::ClassStrings(_) => false,
    }
}

fn is_deterministic(node: &Node) -> bool {
    match node {
        Node::Empty
        | Node::Literal(_)
        | Node::Dot
        | Node::Class { .. }
        | Node::AnchorStart
        | Node::AnchorEnd
        | Node::WordBoundary(_)
        | Node::Backref(_)
        | Node::NamedBackref(_)
        // Lookarounds are atomic in ECMA-262 and never backtrack internally.
        | Node::Lookahead { .. }
        | Node::Lookbehind { .. } => true,
        Node::Seq(items) => items.iter().all(is_deterministic),
        Node::Group { body, .. } => is_deterministic(body),
        Node::Alt(_) | Node::Quant(_) | Node::ClassStrings(_) => false,
    }
}

/// Stack-allocated continuation chain for backtracking across groups and alternations.
#[derive(Clone, Copy)]
enum Cont<'a, 'b> {
    Done,
    Seq {
        items: &'a [Node],
        mods: ModFlags,
        next: &'b Cont<'a, 'b>,
    },
    CloseGroup {
        index: usize,
        start_pos: usize,
        next: &'b Cont<'a, 'b>,
    },
}

/// Explicit heap-allocated continuation frame for bounded-stack quantified backtracking.
#[derive(Clone, Copy)]
enum ContFrame<'ast> {
    Seq {
        items: &'ast [Node],
        mods: ModFlags,
    },
    CloseGroup {
        index: usize,
        start_pos: usize,
    },
    QuantStep {
        quant: &'ast QuantNode,
        count: usize,
        prev_pos: usize,
        mods: ModFlags,
    },
}

enum ContUndo<'ast> {
    Pushed,
    Popped(ContFrame<'ast>),
}

enum Choice<'ast> {
    /// Remaining end positions of a `Node::ClassStrings`, in reverse order of priority.
    Ends {
        ends: Vec<usize>,
        cont_trail_len: usize,
        cap_trail_len: usize,
    },
    Alt {
        branches: &'ast [Node],
        pos: usize,
        mods: ModFlags,
        cont_trail_len: usize,
        cap_trail_len: usize,
    },
    QuantExit {
        pos: usize,
        cont_trail_len: usize,
        cap_trail_len: usize,
    },
    QuantMore {
        quant: &'ast QuantNode,
        count: usize,
        pos: usize,
        mods: ModFlags,
        cont_trail_len: usize,
        cap_trail_len: usize,
    },
}

enum BacktrackAction<'ast> {
    Eval {
        node: &'ast Node,
        pos: usize,
        mods: ModFlags,
    },
    EvalSeq {
        items: &'ast [Node],
        pos: usize,
        mods: ModFlags,
    },
    Continue {
        pos: usize,
    },
    QuantDecide {
        quant: &'ast QuantNode,
        count: usize,
        pos: usize,
        mods: ModFlags,
    },
    QuantIter {
        quant: &'ast QuantNode,
        count: usize,
        pos: usize,
        mods: ModFlags,
    },
    Backtrack,
}

#[inline(always)]
fn set_cap(
    caps: &mut [Option<(usize, usize)>],
    cap_trail: &mut Vec<(usize, Option<(usize, usize)>)>,
    idx: usize,
    val: Option<(usize, usize)>,
) {
    let prev = caps[idx];
    if prev != val {
        cap_trail.push((idx, prev));
        caps[idx] = val;
    }
}

#[inline(always)]
fn unwind_caps(
    caps: &mut [Option<(usize, usize)>],
    cap_trail: &mut Vec<(usize, Option<(usize, usize)>)>,
    target_len: usize,
) {
    while cap_trail.len() > target_len {
        let (idx, prev) = cap_trail.pop().unwrap();
        caps[idx] = prev;
    }
}

#[inline(always)]
fn push_cont<'ast>(
    cont_stack: &mut Vec<ContFrame<'ast>>,
    cont_trail: &mut Vec<ContUndo<'ast>>,
    has_choices: bool,
    frame: ContFrame<'ast>,
) {
    cont_stack.push(frame);
    if has_choices {
        cont_trail.push(ContUndo::Pushed);
    }
}

#[inline(always)]
fn pop_cont<'ast>(
    cont_stack: &mut Vec<ContFrame<'ast>>,
    cont_trail: &mut Vec<ContUndo<'ast>>,
    has_choices: bool,
) -> Option<ContFrame<'ast>> {
    let frame = cont_stack.pop()?;
    if has_choices {
        cont_trail.push(ContUndo::Popped(frame));
    }
    Some(frame)
}

#[inline(always)]
fn unwind_cont<'ast>(
    cont_stack: &mut Vec<ContFrame<'ast>>,
    cont_trail: &mut Vec<ContUndo<'ast>>,
    target_len: usize,
) {
    while cont_trail.len() > target_len {
        match cont_trail.pop().unwrap() {
            ContUndo::Pushed => {
                cont_stack.pop();
            }
            ContUndo::Popped(frame) => {
                cont_stack.push(frame);
            }
        }
    }
}

impl Cont<'_, '_> {
    #[inline(always)]
    fn is_done(&self) -> bool {
        matches!(self, Self::Done)
    }
}

/// A match attempt used up its step budget.
struct StepLimit;

struct Matcher<'a> {
    chars: InputChars<'a>,
    u16_len: usize,
    named_groups: &'a [(String, Vec<usize>)],
    steps: usize,
    max_steps: usize,
    /// Step count after which quantifier states are memoized, or `None` when a backreference
    /// makes the outcome of a state depend on the captures.
    memo_after: Option<usize>,
}

/// Quantifier states that failed, keyed by [`Matcher::memo_key`].
type FailedStates = FxHashSet<Box<[usize]>>;

impl<'a> Matcher<'a> {
    /// Steps that every match attempt may take. The step budget stops catastrophic
    /// backtracking; a search that exhausts it reports no match.
    const BASE_STEPS: usize = 2_000_000;
    /// Extra steps per UTF-16 code unit of input, so that a linear scan of a long input
    /// stays inside the budget.
    const STEPS_PER_UNIT: usize = 64;
    /// Steps of an attempt, plus `MEMO_STEPS_PER_UNIT` per input unit, before nested
    /// quantifiers remember the states that failed. Without that memory, a nested quantifier
    /// such as `(a+)+` retries each state once for every way to reach it, which takes
    /// exponential time. A linear scan of the input stays below this limit.
    const MEMO_BASE_STEPS: usize = 100_000;
    const MEMO_STEPS_PER_UNIT: usize = 16;
    /// Most failed states one quantifier evaluation remembers.
    const MEMO_MAX_STATES: usize = 1 << 20;

    #[inline(always)]
    fn idx_to_u16(&self, ci: usize) -> usize {
        if ci >= self.chars.len() {
            self.u16_len
        } else {
            self.chars.u16_at(ci)
        }
    }

    #[inline]
    fn find_named_capture(
        &self,
        name: &str,
        caps: &[Option<(usize, usize)>],
    ) -> Option<(usize, usize)> {
        self.named_groups
            .iter()
            .find(|(n, _)| n == name)
            .and_then(|(_, ids)| ids.iter().find_map(|&id| caps.get(id).copied().flatten()))
    }

    #[inline]
    fn run_cont<'ast>(
        &mut self,
        cont: &Cont<'ast, '_>,
        pos: usize,
        caps: &mut Vec<Option<(usize, usize)>>,
        reverse: bool,
    ) -> Option<usize> {
        match cont {
            Cont::Done => Some(pos),
            Cont::Seq {
                items,
                mods: seq_mods,
                next,
            } => self.eval_seq(items, pos, *seq_mods, caps, reverse, next),
            Cont::CloseGroup {
                index,
                start_pos,
                next,
            } => {
                let prev = caps[*index];
                let (a, b) = if reverse {
                    (pos, *start_pos)
                } else {
                    (*start_pos, pos)
                };
                caps[*index] = Some((self.idx_to_u16(a), self.idx_to_u16(b)));
                if let Some(end) = self.run_cont(next, pos, caps, reverse) {
                    return Some(end);
                }
                caps[*index] = prev;
                None
            }
        }
    }

    fn eval<'ast>(
        &mut self,
        node: &'ast Node,
        pos: usize,
        mods: ModFlags,
        caps: &mut Vec<Option<(usize, usize)>>,
        reverse: bool,
        cont: &Cont<'ast, '_>,
    ) -> Option<usize> {
        self.steps += 1;
        if self.steps > self.max_steps {
            return None;
        }
        match node {
            Node::Empty => self.run_cont(cont, pos, caps, reverse),
            Node::Literal(target) => {
                let (next_pos, ch) = self.step_char(pos, reverse)?;
                if chars_equal(ch, *target, mods.fold()) {
                    self.run_cont(cont, next_pos, caps, reverse)
                } else {
                    None
                }
            }
            Node::Dot => {
                let (next_pos, ch) = self.step_char(pos, reverse)?;
                if mods.dot_all || !is_line_terminator(ch) {
                    self.run_cont(cont, next_pos, caps, reverse)
                } else {
                    None
                }
            }
            Node::Class { negated, atoms } => {
                let (next_pos, ch) = self.step_char(pos, reverse)?;
                if eval_class(ch, *negated, atoms, mods.fold()) {
                    self.run_cont(cont, next_pos, caps, reverse)
                } else {
                    None
                }
            }
            Node::AnchorStart => {
                let ok =
                    pos == 0 || (mods.multiline && is_line_terminator(self.chars.unit_at(pos - 1)));
                if ok {
                    self.run_cont(cont, pos, caps, reverse)
                } else {
                    None
                }
            }
            Node::AnchorEnd => {
                let ok = pos == self.chars.len()
                    || (mods.multiline && is_line_terminator(self.chars.unit_at(pos)));
                if ok {
                    self.run_cont(cont, pos, caps, reverse)
                } else {
                    None
                }
            }
            Node::WordBoundary(positive) => {
                let left_word = pos > 0 && is_word_char(self.chars.unit_at(pos - 1), mods.fold());
                let right_word =
                    pos < self.chars.len() && is_word_char(self.chars.unit_at(pos), mods.fold());
                if (left_word != right_word) == *positive {
                    self.run_cont(cont, pos, caps, reverse)
                } else {
                    None
                }
            }
            Node::Seq(items) => self.eval_seq(items, pos, mods, caps, reverse, cont),
            Node::Alt(branches) => {
                for br in branches {
                    if let Some(end) = self.eval(br, pos, mods, caps, reverse, cont) {
                        return Some(end);
                    }
                }
                None
            }
            Node::ClassStrings(set) => {
                for end in self.class_string_ends(set, pos, mods.fold(), reverse) {
                    if let Some(end) = self.run_cont(cont, end, caps, reverse) {
                        return Some(end);
                    }
                }
                None
            }
            Node::Group {
                index,
                body,
                mods: gmods,
            } => {
                let eff_mods = gmods.unwrap_or(mods);
                if let Some(idx) = *index {
                    let close_cont = Cont::CloseGroup {
                        index: idx,
                        start_pos: pos,
                        next: cont,
                    };
                    self.eval(body, pos, eff_mods, caps, reverse, &close_cont)
                } else {
                    self.eval(body, pos, eff_mods, caps, reverse, cont)
                }
            }
            Node::Quant(quant) => self.eval_quant(quant, pos, mods, caps, reverse, cont),
            Node::Backref(idx) => {
                let next_pos = if let Some(Some((sb, eb))) = caps.get(*idx).copied() {
                    self.match_captured_slice(sb, eb, pos, mods.fold(), reverse)?
                } else {
                    // Per ECMA-262, unmatched capturing group backreference matches empty string.
                    pos
                };
                self.run_cont(cont, next_pos, caps, reverse)
            }
            Node::NamedBackref(name) => {
                let next_pos = if let Some((sb, eb)) = self.find_named_capture(name, caps) {
                    self.match_captured_slice(sb, eb, pos, mods.fold(), reverse)?
                } else {
                    pos
                };
                self.run_cont(cont, next_pos, caps, reverse)
            }
            Node::Lookahead { body, positive } => {
                let saved = if caps.len() > 1 {
                    Some(caps.clone())
                } else {
                    None
                };
                let ok = self
                    .eval(body, pos, mods, caps, false, &Cont::Done)
                    .is_some();
                if ok == *positive {
                    if !*positive && let Some(ref sc) = saved {
                        caps.clone_from(sc);
                    }
                    if let Some(end) = self.run_cont(cont, pos, caps, reverse) {
                        return Some(end);
                    }
                    if *positive && let Some(sc) = saved {
                        *caps = sc;
                    }
                    None
                } else {
                    if let Some(sc) = saved {
                        *caps = sc;
                    }
                    None
                }
            }
            Node::Lookbehind { body, positive } => {
                let saved = if caps.len() > 1 {
                    Some(caps.clone())
                } else {
                    None
                };
                let ok = self
                    .eval(body, pos, mods, caps, true, &Cont::Done)
                    .is_some();
                if ok == *positive {
                    if !*positive && let Some(ref sc) = saved {
                        caps.clone_from(sc);
                    }
                    if let Some(end) = self.run_cont(cont, pos, caps, reverse) {
                        return Some(end);
                    }
                    if *positive && let Some(sc) = saved {
                        *caps = sc;
                    }
                    None
                } else {
                    if let Some(sc) = saved {
                        *caps = sc;
                    }
                    None
                }
            }
        }
    }

    fn eval_seq<'ast>(
        &mut self,
        items: &'ast [Node],
        mut pos: usize,
        mods: ModFlags,
        caps: &mut Vec<Option<(usize, usize)>>,
        reverse: bool,
        cont: &Cont<'ast, '_>,
    ) -> Option<usize> {
        let len = items.len();
        for idx in 0..len {
            let actual_idx = if reverse { len - 1 - idx } else { idx };
            let rest = if reverse {
                &items[..actual_idx]
            } else {
                &items[actual_idx + 1..]
            };
            let node = &items[actual_idx];

            match node {
                Node::Empty => {}
                Node::Literal(target) => {
                    let (next_pos, ch) = self.step_char(pos, reverse)?;
                    if !chars_equal(ch, *target, mods.fold()) {
                        return None;
                    }
                    pos = next_pos;
                }
                Node::Dot => {
                    let (next_pos, ch) = self.step_char(pos, reverse)?;
                    if !mods.dot_all && is_line_terminator(ch) {
                        return None;
                    }
                    pos = next_pos;
                }
                Node::Class { negated, atoms } => {
                    let (next_pos, ch) = self.step_char(pos, reverse)?;
                    if !eval_class(ch, *negated, atoms, mods.fold()) {
                        return None;
                    }
                    pos = next_pos;
                }
                Node::AnchorStart => {
                    let ok = pos == 0
                        || (mods.multiline && is_line_terminator(self.chars.unit_at(pos - 1)));
                    if !ok {
                        return None;
                    }
                }
                Node::AnchorEnd => {
                    let ok = pos == self.chars.len()
                        || (mods.multiline && is_line_terminator(self.chars.unit_at(pos)));
                    if !ok {
                        return None;
                    }
                }
                Node::WordBoundary(positive) => {
                    let left_word =
                        pos > 0 && is_word_char(self.chars.unit_at(pos - 1), mods.fold());
                    let right_word = pos < self.chars.len()
                        && is_word_char(self.chars.unit_at(pos), mods.fold());
                    if (left_word != right_word) != *positive {
                        return None;
                    }
                }
                Node::Backref(cap_idx) => {
                    if let Some(Some((sb, eb))) = caps.get(*cap_idx).copied() {
                        pos = self.match_captured_slice(sb, eb, pos, mods.fold(), reverse)?;
                    }
                }
                Node::NamedBackref(name) => {
                    if let Some((sb, eb)) = self.find_named_capture(name, caps) {
                        pos = self.match_captured_slice(sb, eb, pos, mods.fold(), reverse)?;
                    }
                }
                _ => {
                    if rest.is_empty() {
                        return self.eval(node, pos, mods, caps, reverse, cont);
                    }
                    let next_cont = Cont::Seq {
                        items: rest,
                        mods,
                        next: cont,
                    };
                    return self.eval(node, pos, mods, caps, reverse, &next_cont);
                }
            }
        }
        self.run_cont(cont, pos, caps, reverse)
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_quant<'ast>(
        &mut self,
        quant: &'ast QuantNode,
        pos: usize,
        mods: ModFlags,
        caps: &mut Vec<Option<(usize, usize)>>,
        reverse: bool,
        cont: &Cont<'ast, '_>,
    ) -> Option<usize> {
        let body = &quant.body;
        let min = quant.min;
        let greedy = quant.greedy;
        let capture_range = quant.capture_range;
        let limit = quant.max.unwrap_or(usize::MAX);

        if quant.deterministic {
            // Zero-allocation fast path when the quantified body is deterministic and capture-free.
            if capture_range.0 > capture_range.1 {
                if !greedy {
                    let saved_caps = if caps.len() > 1 && !cont.is_done() {
                        Some(caps.clone())
                    } else {
                        None
                    };
                    let mut cur_pos = pos;
                    for count in 0..=limit {
                        if count >= min {
                            if let Some(end) = self.run_cont(cont, cur_pos, caps, reverse) {
                                return Some(end);
                            }
                            if let Some(ref sc) = saved_caps {
                                caps.clone_from(sc);
                            }
                        }
                        if count == limit {
                            break;
                        }
                        let Some(next_pos) =
                            self.eval(body, cur_pos, mods, caps, reverse, &Cont::Done)
                        else {
                            break;
                        };
                        if next_pos == cur_pos && count + 1 > min {
                            break;
                        }
                        cur_pos = next_pos;
                    }
                    return None;
                }
                let mut positions: smallvec::SmallVec<[usize; 32]> = smallvec::SmallVec::new();
                positions.push(pos);
                let mut cur_pos = pos;
                let mut count = 0usize;
                while count < limit {
                    let Some(next_pos) = self.eval(body, cur_pos, mods, caps, reverse, &Cont::Done)
                    else {
                        break;
                    };
                    count += 1;
                    if next_pos == cur_pos && count > min {
                        break;
                    }
                    cur_pos = next_pos;
                    positions.push(cur_pos);
                }
                if positions.len() - 1 < min {
                    return None;
                }
                if cont.is_done() {
                    return Some(*positions.last().unwrap());
                }
                let saved_caps = if caps.len() > 1 {
                    Some(caps.clone())
                } else {
                    None
                };
                for &st_pos in positions[min..].iter().rev() {
                    if let Some(end) = self.run_cont(cont, st_pos, caps, reverse) {
                        return Some(end);
                    }
                    if let Some(ref sc) = saved_caps {
                        caps.clone_from(sc);
                    }
                }
                return None;
            }

            // Iterative path when the body is deterministic but contains capturing groups.
            let mut states = vec![(pos, caps.clone())];
            let mut cur_pos = pos;
            let mut cur_caps = caps.clone();

            if !greedy {
                for count in 0..=limit {
                    if count >= min {
                        let mut try_caps = cur_caps.clone();
                        if let Some(end) = self.run_cont(cont, cur_pos, &mut try_caps, reverse) {
                            *caps = try_caps;
                            return Some(end);
                        }
                    }
                    if count == limit {
                        break;
                    }
                    for ci in capture_range.0..=capture_range.1 {
                        if ci < cur_caps.len() {
                            cur_caps[ci] = None;
                        }
                    }
                    let Some(next_pos) =
                        self.eval(body, cur_pos, mods, &mut cur_caps, reverse, &Cont::Done)
                    else {
                        break;
                    };
                    if next_pos == cur_pos && count + 1 > min {
                        break;
                    }
                    cur_pos = next_pos;
                }
                return None;
            }

            let mut count = 0usize;
            while count < limit {
                let mut next_caps = cur_caps.clone();
                for ci in capture_range.0..=capture_range.1 {
                    if ci < next_caps.len() {
                        next_caps[ci] = None;
                    }
                }
                let Some(next_pos) =
                    self.eval(body, cur_pos, mods, &mut next_caps, reverse, &Cont::Done)
                else {
                    break;
                };
                count += 1;
                if next_pos == cur_pos && count > min {
                    break;
                }
                cur_pos = next_pos;
                cur_caps = next_caps;
                states.push((cur_pos, cur_caps.clone()));
            }

            if states.len() - 1 < min {
                return None;
            }
            for (st_pos, st_caps) in states.into_iter().skip(min).rev() {
                let mut try_caps = st_caps;
                if let Some(end) = self.run_cont(cont, st_pos, &mut try_caps, reverse) {
                    *caps = try_caps;
                    return Some(end);
                }
            }
            return None;
        }

        // Bounded-stack iterative backtracking path when `body` contains alternations or quantifiers.
        self.eval_quant_iterative(quant, pos, mods, caps, reverse, cont)
    }

    /// Identifies the state of a quantifier decision for memoization. The rest of the match
    /// depends only on the quantifier, its count, the position, the modifiers and the pending
    /// continuation frames, because the pattern has no backreferences. A count past `min`
    /// of an unbounded quantifier behaves like `min + 1`.
    fn memo_key(
        quant: &QuantNode,
        count: usize,
        pos: usize,
        mods: ModFlags,
        cont_stack: &[ContFrame<'_>],
    ) -> Box<[usize]> {
        let count_class = |quant: &QuantNode, count: usize| {
            if quant.max.is_none() {
                count.min(quant.min + 1)
            } else {
                count
            }
        };
        let mod_bits = |mods: ModFlags| {
            usize::from(mods.ignore_case)
                | usize::from(mods.unicode) << 1
                | usize::from(mods.multiline) << 2
                | usize::from(mods.dot_all) << 3
        };
        let mut key = Vec::with_capacity(4 + cont_stack.len() * 4);
        key.extend([
            std::ptr::from_ref(quant) as usize,
            count_class(quant, count),
            pos,
            mod_bits(mods),
        ]);
        for frame in cont_stack {
            match *frame {
                ContFrame::Seq { items, mods } => {
                    key.extend([0, items.as_ptr() as usize, items.len(), mod_bits(mods)]);
                }
                ContFrame::CloseGroup { .. } => key.push(1),
                ContFrame::QuantStep {
                    quant,
                    count,
                    prev_pos,
                    mods,
                } => key.extend([
                    2,
                    std::ptr::from_ref(quant) as usize,
                    count_class(quant, count),
                    prev_pos,
                    mod_bits(mods),
                ]),
            }
        }
        key.into_boxed_slice()
    }

    fn eval_quant_iterative<'ast>(
        &mut self,
        root_quant: &'ast QuantNode,
        start_pos: usize,
        start_mods: ModFlags,
        caps: &mut Vec<Option<(usize, usize)>>,
        reverse: bool,
        outer_cont: &Cont<'ast, '_>,
    ) -> Option<usize> {
        let mut cont_stack: Vec<ContFrame<'ast>> = Vec::new();
        let mut cont_trail: Vec<ContUndo<'ast>> = Vec::new();
        let mut cap_trail: Vec<(usize, Option<(usize, usize)>)> = Vec::new();
        let mut choices: Vec<Choice<'ast>> = Vec::new();
        let mut memo: Option<FailedStates> = None;

        let mut action = BacktrackAction::QuantDecide {
            quant: root_quant,
            count: 0,
            pos: start_pos,
            mods: start_mods,
        };

        loop {
            match action {
                BacktrackAction::QuantDecide {
                    quant,
                    count,
                    pos,
                    mods,
                } => {
                    self.steps += 1;
                    if self.steps > self.max_steps {
                        unwind_caps(caps, &mut cap_trail, 0);
                        return None;
                    }
                    if self.memo_after.is_some_and(|after| self.steps > after) {
                        let memo = memo.get_or_insert_with(Default::default);
                        let key = Self::memo_key(quant, count, pos, mods, &cont_stack);
                        // A state reached again either failed before or is still being
                        // tried further up this path. Trying it again finds nothing new.
                        if memo.contains(&key) {
                            action = BacktrackAction::Backtrack;
                            continue;
                        }
                        if memo.len() < Self::MEMO_MAX_STATES {
                            memo.insert(key);
                        }
                    }
                    let limit = quant.max.unwrap_or(usize::MAX);
                    if count < quant.min {
                        action = BacktrackAction::QuantIter {
                            quant,
                            count,
                            pos,
                            mods,
                        };
                    } else if count == limit {
                        action = BacktrackAction::Continue { pos };
                    } else if quant.greedy {
                        choices.push(Choice::QuantExit {
                            pos,
                            cont_trail_len: cont_trail.len(),
                            cap_trail_len: cap_trail.len(),
                        });
                        action = BacktrackAction::QuantIter {
                            quant,
                            count,
                            pos,
                            mods,
                        };
                    } else {
                        choices.push(Choice::QuantMore {
                            quant,
                            count,
                            pos,
                            mods,
                            cont_trail_len: cont_trail.len(),
                            cap_trail_len: cap_trail.len(),
                        });
                        action = BacktrackAction::Continue { pos };
                    }
                }
                BacktrackAction::QuantIter {
                    quant,
                    count,
                    pos,
                    mods,
                } => {
                    if quant.capture_range.0 <= quant.capture_range.1
                        && quant.capture_range.1 < caps.len()
                    {
                        for ci in quant.capture_range.0..=quant.capture_range.1 {
                            set_cap(caps, &mut cap_trail, ci, None);
                        }
                    }
                    push_cont(
                        &mut cont_stack,
                        &mut cont_trail,
                        !choices.is_empty(),
                        ContFrame::QuantStep {
                            quant,
                            count: count + 1,
                            prev_pos: pos,
                            mods,
                        },
                    );
                    action = BacktrackAction::Eval {
                        node: &quant.body,
                        pos,
                        mods,
                    };
                }
                BacktrackAction::Eval { node, pos, mods } => {
                    self.steps += 1;
                    if self.steps > self.max_steps {
                        unwind_caps(caps, &mut cap_trail, 0);
                        return None;
                    }
                    match node {
                        Node::Empty => {
                            action = BacktrackAction::Continue { pos };
                        }
                        Node::Literal(target) => {
                            if let Some((next_pos, ch)) = self.step_char(pos, reverse)
                                && chars_equal(ch, *target, mods.fold())
                            {
                                action = BacktrackAction::Continue { pos: next_pos };
                            } else {
                                action = BacktrackAction::Backtrack;
                            }
                        }
                        Node::Dot => {
                            if let Some((next_pos, ch)) = self.step_char(pos, reverse)
                                && (mods.dot_all || !is_line_terminator(ch))
                            {
                                action = BacktrackAction::Continue { pos: next_pos };
                            } else {
                                action = BacktrackAction::Backtrack;
                            }
                        }
                        Node::Class { negated, atoms } => {
                            if let Some((next_pos, ch)) = self.step_char(pos, reverse)
                                && eval_class(ch, *negated, atoms, mods.fold())
                            {
                                action = BacktrackAction::Continue { pos: next_pos };
                            } else {
                                action = BacktrackAction::Backtrack;
                            }
                        }
                        Node::AnchorStart => {
                            let ok = pos == 0
                                || (mods.multiline
                                    && is_line_terminator(self.chars.unit_at(pos - 1)));
                            action = if ok {
                                BacktrackAction::Continue { pos }
                            } else {
                                BacktrackAction::Backtrack
                            };
                        }
                        Node::AnchorEnd => {
                            let ok = pos == self.chars.len()
                                || (mods.multiline && is_line_terminator(self.chars.unit_at(pos)));
                            action = if ok {
                                BacktrackAction::Continue { pos }
                            } else {
                                BacktrackAction::Backtrack
                            };
                        }
                        Node::WordBoundary(positive) => {
                            let left_word =
                                pos > 0 && is_word_char(self.chars.unit_at(pos - 1), mods.fold());
                            let right_word = pos < self.chars.len()
                                && is_word_char(self.chars.unit_at(pos), mods.fold());
                            action = if (left_word != right_word) == *positive {
                                BacktrackAction::Continue { pos }
                            } else {
                                BacktrackAction::Backtrack
                            };
                        }
                        Node::Seq(items) => {
                            action = BacktrackAction::EvalSeq { items, pos, mods };
                        }
                        Node::Alt(branches) => match branches.split_first() {
                            None => action = BacktrackAction::Backtrack,
                            Some((first, rest)) => {
                                if !rest.is_empty() {
                                    choices.push(Choice::Alt {
                                        branches: rest,
                                        pos,
                                        mods,
                                        cont_trail_len: cont_trail.len(),
                                        cap_trail_len: cap_trail.len(),
                                    });
                                }
                                action = BacktrackAction::Eval {
                                    node: first,
                                    pos,
                                    mods,
                                };
                            }
                        },
                        Node::ClassStrings(set) => {
                            let mut ends = self.class_string_ends(set, pos, mods.fold(), reverse);
                            ends.reverse();
                            match ends.pop() {
                                None => action = BacktrackAction::Backtrack,
                                Some(first) => {
                                    if !ends.is_empty() {
                                        choices.push(Choice::Ends {
                                            ends,
                                            cont_trail_len: cont_trail.len(),
                                            cap_trail_len: cap_trail.len(),
                                        });
                                    }
                                    action = BacktrackAction::Continue { pos: first };
                                }
                            }
                        }
                        Node::Group {
                            index,
                            body,
                            mods: gmods,
                        } => {
                            let eff_mods = gmods.unwrap_or(mods);
                            if let Some(idx) = *index {
                                push_cont(
                                    &mut cont_stack,
                                    &mut cont_trail,
                                    !choices.is_empty(),
                                    ContFrame::CloseGroup {
                                        index: idx,
                                        start_pos: pos,
                                    },
                                );
                            }
                            action = BacktrackAction::Eval {
                                node: body,
                                pos,
                                mods: eff_mods,
                            };
                        }
                        Node::Quant(quant) => {
                            action = BacktrackAction::QuantDecide {
                                quant,
                                count: 0,
                                pos,
                                mods,
                            };
                        }
                        Node::Backref(idx) => {
                            if let Some(Some((sb, eb))) = caps.get(*idx).copied() {
                                if let Some(next_pos) =
                                    self.match_captured_slice(sb, eb, pos, mods.fold(), reverse)
                                {
                                    action = BacktrackAction::Continue { pos: next_pos };
                                } else {
                                    action = BacktrackAction::Backtrack;
                                }
                            } else {
                                action = BacktrackAction::Continue { pos };
                            }
                        }
                        Node::NamedBackref(name) => {
                            if let Some((sb, eb)) = self.find_named_capture(name, caps) {
                                if let Some(next_pos) =
                                    self.match_captured_slice(sb, eb, pos, mods.fold(), reverse)
                                {
                                    action = BacktrackAction::Continue { pos: next_pos };
                                } else {
                                    action = BacktrackAction::Backtrack;
                                }
                            } else {
                                action = BacktrackAction::Continue { pos };
                            }
                        }
                        Node::Lookahead { body, positive }
                        | Node::Lookbehind { body, positive } => {
                            let is_behind = matches!(node, Node::Lookbehind { .. });
                            if caps.len() <= 1 {
                                let ok = self
                                    .eval(body, pos, mods, caps, is_behind, &Cont::Done)
                                    .is_some();
                                action = if ok == *positive {
                                    BacktrackAction::Continue { pos }
                                } else {
                                    BacktrackAction::Backtrack
                                };
                            } else {
                                let mut la_caps = caps.clone();
                                let ok = self
                                    .eval(body, pos, mods, &mut la_caps, is_behind, &Cont::Done)
                                    .is_some();
                                if ok == *positive {
                                    if *positive {
                                        for (ci, &new_val) in la_caps.iter().enumerate() {
                                            set_cap(caps, &mut cap_trail, ci, new_val);
                                        }
                                    }
                                    action = BacktrackAction::Continue { pos };
                                } else {
                                    action = BacktrackAction::Backtrack;
                                }
                            }
                        }
                    }
                }
                BacktrackAction::EvalSeq { items, pos, mods } => {
                    let len = items.len();
                    let mut cur_pos = pos;
                    let mut next_action = BacktrackAction::Continue { pos: cur_pos };
                    for idx in 0..len {
                        let actual_idx = if reverse { len - 1 - idx } else { idx };
                        let rest = if reverse {
                            &items[..actual_idx]
                        } else {
                            &items[actual_idx + 1..]
                        };
                        let item = &items[actual_idx];
                        match item {
                            Node::Empty => {}
                            Node::Literal(target) => {
                                if let Some((next_pos, ch)) = self.step_char(cur_pos, reverse)
                                    && chars_equal(ch, *target, mods.fold())
                                {
                                    cur_pos = next_pos;
                                } else {
                                    next_action = BacktrackAction::Backtrack;
                                    break;
                                }
                            }
                            Node::Dot => {
                                if let Some((next_pos, ch)) = self.step_char(cur_pos, reverse)
                                    && (mods.dot_all || !is_line_terminator(ch))
                                {
                                    cur_pos = next_pos;
                                } else {
                                    next_action = BacktrackAction::Backtrack;
                                    break;
                                }
                            }
                            Node::Class { negated, atoms } => {
                                if let Some((next_pos, ch)) = self.step_char(cur_pos, reverse)
                                    && eval_class(ch, *negated, atoms, mods.fold())
                                {
                                    cur_pos = next_pos;
                                } else {
                                    next_action = BacktrackAction::Backtrack;
                                    break;
                                }
                            }
                            Node::AnchorStart => {
                                let ok = cur_pos == 0
                                    || (mods.multiline
                                        && is_line_terminator(self.chars.unit_at(cur_pos - 1)));
                                if !ok {
                                    next_action = BacktrackAction::Backtrack;
                                    break;
                                }
                            }
                            Node::AnchorEnd => {
                                let ok = cur_pos == self.chars.len()
                                    || (mods.multiline
                                        && is_line_terminator(self.chars.unit_at(cur_pos)));
                                if !ok {
                                    next_action = BacktrackAction::Backtrack;
                                    break;
                                }
                            }
                            Node::WordBoundary(positive) => {
                                let left_word = cur_pos > 0
                                    && is_word_char(self.chars.unit_at(cur_pos - 1), mods.fold());
                                let right_word = cur_pos < self.chars.len()
                                    && is_word_char(self.chars.unit_at(cur_pos), mods.fold());
                                if (left_word != right_word) != *positive {
                                    next_action = BacktrackAction::Backtrack;
                                    break;
                                }
                            }
                            Node::Backref(cap_idx) => {
                                if let Some(Some((sb, eb))) = caps.get(*cap_idx).copied() {
                                    if let Some(next_pos) = self.match_captured_slice(
                                        sb,
                                        eb,
                                        cur_pos,
                                        mods.fold(),
                                        reverse,
                                    ) {
                                        cur_pos = next_pos;
                                    } else {
                                        next_action = BacktrackAction::Backtrack;
                                        break;
                                    }
                                }
                            }
                            Node::NamedBackref(name) => {
                                if let Some((sb, eb)) = self.find_named_capture(name, caps) {
                                    if let Some(next_pos) = self.match_captured_slice(
                                        sb,
                                        eb,
                                        cur_pos,
                                        mods.fold(),
                                        reverse,
                                    ) {
                                        cur_pos = next_pos;
                                    } else {
                                        next_action = BacktrackAction::Backtrack;
                                        break;
                                    }
                                }
                            }
                            _ => {
                                if !rest.is_empty() {
                                    push_cont(
                                        &mut cont_stack,
                                        &mut cont_trail,
                                        !choices.is_empty(),
                                        ContFrame::Seq { items: rest, mods },
                                    );
                                }
                                next_action = BacktrackAction::Eval {
                                    node: item,
                                    pos: cur_pos,
                                    mods,
                                };
                                break;
                            }
                        }
                        next_action = BacktrackAction::Continue { pos: cur_pos };
                    }
                    action = next_action;
                }
                BacktrackAction::Continue { pos } => {
                    match pop_cont(&mut cont_stack, &mut cont_trail, !choices.is_empty()) {
                        None => {
                            if outer_cont.is_done() {
                                return Some(pos);
                            }
                            let saved_caps = if caps.len() > 1 {
                                Some(caps.clone())
                            } else {
                                None
                            };
                            if let Some(end) = self.run_cont(outer_cont, pos, caps, reverse) {
                                return Some(end);
                            }
                            if let Some(sc) = saved_caps {
                                *caps = sc;
                            }
                            action = BacktrackAction::Backtrack;
                        }
                        Some(ContFrame::Seq { items, mods }) => {
                            action = BacktrackAction::EvalSeq { items, pos, mods };
                        }
                        Some(ContFrame::CloseGroup { index, start_pos }) => {
                            let (a, b) = if reverse {
                                (pos, start_pos)
                            } else {
                                (start_pos, pos)
                            };
                            let val = Some((self.idx_to_u16(a), self.idx_to_u16(b)));
                            set_cap(caps, &mut cap_trail, index, val);
                            action = BacktrackAction::Continue { pos };
                        }
                        Some(ContFrame::QuantStep {
                            quant,
                            count,
                            prev_pos,
                            mods,
                        }) => {
                            if count > quant.min && pos == prev_pos {
                                action = BacktrackAction::Backtrack;
                            } else {
                                action = BacktrackAction::QuantDecide {
                                    quant,
                                    count,
                                    pos,
                                    mods,
                                };
                            }
                        }
                    }
                }
                BacktrackAction::Backtrack => {
                    self.steps += 1;
                    if self.steps > self.max_steps {
                        unwind_caps(caps, &mut cap_trail, 0);
                        return None;
                    }
                    let Some(choice) = choices.pop() else {
                        unwind_caps(caps, &mut cap_trail, 0);
                        return None;
                    };
                    match choice {
                        Choice::Ends {
                            mut ends,
                            cont_trail_len,
                            cap_trail_len,
                        } => {
                            unwind_cont(&mut cont_stack, &mut cont_trail, cont_trail_len);
                            unwind_caps(caps, &mut cap_trail, cap_trail_len);
                            let pos = ends.pop().unwrap();
                            if !ends.is_empty() {
                                choices.push(Choice::Ends {
                                    ends,
                                    cont_trail_len,
                                    cap_trail_len,
                                });
                            }
                            action = BacktrackAction::Continue { pos };
                        }
                        Choice::Alt {
                            branches,
                            pos,
                            mods,
                            cont_trail_len,
                            cap_trail_len,
                        } => {
                            unwind_cont(&mut cont_stack, &mut cont_trail, cont_trail_len);
                            unwind_caps(caps, &mut cap_trail, cap_trail_len);
                            let (first, rest) = branches.split_first().unwrap();
                            if !rest.is_empty() {
                                choices.push(Choice::Alt {
                                    branches: rest,
                                    pos,
                                    mods,
                                    cont_trail_len,
                                    cap_trail_len,
                                });
                            }
                            action = BacktrackAction::Eval {
                                node: first,
                                pos,
                                mods,
                            };
                        }
                        Choice::QuantExit {
                            pos,
                            cont_trail_len,
                            cap_trail_len,
                        } => {
                            unwind_cont(&mut cont_stack, &mut cont_trail, cont_trail_len);
                            unwind_caps(caps, &mut cap_trail, cap_trail_len);
                            action = BacktrackAction::Continue { pos };
                        }
                        Choice::QuantMore {
                            quant,
                            count,
                            pos,
                            mods,
                            cont_trail_len,
                            cap_trail_len,
                        } => {
                            unwind_cont(&mut cont_stack, &mut cont_trail, cont_trail_len);
                            unwind_caps(caps, &mut cap_trail, cap_trail_len);
                            action = BacktrackAction::QuantIter {
                                quant,
                                count,
                                pos,
                                mods,
                            };
                        }
                    }
                }
            }
        }
    }

    /// Returns the positions where `set` can end a match that starts at `pos`, in the
    /// order to try them: the longest string first, then a single code point, then the
    /// empty string.
    fn class_string_ends(
        &self,
        set: &ClassStrings,
        pos: usize,
        fold: Fold,
        reverse: bool,
    ) -> Vec<usize> {
        let mut ends = Vec::new();
        let Some((next_pos, ch)) = self.step_char(pos, reverse) else {
            if set.has_empty {
                ends.push(pos);
            }
            return ends;
        };
        // In reverse, the strings end with `ch`, so the first code point does not select
        // a group.
        let groups = if reverse {
            &set.groups[..]
        } else {
            let key = simple_fold(ch);
            match set.groups.binary_search_by_key(&key, |(k, _)| *k) {
                Ok(i) => std::slice::from_ref(&set.groups[i]),
                Err(_) => &[],
            }
        };
        let mut matched: Vec<(usize, usize)> = groups
            .iter()
            .flat_map(|(_, strings)| strings.iter())
            .filter_map(|s| {
                let end = self.match_class_string(s, pos, fold, reverse)?;
                Some((s.len(), end))
            })
            .collect();
        matched.sort_by_key(|&(len, _)| std::cmp::Reverse(len));
        ends.extend(matched.into_iter().map(|(_, end)| end));
        ends.dedup();
        if match_atom(&set.singles, ch, fold) {
            ends.push(next_pos);
        }
        if set.has_empty {
            ends.push(pos);
        }
        ends
    }

    /// Matches the class string `s` at `pos` and returns the end position.
    fn match_class_string(
        &self,
        s: &[u32],
        mut pos: usize,
        fold: Fold,
        reverse: bool,
    ) -> Option<usize> {
        for i in 0..s.len() {
            let target = if reverse { s[s.len() - 1 - i] } else { s[i] };
            let (next_pos, ch) = self.step_char(pos, reverse)?;
            // Class strings only exist with the `v` flag, which canonicalizes by simple
            // case folding.
            if ch != target && !(fold != Fold::Exact && simple_fold(ch) == simple_fold(target)) {
                return None;
            }
            pos = next_pos;
        }
        Some(pos)
    }

    #[inline(always)]
    fn step_char(&self, pos: usize, reverse: bool) -> Option<(usize, u32)> {
        if reverse {
            if pos == 0 {
                None
            } else {
                Some((pos - 1, self.chars.unit_at(pos - 1)))
            }
        } else if pos < self.chars.len() {
            Some((pos + 1, self.chars.unit_at(pos)))
        } else {
            None
        }
    }

    fn match_captured_slice(
        &self,
        su: usize,
        eu: usize,
        pos: usize,
        fold: Fold,
        reverse: bool,
    ) -> Option<usize> {
        let start_ci = self.chars.u16_to_idx(su);
        let end_ci = if eu >= self.u16_len {
            self.chars.len()
        } else {
            self.chars.u16_to_idx(eu)
        };
        let len = end_ci.saturating_sub(start_ci);
        if reverse {
            if pos < len {
                return None;
            }
            for i in 0..len {
                if !chars_equal(
                    self.chars.unit_at(pos - len + i),
                    self.chars.unit_at(start_ci + i),
                    fold,
                ) {
                    return None;
                }
            }
            Some(pos - len)
        } else {
            if pos + len > self.chars.len() {
                return None;
            }
            for i in 0..len {
                if !chars_equal(
                    self.chars.unit_at(pos + i),
                    self.chars.unit_at(start_ci + i),
                    fold,
                ) {
                    return None;
                }
            }
            Some(pos + len)
        }
    }
}

/// Returns the spec's `Canonicalize(ch)` for `fold`.
#[inline]
fn canonicalize(ch: u32, fold: Fold) -> u32 {
    match fold {
        Fold::Exact => ch,
        Fold::Upper => canonicalize_upper(ch),
        Fold::Simple => simple_fold(ch),
    }
}

/// Canonicalizes a UTF-16 code unit without `u` or `v`: its uppercase mapping, unless
/// that is more than one code unit or would map a non-ASCII unit to ASCII.
fn canonicalize_upper(ch: u32) -> u32 {
    if ch < 128 {
        return u32::from((ch as u8).to_ascii_uppercase());
    }
    let Some(c) = char::from_u32(ch) else {
        return ch;
    };
    let mut upper = c.to_uppercase();
    match (upper.next(), upper.next()) {
        (Some(u), None) if (128..0x1_0000).contains(&u32::from(u)) => u32::from(u),
        _ => ch,
    }
}

/// Returns the code units other than `ch` whose `Fold::Upper` canonical form equals that
/// of `ch`, together with the canonical form itself.
fn upper_class(ch: u32) -> impl Iterator<Item = u32> {
    static SOURCES: std::sync::OnceLock<Vec<(u16, u16)>> = std::sync::OnceLock::new();
    let sources = SOURCES.get_or_init(|| {
        let mut table: Vec<(u16, u16)> = (0..=0xFFFFu32)
            .filter_map(|c| {
                let upper = canonicalize_upper(c);
                (upper != c).then_some((upper as u16, c as u16))
            })
            .collect();
        table.sort_unstable();
        table
    });
    let upper = canonicalize_upper(ch);
    let start = sources.partition_point(|&(u, _)| u32::from(u) < upper);
    let len = sources[start..].partition_point(|&(u, _)| u32::from(u) == upper);
    std::iter::once(upper).chain(
        sources[start..start + len]
            .iter()
            .map(|&(_, c)| u32::from(c)),
    )
}

#[inline(always)]
fn chars_equal(a: u32, b: u32, fold: Fold) -> bool {
    if a == b {
        return true;
    }
    if fold == Fold::Exact {
        return false;
    }
    if a < 128 && b < 128 {
        return (a as u8).eq_ignore_ascii_case(&(b as u8));
    }
    canonicalize(a, fold) == canonicalize(b, fold)
}

#[inline(always)]
fn is_line_terminator(c: u32) -> bool {
    matches!(c, 0x0A | 0x0D | 0x2028 | 0x2029)
}

#[inline(always)]
fn is_word_char(c: u32, fold: Fold) -> bool {
    // With `u` and `i`, `WordCharacters` also holds U+017F and U+212A, which fold to ASCII.
    (c < 128 && ((c as u8).is_ascii_alphanumeric() || c == b'_' as u32))
        || (fold == Fold::Simple && matches!(c, 0x17F | 0x212A))
}

#[inline]
fn eval_class(ch: u32, negated: bool, atoms: &[CharClassAtom], fold: Fold) -> bool {
    atoms.iter().any(|a| match_atom(a, ch, fold)) ^ negated
}

/// Evaluates a `v`-flag class set expression for one code point.
fn eval_class_expr(expr: &ClassExpr, ch: u32, fold: Fold) -> bool {
    match expr {
        ClassExpr::Union(atoms) => atoms.iter().any(|a| match_atom(a, ch, fold)),
        ClassExpr::Not(inner) => !eval_class_expr(inner, ch, fold),
        ClassExpr::Intersection(ops) => ops.iter().all(|e| eval_class_expr(e, ch, fold)),
        ClassExpr::Subtraction(first, rest) => {
            eval_class_expr(first, ch, fold) && !rest.iter().any(|e| eval_class_expr(e, ch, fold))
        }
    }
}

fn match_atom(atom: &CharClassAtom, ch: u32, fold: Fold) -> bool {
    match atom {
        CharClassAtom::Single(c) => chars_equal(ch, *c, fold),
        CharClassAtom::StringChar(c) => {
            ch == *c || (fold != Fold::Exact && simple_fold(ch) == simple_fold(*c))
        }
        CharClassAtom::Range(lo, hi) => {
            let in_range = |c: u32| c >= *lo && c <= *hi;
            in_range(ch)
                || match fold {
                    Fold::Exact => false,
                    // ASCII letters pair up directly. Under `u`, `k` and `s` also match
                    // U+212A and U+017F.
                    _ if ch < 128 => {
                        let b = ch as u8;
                        in_range(u32::from(b.to_ascii_lowercase()))
                            || in_range(u32::from(b.to_ascii_uppercase()))
                            || (fold == Fold::Simple
                                && match b.to_ascii_lowercase() {
                                    b'k' => in_range(0x212A),
                                    b's' => in_range(0x17F),
                                    _ => false,
                                })
                    }
                    Fold::Upper => upper_class(ch).any(in_range),
                    Fold::Simple => case_fold_class(ch).any(in_range),
                }
        }
        CharClassAtom::Digit(pos) => (ch < 128 && (ch as u8).is_ascii_digit()) == *pos,
        CharClassAtom::Word(pos) => is_word_char(ch, fold) == *pos,
        CharClassAtom::Space(pos) => {
            char::from_u32(ch).is_some_and(crate::string_proto::is_js_whitespace) == *pos
        }
        CharClassAtom::UnicodeProp {
            set,
            negated,
            unicode_sets,
        } => match_unicode_property(set, *negated, *unicode_sets, ch, fold != Fold::Exact),
        CharClassAtom::Expr(expr) => eval_class_expr(expr, ch, fold),
    }
}

/// Result of parsing a property escape.
enum PropertyEscape {
    Chars(CharClassAtom),
    /// A property of strings: single code points plus multi-code-point strings.
    Strings {
        singles: CharClassAtom,
        strings: Vec<Vec<u32>>,
    },
}

/// Returns whether the packed `ranges` table contains `cp`.
fn ranges_contain(ranges: &[u32], cp: u32) -> bool {
    const START_MASK: u32 = (1 << 21) - 1;
    let idx = ranges.partition_point(|&e| e & START_MASK <= cp);
    idx > 0 && {
        let e = ranges[idx - 1];
        cp - (e & START_MASK) <= e >> 21
    }
}

fn lookup<T: Copy>(table: &[(&str, T)], name: &str) -> Option<T> {
    table
        .binary_search_by(|(n, _)| (*n).cmp(name))
        .ok()
        .map(|i| table[i].1)
}

fn general_category(value: &str) -> Option<UnicodePropSet> {
    if let Some(t) = lookup(unicode_tables::GENERAL_CATEGORY, value) {
        return Some(UnicodePropSet::Tables(vec![t]));
    }
    lookup(unicode_tables::GENERAL_CATEGORY_GROUPS, value)
        .map(|leaves| UnicodePropSet::Tables(leaves.to_vec()))
}

/// Resolves a `v`-flag property of strings such as `RGI_Emoji`.
fn string_property(name: &str) -> Option<PropertyEscape> {
    let parts: &[&str] = match name {
        "RGI_Emoji" => &[
            "Basic_Emoji",
            "Emoji_Keycap_Sequence",
            "RGI_Emoji_Flag_Sequence",
            "RGI_Emoji_Modifier_Sequence",
            "RGI_Emoji_Tag_Sequence",
            "RGI_Emoji_ZWJ_Sequence",
        ],
        _ => std::slice::from_ref(&name),
    };
    let mut tables = Vec::new();
    let mut strings = Vec::new();
    for part in parts {
        let i = unicode_tables::STRING_PROPERTIES
            .binary_search_by(|(n, ..)| (*n).cmp(part))
            .ok()?;
        let (_, singles, seqs) = unicode_tables::STRING_PROPERTIES[i];
        if !singles.is_empty() {
            tables.push(singles);
        }
        strings.extend(
            seqs.split('\n')
                .filter(|s| !s.is_empty())
                .map(|s| s.chars().map(u32::from).collect::<Vec<_>>()),
        );
    }
    Some(PropertyEscape::Strings {
        singles: CharClassAtom::UnicodeProp {
            set: UnicodePropSet::Tables(tables),
            negated: false,
            unicode_sets: true,
        },
        strings,
    })
}

/// Builds a node that matches the longest of `strings` first, then a code point in
/// `singles`, then the empty string if `strings` has it.
fn class_strings(singles: CharClassAtom, mut strings: Vec<Vec<u32>>) -> Node {
    let key = |s: &Vec<u32>| {
        (
            s.first().map(|&c| simple_fold(c)),
            std::cmp::Reverse(s.len()),
        )
    };
    strings.sort_by_key(key);
    let mut groups: Vec<(u32, Vec<Box<[u32]>>)> = Vec::new();
    let mut has_empty = false;
    for s in strings {
        let Some(&first) = s.first() else {
            has_empty = true;
            continue;
        };
        let key = simple_fold(first);
        match groups.last_mut() {
            Some((k, group)) if *k == key => group.push(s.into_boxed_slice()),
            _ => groups.push((key, vec![s.into_boxed_slice()])),
        }
    }
    Node::ClassStrings(Box::new(ClassStrings {
        groups,
        singles,
        has_empty,
    }))
}

/// Returns whether two class strings are equal, comparing case-insensitively when
/// `ignore_case` is set.
fn strings_equal(a: &[u32], b: &[u32], ignore_case: bool) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(&x, &y)| x == y || (ignore_case && simple_fold(x) == simple_fold(y)))
}

/// Returns the simple case folding (`scf`) of `ch`.
fn simple_fold(ch: u32) -> u32 {
    let table = unicode_tables::SIMPLE_CASE_FOLDING;
    table
        .binary_search_by_key(&ch, |&(c, _)| c)
        .map_or(ch, |i| table[i].1)
}

/// Returns the code points whose simple case folding equals that of `ch`. The result
/// includes `ch`.
fn case_fold_class(ch: u32) -> impl Iterator<Item = u32> {
    let folded = simple_fold(ch);
    let table = unicode_tables::SIMPLE_CASE_FOLDING_SOURCES;
    let start = table.partition_point(|&(f, _)| f < folded);
    let len = table[start..].partition_point(|&(f, _)| f == folded);
    std::iter::once(folded).chain(table[start..start + len].iter().map(|&(_, c)| c))
}

fn match_unicode_property(
    set: &UnicodePropSet,
    negated: bool,
    unicode_sets: bool,
    ch: u32,
    ignore_case: bool,
) -> bool {
    if !ignore_case {
        return set.contains(ch) != negated;
    }
    if negated && !unicode_sets {
        // `u` flag: the complement is not closed under case folding, so match when a
        // code point that folds like `ch` is outside the set.
        return case_fold_class(ch).any(|c| !set.contains(c));
    }
    case_fold_class(ch).any(|c| set.contains(c)) != negated
}

// ============================================================================
// RegExp Heap Construction, Built-ins, and String Integration
// ============================================================================

impl Heap {
    /// Allocates a new ECMAScript `RegExp` exotic object from pattern and flags strings.
    pub fn alloc_regexp(&mut self, pattern: &str, flags: &str) -> JsResult<ObjId> {
        let compiled = Arc::new(CompiledRegExp::compile(pattern, flags)?);
        Ok(self.alloc_regexp_compiled(compiled))
    }

    /// Allocates a RegExp from a heap string that may contain lone surrogates.
    pub fn alloc_regexp_string(&mut self, pattern: StrId, flags: &str) -> JsResult<ObjId> {
        let compiled = CompiledRegExp::compile_pattern(
            self.get_str(pattern),
            self.unpaired_units(pattern),
            flags,
        )?;
        Ok(self.alloc_regexp_compiled(Arc::new(compiled)))
    }

    /// Allocates a `RegExp` object wrapping an already-compiled pattern.
    pub fn alloc_regexp_compiled(&mut self, compiled: Arc<CompiledRegExp>) -> ObjId {
        let proto = self.protos.regexp_proto;
        let obj = self.alloc_exotic_object(
            Some(proto),
            ExoticObject::RegExp(Box::new(RegExpState {
                compiled: compiled.clone(),
                legacy_features: true,
            })),
        );
        // `lastIndex` is the only own property; the flags and `source` are accessors
        // on `RegExp.prototype`.
        let k_last = PropKey::Str(self.intern("lastIndex"));
        self.object_define_own_property(
            obj,
            k_last,
            Some(JsValue::from_i32(0)),
            Some(true),
            None,
            None,
            Some(false),
            Some(false),
        )
        .expect("RegExp lastIndex definition");
        let shape = self.get_object(obj).shape_id;
        if self.regexp_pristine.instance_shape.map(|(id, _)| id) != Some(shape)
            && let Some(slot) = self
                .shapes
                .lookup_slot(shape, self.regexp_pristine.last_index)
        {
            self.regexp_pristine.instance_shape = Some((shape, slot as usize));
        }
        obj
    }

    /// Clears `[[LegacyFeaturesEnabled]]` of `oid` if it is a RegExp object.
    /// The constructor calls this when `new.target` is not `%RegExp%`, for
    /// example for a subclass instance.
    pub fn disable_regexp_legacy_features(&mut self, oid: ObjId) {
        if let Some(ExoticObject::RegExp(state)) = self.get_object_mut(oid).exotic_mut() {
            state.legacy_features = false;
        }
    }

    /// Returns `[[LegacyFeaturesEnabled]]` of `val`, or `None` if `val` is not
    /// a RegExp object.
    pub(crate) fn regexp_legacy_features(&self, val: JsValue) -> Option<bool> {
        match self.get_object(val.as_obj_id()?).exotic() {
            Some(ExoticObject::RegExp(r)) => Some(r.legacy_features),
            _ => None,
        }
    }

    /// Returns the compiled RegExp if `val` is a `RegExp` exotic object.
    pub fn as_regexp(&self, val: JsValue) -> Option<Arc<CompiledRegExp>> {
        let oid = val.as_obj_id()?;
        match self.get_object(oid).exotic() {
            Some(ExoticObject::RegExp(r)) => Some(r.compiled.clone()),
            _ => None,
        }
    }
}

/// The original `RegExp` built-ins. A RegExp object that uses only these is
/// "pristine": the `RegExp.prototype` symbol methods can then run the matcher
/// directly, because no step of the generic algorithms can call user code.
#[derive(Debug, Default)]
pub(crate) struct RegExpPristine {
    /// The shape of a new RegExp object, which has `lastIndex` as its only own
    /// property, and the slot of `lastIndex` in that shape.
    instance_shape: Option<(u32, usize)>,
    /// The `"lastIndex"` key.
    pub(crate) last_index: StrId,
    /// `RegExp.prototype.exec`.
    exec: (StrId, JsValue),
    /// `RegExp.prototype.constructor`.
    constructor: (StrId, JsValue),
    /// The getters of `RegExp.prototype.flags` and of each flag property.
    flag_getters: Vec<(StrId, JsValue)>,
    /// The getter of `RegExp[Symbol.species]`.
    species_getter: JsValue,
    /// The result of the last [`Heap::regexp_pristine_accessors`] check. It
    /// stays valid while [`Heap::proto_set_version`] and the shape of
    /// `RegExp.prototype` do not change: a change to the kind or the accessor
    /// functions of a property bumps the version.
    accessors_cache: Cell<Option<((u64, u32), PristineAccessors)>>,
    /// The values of the legacy static properties of `%RegExp%`.
    pub(crate) legacy: RegExpLegacyStatics,
}

impl RegExpPristine {
    /// Returns the recorded built-ins and the strings of the legacy static
    /// properties. The collector treats them as roots, because user code can
    /// remove every other reference to them, for example by overwriting the
    /// global `RegExp` and `RegExp.prototype.constructor`.
    pub(crate) fn gc_roots(&self) -> impl Iterator<Item = JsValue> + '_ {
        [self.exec.1, self.constructor.1, self.species_getter]
            .into_iter()
            .chain(self.flag_getters.iter().map(|&(_, getter)| getter))
            .chain(
                [self.legacy.input, self.legacy.last_input]
                    .into_iter()
                    .flatten()
                    .map(JsValue::from_str_id),
            )
    }
}

/// The internal slots of `%RegExp%` behind the legacy static properties
/// `RegExp.input`, `RegExp.lastMatch`, `RegExp.$1`, and the others, from the
/// RegExp Legacy Features proposal.
///
/// A match records only its input and capture offsets, so that a match stays
/// cheap. The getters create the strings when they are read.
#[derive(Debug, Default)]
pub(crate) struct RegExpLegacyStatics {
    /// `[[RegExpInput]]`. `None` is the value ~empty~ that a match by a
    /// RegExp object without legacy features stores.
    input: Option<StrId>,
    /// The input of the last match. The other slots are substrings of it.
    /// `None` is the value ~empty~.
    last_input: Option<StrId>,
    /// The UTF-16 offsets of the last match (index 0) and of its captures.
    captures: Vec<Option<(usize, usize)>>,
}

/// A legacy static property of `%RegExp%` that holds a part of the last match.
#[derive(Clone, Copy, Debug)]
pub(crate) enum LegacyStatic {
    /// `RegExp.lastMatch` and `RegExp.$&`.
    LastMatch,
    /// `RegExp.lastParen` and `RegExp.$+`.
    LastParen,
    /// `RegExp.leftContext` and ``RegExp.$` ``.
    LeftContext,
    /// `RegExp.rightContext` and `RegExp.$'`.
    RightContext,
    /// `RegExp.$1` to `RegExp.$9`.
    Paren(usize),
}

impl Heap {
    /// Sets the legacy static properties to their initial value, the empty
    /// String.
    fn init_regexp_legacy_statics(&mut self) {
        let empty = self.well_known.empty;
        let legacy = &mut self.regexp_pristine.legacy;
        legacy.input = Some(empty);
        legacy.last_input = Some(empty);
        legacy.captures.clear();
        legacy.captures.push(Some((0, 0)));
    }

    /// The legacy static property step of `RegExpBuiltinExec(R, S)` after a
    /// match: `UpdateLegacyRegExpStaticProperties` if `R` has legacy
    /// features, and `InvalidateLegacyRegExpStaticProperties` otherwise. The
    /// engine has one realm, so the realm check of the proposal always passes.
    #[inline]
    fn record_regexp_legacy_match(&mut self, re_oid: ObjId, input_sid: StrId, m: &RegExpMatch) {
        let enabled = matches!(
            self.get_object(re_oid).exotic(),
            Some(ExoticObject::RegExp(state)) if state.legacy_features
        );
        let legacy = &mut self.regexp_pristine.legacy;
        if enabled {
            legacy.record(input_sid, m);
        } else {
            legacy.input = None;
            legacy.last_input = None;
        }
    }

    /// `GetLegacyRegExpStaticProperty(%RegExp%, thisValue, [[RegExpInput]])`.
    pub(crate) fn regexp_legacy_input(&self, this_val: JsValue) -> JsResult<JsValue> {
        self.check_regexp_legacy_receiver(this_val)?;
        self.regexp_pristine
            .legacy
            .input
            .map(JsValue::from_str_id)
            .ok_or_else(legacy_statics_invalid)
    }

    /// `GetLegacyRegExpStaticProperty(%RegExp%, thisValue, slot)` for a slot
    /// that holds a part of the last match.
    pub(crate) fn regexp_legacy_match_part(
        &mut self,
        this_val: JsValue,
        which: LegacyStatic,
    ) -> JsResult<JsValue> {
        self.check_regexp_legacy_receiver(this_val)?;
        let legacy = &self.regexp_pristine.legacy;
        let input_sid = legacy.last_input.ok_or_else(legacy_statics_invalid)?;
        let captures = &legacy.captures;
        let (start, end) = captures[0].unwrap_or((0, 0));
        let range = match which {
            LegacyStatic::LastMatch => Some((start, end)),
            LegacyStatic::LastParen => captures[1..].last().copied().flatten(),
            LegacyStatic::LeftContext => Some((0, start)),
            LegacyStatic::RightContext => Some((end, usize::MAX)),
            LegacyStatic::Paren(i) => captures.get(i).copied().flatten(),
        };
        let Some((start, end)) = range else {
            return Ok(JsValue::from_str_id(self.well_known.empty));
        };
        ensure_heap_input_cache(self, input_sid, false);
        let end = end.min(borrow_heap_input(self, input_sid, false).len());
        let sid = alloc_heap_input_slice(self, input_sid, false, start, end);
        Ok(JsValue::from_str_id(sid))
    }

    /// `SetLegacyRegExpStaticProperty(%RegExp%, thisValue, [[RegExpInput]], val)`.
    pub(crate) fn set_regexp_legacy_input(
        &mut self,
        invoker: &mut dyn JsInvoker,
        this_val: JsValue,
        val: JsValue,
    ) -> JsResult<()> {
        self.check_regexp_legacy_receiver(this_val)?;
        let sid = self.to_string_checked(invoker, val)?;
        self.regexp_pristine.legacy.input = Some(sid);
        Ok(())
    }

    /// Throws a `TypeError` unless `this_val` is `%RegExp%`, as
    /// `GetLegacyRegExpStaticProperty` and `SetLegacyRegExpStaticProperty` do.
    fn check_regexp_legacy_receiver(&self, this_val: JsValue) -> JsResult<()> {
        if self.regexp_pristine_constructor() == Some(this_val) {
            return Ok(());
        }
        Err(JsError::type_error(
            "The legacy RegExp static properties are accessible only on RegExp",
        ))
    }
}

/// The `TypeError` for a read of a legacy static property whose value is ~empty~.
#[cold]
fn legacy_statics_invalid() -> JsError {
    JsError::type_error("The legacy RegExp static properties are not available")
}

impl RegExpLegacyStatics {
    /// `UpdateLegacyRegExpStaticProperties(%RegExp%, S, ...)` for the match `m`
    /// on `input_sid`. It reuses the capture buffer, so it does not allocate
    /// after the first match.
    #[inline]
    fn record(&mut self, input_sid: StrId, m: &RegExpMatch) {
        self.input = Some(input_sid);
        self.last_input = Some(input_sid);
        self.captures.clear();
        self.captures.extend_from_slice(&m.captures);
    }
}

/// Which parts of the `RegExp` built-ins other than data property values are unchanged.
#[derive(Clone, Copy, Debug, Default)]
struct PristineAccessors {
    /// The slot of `RegExp.prototype.exec` if it is a data property in a slot.
    exec_slot: Option<usize>,
    /// The slot of `RegExp.prototype.constructor` if it is a data property in a slot.
    constructor_slot: Option<usize>,
    /// `RegExp.prototype.flags` and each flag getter are the built-ins.
    flags: bool,
    /// The getter of `RegExp[Symbol.species]` is the built-in.
    species: bool,
}

/// Returns `true` if the own accessor property `key` of `obj` has the getter `expected`.
fn own_getter_is(heap: &Heap, obj: ObjId, key: PropKey, expected: JsValue) -> bool {
    heap.get_own_prop_attrs(obj, key)
        .is_some_and(|a| matches!(a.kind, PropKind::Accessor { get, .. } if get == expected))
}

impl Heap {
    /// Checks the parts of the `RegExp` built-ins other than data property values.
    fn regexp_pristine_accessors(&self) -> PristineAccessors {
        let pristine = &self.regexp_pristine;
        let proto = self.protos.regexp_proto;
        let proto_obj = self.get_object(proto);
        let key = (self.proto_set_version, proto_obj.shape_id);
        if let Some((cached_key, cached)) = pristine.accessors_cache.get()
            && cached_key == key
        {
            return cached;
        }
        let data_slot = |name: StrId| {
            let is_data = self
                .get_own_prop_attrs(proto, PropKey::Str(name))
                .is_some_and(|a| matches!(a.kind, PropKind::Data { .. }));
            if !is_data || proto_obj.dict().is_some() {
                return None;
            }
            self.shapes
                .lookup_slot(proto_obj.shape_id, name)
                .map(|slot| slot as usize)
        };
        let flags = pristine
            .flag_getters
            .iter()
            .all(|&(key, getter)| own_getter_is(self, proto, PropKey::Str(key), getter));
        let species = pristine.constructor.1.as_obj_id().is_some_and(|ctor| {
            own_getter_is(
                self,
                ctor,
                PropKey::Sym(self.well_known_symbols.species),
                pristine.species_getter,
            )
        });
        let res = PristineAccessors {
            exec_slot: data_slot(pristine.exec.0),
            constructor_slot: data_slot(pristine.constructor.0),
            flags,
            species,
        };
        pristine.accessors_cache.set(Some((key, res)));
        res
    }

    /// Returns the matcher of `val` if `val` is a RegExp object whose `exec` is
    /// the built-in: its prototype is `RegExp.prototype`, its only own property
    /// is `lastIndex`, which holds a Number, and `RegExp.prototype.exec` is the
    /// original function.
    pub(crate) fn regexp_with_builtin_exec(&self, val: JsValue) -> Option<Arc<CompiledRegExp>> {
        let oid = val.as_obj_id()?;
        let obj = self.get_object(oid);
        let Some(ExoticObject::RegExp(state)) = obj.exotic() else {
            return None;
        };
        let proto = self.protos.regexp_proto;
        let pristine = &self.regexp_pristine;
        let (shape, last_index_slot) = pristine.instance_shape?;
        if obj.prototype != JsValue::from_obj_id(proto)
            || obj.shape_id != shape
            || obj.dict().is_some()
            || !obj.get_slot(last_index_slot).is_number()
        {
            return None;
        }
        self.regexp_proto_exec_is_builtin()
            .then(|| state.compiled.clone())
    }

    /// Returns `true` if `RegExp.prototype.exec` is the original data property,
    /// so that a new RegExp object uses the built-in `exec`.
    pub(crate) fn regexp_proto_exec_is_builtin(&self) -> bool {
        self.regexp_pristine_accessors()
            .exec_slot
            .is_some_and(|slot| {
                self.get_object(self.protos.regexp_proto).get_slot(slot)
                    == self.regexp_pristine.exec.1
            })
    }

    /// Returns the matcher of `val` if `val` is a pristine RegExp object: in
    /// addition to [`Heap::regexp_with_builtin_exec`], `flags` and the flag
    /// getters are the built-ins.
    pub(crate) fn pristine_regexp(&self, val: JsValue) -> Option<Arc<CompiledRegExp>> {
        let compiled = self.regexp_with_builtin_exec(val)?;
        self.regexp_pristine_accessors().flags.then_some(compiled)
    }

    /// Returns the `%RegExp%` intrinsic.
    pub(crate) fn regexp_pristine_constructor(&self) -> Option<JsValue> {
        let ctor = self.regexp_pristine.constructor.1;
        ctor.is_object_like().then_some(ctor)
    }

    /// Returns `true` if `IsRegExp(re)` for the RegExp object `re` cannot call
    /// user code, so that the fast paths can skip `Construct(%RegExp%, « re,
    /// flags »)`: `re` has no own `@@match`, and `RegExp.prototype[@@match]`
    /// is a data property.
    pub(crate) fn regexp_is_regexp_is_pure(&self, re: JsValue) -> bool {
        let Some(oid) = re.as_obj_id() else {
            return false;
        };
        let sym = self.well_known_symbols.match_sym;
        !self.has_own_object_symbol_prop(oid, sym)
            && self
                .get_own_prop_attrs(self.protos.regexp_proto, PropKey::Sym(sym))
                .is_some_and(|a| matches!(a.kind, PropKind::Data { .. }))
    }

    /// Returns `true` if `SpeciesConstructor` of a pristine RegExp object returns
    /// `%RegExp%` without calling user code.
    pub(crate) fn regexp_species_is_pristine(&self) -> bool {
        let accessors = self.regexp_pristine_accessors();
        accessors.species
            && accessors.constructor_slot.is_some_and(|slot| {
                self.get_object(self.protos.regexp_proto).get_slot(slot)
                    == self.regexp_pristine.constructor.1
            })
    }
}

/// Returns `true` if `lastIndex` of the RegExp object `re` is a writable data property.
fn last_index_writable(heap: &Heap, re: JsValue) -> bool {
    let Some(re_oid) = re.as_obj_id() else {
        return false;
    };
    let k_last = heap.regexp_pristine.last_index;
    let obj = heap.get_object(re_oid);
    !obj.is_frozen()
        && obj.dict().is_none()
        && obj
            .attrs()
            .and_then(|m| m.get(&PropKey::Str(k_last)))
            .is_some_and(|a| a.kind == PropKind::Data { writable: true })
}

/// Sets `lastIndex` of the RegExp object `re_oid` to `v`. Throws a `TypeError`
/// if the property is not writable, as `Set(R, "lastIndex", v, true)` does.
fn set_last_index(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    re_oid: ObjId,
    v: JsValue,
) -> JsResult<()> {
    let k_last = heap.regexp_pristine.last_index;
    if last_index_writable(heap, JsValue::from_obj_id(re_oid)) {
        heap.set_object_prop(re_oid, k_last, v);
        return Ok(());
    }
    regexp_protocol::set_throw(heap, invoker, JsValue::from_obj_id(re_oid), "lastIndex", v)
}

/// Installs the global `RegExp` constructor, `RegExp.escape`, and `RegExp.prototype` methods.
#[cold]
pub fn install_regexp_builtins(heap: &mut Heap) {
    let proto = heap.protos.regexp_proto;
    install_method(heap, proto, "exec", 1, regexp_exec);
    install_method(heap, proto, "test", 1, regexp_test);
    install_method(heap, proto, "toString", 0, regexp_to_string);

    let sym_match = heap.well_known_symbols.match_sym;
    let sym_match_all = heap.well_known_symbols.match_all;
    let sym_replace = heap.well_known_symbols.replace;
    let sym_search = heap.well_known_symbols.search;
    let sym_split = heap.well_known_symbols.split;

    let fn_match = heap.register_native_fn("[Symbol.match]", 1, regexp_sym_match);
    let fn_match_all = heap.register_native_fn("[Symbol.matchAll]", 1, regexp_sym_match_all);
    let fn_replace = heap.register_native_fn("[Symbol.replace]", 2, regexp_sym_replace);
    let fn_search = heap.register_native_fn("[Symbol.search]", 1, regexp_sym_search);
    let fn_split = heap.register_native_fn("[Symbol.split]", 2, regexp_sym_split);

    heap.set_object_symbol_prop(proto, sym_match, JsValue::from_native_fn_id(fn_match));
    heap.set_object_symbol_prop(
        proto,
        sym_match_all,
        JsValue::from_native_fn_id(fn_match_all),
    );
    heap.set_object_symbol_prop(proto, sym_replace, JsValue::from_native_fn_id(fn_replace));
    heap.set_object_symbol_prop(proto, sym_search, JsValue::from_native_fn_id(fn_search));
    heap.set_object_symbol_prop(proto, sym_split, JsValue::from_native_fn_id(fn_split));

    let getters: &[(&str, &str, crate::heap::NativeFn)] = &[
        ("dotAll", "get dotAll", regexp_get_dot_all),
        ("flags", "get flags", regexp_get_flags),
        ("global", "get global", regexp_get_global),
        ("hasIndices", "get hasIndices", regexp_get_has_indices),
        ("ignoreCase", "get ignoreCase", regexp_get_ignore_case),
        ("multiline", "get multiline", regexp_get_multiline),
        ("source", "get source", regexp_get_source),
        ("sticky", "get sticky", regexp_get_sticky),
        ("unicode", "get unicode", regexp_get_unicode),
        ("unicodeSets", "get unicodeSets", regexp_get_unicode_sets),
    ];
    for &(name, fn_name, func) in getters {
        let key = PropKey::Str(heap.intern(name));
        define_getter(heap, proto, key, fn_name, func);
    }

    let ctor = heap.alloc_object();
    let slots = NativeCallSlots {
        call: heap.register_native_fn("RegExp", 2, regexp_call),
        construct: Some(heap.register_native_fn("RegExp", 2, regexp_construct)),
        is_constructor: true,
    };
    heap.init_builtin_function(ctor, slots, Some(proto));
    install_method(heap, ctor, "escape", 1, regexp_escape);
    let species_key = PropKey::Sym(heap.well_known_symbols.species);
    define_getter(
        heap,
        ctor,
        species_key,
        "get [Symbol.species]",
        regexp_get_species,
    );
    heap.set_global("RegExp", JsValue::from_obj_id(ctor));
    record_pristine_builtins(heap, proto, ctor);
}

/// Records the original `RegExp` built-ins for [`Heap::pristine_regexp`].
fn record_pristine_builtins(heap: &mut Heap, proto: ObjId, ctor: ObjId) {
    let own_getter = |heap: &Heap, obj: ObjId, key: PropKey| match heap
        .get_own_prop_attrs(obj, key)
        .map(|a| a.kind)
    {
        Some(PropKind::Accessor { get, .. }) => get,
        _ => JsValue::UNDEFINED,
    };
    let k_exec = heap.intern("exec");
    let exec = heap
        .get_own_raw_value(proto, PropKey::Str(k_exec))
        .unwrap_or(JsValue::UNDEFINED);
    let k_ctor = heap.well_known.constructor;
    let mut flag_getters = Vec::new();
    for name in [
        "flags",
        "hasIndices",
        "global",
        "ignoreCase",
        "multiline",
        "dotAll",
        "unicode",
        "unicodeSets",
        "sticky",
    ] {
        let key = heap.intern(name);
        flag_getters.push((key, own_getter(heap, proto, PropKey::Str(key))));
    }
    let species_getter = own_getter(heap, ctor, PropKey::Sym(heap.well_known_symbols.species));
    let last_index = heap.intern("lastIndex");
    let pristine = &mut heap.regexp_pristine;
    pristine.last_index = last_index;
    pristine.exec = (k_exec, exec);
    pristine.constructor = (k_ctor, JsValue::from_obj_id(ctor));
    pristine.flag_getters = flag_getters;
    pristine.species_getter = species_getter;
    heap.init_regexp_legacy_statics();
}

/// Defines a non-enumerable, configurable built-in getter named `fn_name`.
fn define_getter(
    heap: &mut Heap,
    obj: ObjId,
    key: PropKey,
    fn_name: &str,
    func: crate::heap::NativeFn,
) {
    let getter = JsValue::from_native_fn_id(heap.register_native_fn(fn_name, 0, func));
    heap.object_define_own_property(
        obj,
        key,
        None,
        None,
        Some(getter),
        Some(JsValue::UNDEFINED),
        Some(false),
        Some(true),
    )
    .expect("built-in accessor property definition");
}

/// Shared body of the `RegExp.prototype` flag getters such as `get global`.
fn regexp_flag_getter(
    heap: &Heap,
    this_val: JsValue,
    name: &str,
    flag: fn(RegExpFlags) -> bool,
) -> JsResult<JsValue> {
    if let Some(re) = heap.as_regexp(this_val) {
        return Ok(JsValue::from_bool(flag(re.flags)));
    }
    if this_val.as_obj_id() == Some(heap.protos.regexp_proto) {
        return Ok(JsValue::UNDEFINED);
    }
    Err(JsError::type_error(format!(
        "RegExp.prototype.{name} getter called on incompatible receiver"
    )))
}

macro_rules! regexp_flag_getters {
    ($($fn_name:ident => $name:literal, $field:ident;)*) => {
        $(
            fn $fn_name(
                heap: &mut Heap,
                _: &mut dyn JsInvoker,
                this_val: JsValue,
                _: &[JsValue],
            ) -> JsResult<JsValue> {
                regexp_flag_getter(heap, this_val, $name, |f| f.$field)
            }
        )*
    };
}

regexp_flag_getters! {
    regexp_get_dot_all => "dotAll", dot_all;
    regexp_get_global => "global", global;
    regexp_get_has_indices => "hasIndices", has_indices;
    regexp_get_ignore_case => "ignoreCase", ignore_case;
    regexp_get_multiline => "multiline", multiline;
    regexp_get_sticky => "sticky", sticky;
    regexp_get_unicode => "unicode", unicode;
    regexp_get_unicode_sets => "unicodeSets", unicode_sets;
}

/// `get RegExp.prototype.flags`: reads each flag property of any object.
fn regexp_get_flags(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    if !this_val.is_object_like() {
        return Err(JsError::type_error(
            "RegExp.prototype.flags getter called on non-object",
        ));
    }
    let mut out = String::new();
    for (ch, name) in [
        ('d', "hasIndices"),
        ('g', "global"),
        ('i', "ignoreCase"),
        ('m', "multiline"),
        ('s', "dotAll"),
        ('u', "unicode"),
        ('v', "unicodeSets"),
        ('y', "sticky"),
    ] {
        let key = heap.intern(name);
        let val = heap.get_property_invoker(invoker, this_val, key)?;
        if heap.to_boolean(val) {
            out.push(ch);
        }
    }
    Ok(JsValue::from_str_id(heap.alloc_string(out)))
}

/// `get RegExp.prototype.source`.
fn regexp_get_source(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    if let Some(re) = heap.as_regexp(this_val) {
        let sid = match &re.unpaired_source {
            Some(units) => heap.alloc_utf16(&escape_regexp_pattern(units.iter().copied())),
            None if !re
                .source
                .contains(['/', '\n', '\r', '\u{2028}', '\u{2029}']) =>
            {
                heap.alloc_str(&re.source)
            }
            None => heap.alloc_utf16(&escape_regexp_pattern(re.source.encode_utf16())),
        };
        return Ok(JsValue::from_str_id(sid));
    }
    if this_val.as_obj_id() == Some(heap.protos.regexp_proto) {
        return Ok(JsValue::from_str_id(heap.intern("(?:)")));
    }
    Err(JsError::type_error(
        "RegExp.prototype.source getter called on incompatible receiver",
    ))
}

/// Returns the `/source/flags` text of `re` for console output.
pub(crate) fn regexp_literal_text(re: &CompiledRegExp) -> String {
    let source = String::from_utf16_lossy(&escape_regexp_pattern(re.source.encode_utf16()));
    let source = if source.is_empty() { "(?:)" } else { &source };
    format!("/{source}/{}", re.flags.canonical_string())
}

/// EscapeRegExpPattern leaves lone surrogates and existing escapes intact.
fn escape_regexp_pattern(source: impl Iterator<Item = u16>) -> Vec<u16> {
    let mut out = Vec::with_capacity(source.size_hint().0);
    let mut in_class = false;
    let mut escaped = false;
    for unit in source {
        let ch = char::from_u32(u32::from(unit));
        let line_escape = match ch {
            Some('\n') => Some("n"),
            Some('\r') => Some("r"),
            Some('\u{2028}') => Some("u2028"),
            Some('\u{2029}') => Some("u2029"),
            _ => None,
        };
        if let Some(text) = line_escape {
            if !escaped {
                out.push(u16::from(b'\\'));
            }
            out.extend(text.encode_utf16());
            escaped = false;
            continue;
        }
        if !escaped {
            match ch {
                Some('/') if !in_class => out.push(u16::from(b'\\')),
                Some('[') => in_class = true,
                Some(']') => in_class = false,
                _ => {}
            }
        }
        escaped = !escaped && ch == Some('\\');
        out.push(unit);
    }
    out
}

/// `get RegExp[Symbol.species]`.
fn regexp_get_species(
    _: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    Ok(this_val)
}

#[inline(always)]
fn install_method(
    heap: &mut Heap,
    obj: ObjId,
    name: &str,
    arity: u16,
    func: crate::heap::NativeFn,
) {
    heap.install_method(obj, name, arity, func);
}

/// `RegExp(pattern, flags)` called as a function.
fn regexp_call(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    regexp_ctor(heap, invoker, args, false)
}

/// `new RegExp(pattern, flags)`. The caller sets the prototype from
/// `new.target`.
fn regexp_construct(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    regexp_ctor(heap, invoker, args, true)
}

/// `RegExp(pattern, flags)`. `is_construct` tells whether `NewTarget` is
/// defined.
fn regexp_ctor(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    args: &[JsValue],
    is_construct: bool,
) -> JsResult<JsValue> {
    let p_arg = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let f_arg = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let mark = heap.temp_roots_mark();
    let res = (|| -> JsResult<JsValue> {
        let pattern_is_regexp = regexp_protocol::is_regexp(heap, invoker, p_arg)?;
        if !is_construct && pattern_is_regexp && f_arg.is_undefined() {
            let k_ctor = heap.well_known.constructor;
            let pattern_ctor = heap.get_property_invoker(invoker, p_arg, k_ctor)?;
            if heap.regexp_pristine_constructor() == Some(pattern_ctor) {
                return Ok(p_arg);
            }
        }
        // `IsRegExp` and `Get(pattern, "constructor")` can call
        // `RegExp.prototype.compile`, so read the source after them.
        let (p, f) = if let Some(re) = heap.as_regexp(p_arg) {
            let compiled = if f_arg.is_undefined() {
                re
            } else {
                let sid = heap.to_string_checked(invoker, f_arg)?;
                re.with_flags(heap.get_str(sid))?
            };
            return Ok(JsValue::from_obj_id(heap.alloc_regexp_compiled(compiled)));
        } else if pattern_is_regexp {
            let k_source = heap.intern("source");
            let p = heap.get_property_invoker(invoker, p_arg, k_source)?;
            heap.push_temp_root(p);
            let f = if f_arg.is_undefined() {
                let k_flags = heap.intern("flags");
                heap.get_property_invoker(invoker, p_arg, k_flags)?
            } else {
                f_arg
            };
            heap.push_temp_root(f);
            (p, f)
        } else {
            (p_arg, f_arg)
        };
        let compiled = CompiledRegExp::from_values(heap, invoker, p, f)?;
        Ok(JsValue::from_obj_id(heap.alloc_regexp_compiled(compiled)))
    })();
    heap.truncate_temp_roots(mark);
    res
}

/// ES2025 `RegExp.escape(S)` escaping regex syntax characters and initial ASCII alphanumerics.
fn regexp_escape(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let arg = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let Some(sid) = arg.as_str_id() else {
        return Err(JsError::type_error(
            "RegExp.escape requires a string argument",
        ));
    };
    let s = heap.get_str(sid).to_owned();
    let mut out = String::with_capacity(s.len() * 2);
    for (idx, ch) in s.chars().enumerate() {
        if idx == 0 && ch.is_ascii_alphanumeric() {
            out.push_str(&format!("\\x{:02x}", ch as u32));
            continue;
        }
        match ch {
            '^' | '$' | '\\' | '.' | '*' | '+' | '?' | '(' | ')' | '[' | ']' | '{' | '}' | '|'
            | '/' => {
                out.push('\\');
                out.push(ch);
            }
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\x0B' => out.push_str("\\v"),
            '\x0C' => out.push_str("\\f"),
            '\r' => out.push_str("\\r"),
            ',' | '-' | '=' | '<' | '>' | '#' | '&' | '!' | '%' | ':' | ';' | '@' | '~' | '\''
            | '`' | '"' | ' ' => {
                out.push_str(&format!("\\x{:02x}", ch as u32));
            }
            other => out.push(other),
        }
    }
    Ok(JsValue::from_str_id(heap.alloc_string(out)))
}

fn regexp_to_string(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let k_src = heap.intern("source");
    let k_flg = heap.intern("flags");
    let src_v = heap.get_property_invoker(invoker, this_val, k_src)?;
    let root_mark = heap.push_gc_root(src_v);
    let flg_res = heap.get_property_invoker(invoker, this_val, k_flg);
    heap.truncate_gc_roots(root_mark);
    let flg_v = flg_res?;
    let src = heap.to_js_string(src_v);
    let flags = heap.to_js_string(flg_v);
    if heap.unpaired_units(src).is_some() || heap.unpaired_units(flags).is_some() {
        let mut out = vec![u16::from(b'/')];
        out.extend(heap.string_units(src));
        out.push(u16::from(b'/'));
        out.extend(heap.string_units(flags));
        return Ok(JsValue::from_str_id(heap.alloc_utf16(&out)));
    }
    let text = format!("/{}/{}", heap.get_str(src), heap.get_str(flags));
    Ok(JsValue::from_str_id(heap.alloc_string(text)))
}

fn build_match_array(
    heap: &mut Heap,
    compiled: &CompiledRegExp,
    input_sid: StrId,
    m: &RegExpMatch,
) -> JsValue {
    let full_unicode = compiled.flags.unicode || compiled.flags.unicode_sets;
    let mut elems = Vec::with_capacity(m.captures.len());
    for cap in &m.captures {
        if let Some((su, eu)) = *cap {
            let sid = alloc_heap_input_slice(heap, input_sid, full_unicode, su, eu);
            elems.push(JsValue::from_str_id(sid));
        } else {
            elems.push(JsValue::UNDEFINED);
        }
    }
    let groups_val = if compiled.named_groups.is_empty() {
        JsValue::UNDEFINED
    } else {
        let gobj = heap.alloc_object_with_proto(None);
        for (name, ids) in &compiled.named_groups {
            let matched_val = ids
                .iter()
                .find_map(|&id| {
                    m.captures
                        .get(id)
                        .copied()
                        .flatten()
                        .and_then(|_| elems.get(id).copied())
                })
                .unwrap_or(JsValue::UNDEFINED);
            let kn = heap.intern(name);
            heap.set_object_prop(gobj, kn, matched_val);
        }
        JsValue::from_obj_id(gobj)
    };
    let arr_id = heap.alloc_array(elems);
    let extra = heap.alloc_object_with_capacity(4);
    let (m_start, _) = m.captures[0].unwrap_or((0, 0));
    let k_index = heap.intern("index");
    let k_input = heap.intern("input");
    let k_groups = heap.intern("groups");
    heap.set_object_prop(extra, k_index, JsValue::from_number(m_start as f64));
    heap.set_object_prop(extra, k_input, JsValue::from_str_id(input_sid));
    heap.set_object_prop(extra, k_groups, groups_val);

    if compiled.flags.has_indices {
        let mut idx_elems = Vec::with_capacity(m.captures.len());
        for cap in &m.captures {
            if let Some((su, eu)) = *cap {
                let pair = heap.alloc_array(vec![
                    JsValue::from_number(su as f64),
                    JsValue::from_number(eu as f64),
                ]);
                idx_elems.push(JsValue::from_arr_id(pair));
            } else {
                idx_elems.push(JsValue::UNDEFINED);
            }
        }
        let indices_arr = heap.alloc_array(idx_elems);
        if !compiled.named_groups.is_empty() {
            let ig = heap.alloc_object_with_proto(None);
            for (name, ids) in &compiled.named_groups {
                let pair_v = ids
                    .iter()
                    .find_map(|&id| m.captures.get(id).copied().flatten())
                    .map(|(su, eu)| {
                        let pair = heap.alloc_array(vec![
                            JsValue::from_number(su as f64),
                            JsValue::from_number(eu as f64),
                        ]);
                        JsValue::from_arr_id(pair)
                    })
                    .unwrap_or(JsValue::UNDEFINED);
                let kn = heap.intern(name);
                heap.set_object_prop(ig, kn, pair_v);
            }
            let iextra = heap.alloc_object();
            heap.set_object_prop(iextra, k_groups, JsValue::from_obj_id(ig));
            heap.get_array_mut(indices_arr).extra_props = Some(iextra);
        }
        let k_indices = heap.intern("indices");
        heap.set_object_prop(extra, k_indices, JsValue::from_arr_id(indices_arr));
    }

    heap.get_array_mut(arr_id).extra_props = Some(extra);
    JsValue::from_arr_id(arr_id)
}

#[inline]
pub(crate) fn to_length(n: f64) -> u64 {
    const MAX_SAFE_INTEGER: u64 = (1u64 << 53) - 1;
    if n.is_nan() || n <= 0.0 {
        0
    } else if n >= MAX_SAFE_INTEGER as f64 {
        MAX_SAFE_INTEGER
    } else {
        n.trunc() as u64
    }
}

/// `RegExpBuiltinExec(R, S)` up to the match result: reads `lastIndex`, runs
/// the matcher, and updates `lastIndex`. The caller updates the legacy static
/// properties with [`Heap::record_regexp_legacy_match`]. A caller that runs
/// several matches without user code between them records only the last.
fn regexp_exec_match(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    re_oid: ObjId,
    compiled: &CompiledRegExp,
    input_sid: StrId,
) -> JsResult<Option<RegExpMatch>> {
    let last_index = read_last_index(heap, invoker, re_oid, input_sid)?;
    regexp_exec_match_at(heap, invoker, re_oid, compiled, input_sid, last_index)
}

/// `ToLength(? Get(R, "lastIndex"))`.
fn read_last_index(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    re_oid: ObjId,
    input_sid: StrId,
) -> JsResult<u64> {
    let k_last = heap.regexp_pristine.last_index;
    let li = heap.get_object_prop(re_oid, k_last);
    if let Some(n) = li.as_number() {
        return Ok(to_length(n));
    }
    let mark = heap.push_gc_roots(&[
        JsValue::from_obj_id(re_oid),
        JsValue::from_str_id(input_sid),
    ]);
    let num_res = heap.to_number_checked(invoker, li);
    heap.truncate_gc_roots(mark);
    Ok(to_length(num_res?))
}

/// `RegExpBuiltinExec(R, S)` after reading `lastIndex`, except the update of
/// the legacy static properties.
fn regexp_exec_match_at(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    re_oid: ObjId,
    compiled: &CompiledRegExp,
    input_sid: StrId,
    last_index: u64,
) -> JsResult<Option<RegExpMatch>> {
    let stateful = compiled.flags.global || compiled.flags.sticky;
    let full_unicode = compiled.flags.unicode || compiled.flags.unicode_sets;
    let mut start_u64 = if stateful { last_index } else { 0 };
    ensure_heap_input_cache(heap, input_sid, full_unicode);
    let matched = {
        let u16_input = borrow_heap_input(heap, input_sid, full_unicode);
        if start_u64 > u16_input.len() as u64 {
            None
        } else {
            // A full-Unicode match starts at the code point that contains the
            // code unit at `lastIndex`.
            if full_unicode
                && start_u64 > 0
                && let Some(units) = u16_input.units
            {
                let i = start_u64 as usize;
                if i < units.len()
                    && (0xDC00..=0xDFFF).contains(&units[i])
                    && (0xD800..=0xDBFF).contains(&units[i - 1])
                {
                    start_u64 -= 1;
                }
            }
            compiled.exec_at_input(&u16_input, start_u64 as usize)
        }
    };
    let Some(m) = matched else {
        if stateful {
            set_last_index(heap, invoker, re_oid, JsValue::from_i32(0))?;
        }
        return Ok(None);
    };
    if stateful {
        let end_u16 = m.captures[0].map(|(_, e)| e).unwrap_or(start_u64 as usize);
        set_last_index(heap, invoker, re_oid, JsValue::from_number(end_u16 as f64))?;
    }
    Ok(Some(m))
}

pub(crate) fn regexp_exec(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let Some(re_oid) = this_val
        .as_obj_id()
        .filter(|_| heap.as_regexp(this_val).is_some())
    else {
        return Err(JsError::type_error(
            "RegExp.prototype.exec called on non-RegExp",
        ));
    };
    let arg = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let root_len = heap.temp_roots.len();
    heap.temp_roots.push(this_val);
    let sid_res = heap.to_string_checked(invoker, arg);
    heap.temp_roots.truncate(root_len);
    let input_sid = sid_res?;
    let last_index = read_last_index(heap, invoker, re_oid, input_sid)?;
    // `ToString(string)` and `ToLength(lastIndex)` can run user code that
    // calls `RegExp.prototype.compile`, so read the matcher after them.
    let compiled = heap
        .as_regexp(this_val)
        .expect("a RegExp object stays a RegExp object");
    match regexp_exec_match_at(heap, invoker, re_oid, &compiled, input_sid, last_index)? {
        Some(m) => {
            heap.record_regexp_legacy_match(re_oid, input_sid, &m);
            Ok(build_match_array(heap, &compiled, input_sid, &m))
        }
        None => Ok(JsValue::NULL),
    }
}

pub(crate) fn regexp_test(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let input_sid = symbol_method_input(heap, invoker, this_val, args, "test")?;
    let Some(compiled) = heap.regexp_with_builtin_exec(this_val) else {
        let mark = heap.push_gc_root(JsValue::from_str_id(input_sid));
        let res = regexp_protocol::test(heap, invoker, this_val, input_sid);
        heap.truncate_gc_roots(mark);
        return res;
    };
    let re_oid = this_val.as_obj_id().expect("pristine RegExp is an object");
    let matched = regexp_exec_match(heap, invoker, re_oid, &compiled, input_sid)?;
    if let Some(m) = &matched {
        heap.record_regexp_legacy_match(re_oid, input_sid, m);
    }
    Ok(JsValue::from_bool(matched.is_some()))
}

/// Checks that the receiver of `RegExp.prototype.<name>` is an object and
/// returns `ToString(args[0])`. The receiver stays rooted only during the conversion.
fn symbol_method_input(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
    name: &str,
) -> JsResult<StrId> {
    if !this_val.is_object_like() {
        return Err(JsError::type_error(format!(
            "RegExp.prototype.{name} called on a non-object"
        )));
    }
    let mark = heap.push_gc_root(this_val);
    let sid_res =
        heap.to_string_checked(invoker, args.first().copied().unwrap_or(JsValue::UNDEFINED));
    heap.truncate_gc_roots(mark);
    sid_res
}

/// One step of `%RegExpStringIteratorPrototype%.next` for a matcher whose
/// `exec` is the built-in, which [`Heap::regexp_with_builtin_exec`] checked.
pub(crate) fn match_all_step_builtin(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    matcher: ObjId,
    compiled: &CompiledRegExp,
    s: StrId,
    global: bool,
    full_unicode: bool,
) -> JsResult<(Option<JsValue>, bool)> {
    let Some(m) = regexp_exec_match(heap, invoker, matcher, compiled, s)? else {
        return Ok((None, true));
    };
    heap.record_regexp_legacy_match(matcher, s, &m);
    let arr = build_match_array(heap, compiled, s, &m);
    if !global {
        return Ok((Some(arr), true));
    }
    if m.captures[0].is_none_or(|(su, eu)| su == eu) {
        let k_last = heap.regexp_pristine.last_index;
        let this_index = to_length(heap.to_number(heap.get_object_prop(matcher, k_last)));
        let next = advance_heap_string_index(heap, s, this_index, full_unicode);
        let mark = heap.push_gc_root(arr);
        let res = set_last_index(heap, invoker, matcher, JsValue::from_number(next as f64));
        heap.truncate_gc_roots(mark);
        res?;
    }
    Ok((Some(arr), false))
}

/// `AdvanceStringIndex(S, index, unicode)` for the heap string `sid`.
pub(crate) fn advance_heap_string_index(
    heap: &mut Heap,
    sid: StrId,
    index: u64,
    unicode: bool,
) -> u64 {
    if !unicode || index >= usize::MAX as u64 - 1 {
        return index + 1;
    }
    ensure_heap_input_cache(heap, sid, false);
    let input = borrow_heap_input(heap, sid, false);
    advance_string_index(&input, index as usize, true) as u64
}

fn advance_string_index(input: &Utf16Input<'_>, index: usize, unicode: bool) -> usize {
    if !unicode || input.is_ascii {
        return index + 1;
    }
    if index + 1 >= input.len() {
        return index + 1;
    }
    if let Some(units) = input.units {
        let first = units[index];
        let second = units[index + 1];
        if (0xD800..=0xDBFF).contains(&first) && (0xDC00..=0xDFFF).contains(&second) {
            return index + 2;
        }
    }
    index + 1
}

pub fn regexp_sym_match(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let input_sid = symbol_method_input(heap, invoker, this_val, args, "[Symbol.match]")?;
    let mark = heap.push_gc_roots(&[this_val, JsValue::from_str_id(input_sid)]);
    let res = match heap.pristine_regexp(this_val) {
        Some(compiled) => {
            let re_oid = this_val.as_obj_id().expect("pristine RegExp is an object");
            sym_match_fast(heap, invoker, re_oid, &compiled, input_sid)
        }
        None => regexp_protocol::sym_match(heap, invoker, this_val, input_sid),
    };
    heap.truncate_gc_roots(mark);
    res
}

fn sym_match_fast(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    re_oid: ObjId,
    compiled: &CompiledRegExp,
    input_sid: StrId,
) -> JsResult<JsValue> {
    let full_unicode = compiled.flags.unicode || compiled.flags.unicode_sets;
    if !compiled.flags.global {
        return match regexp_exec_match(heap, invoker, re_oid, compiled, input_sid)? {
            Some(m) => {
                heap.record_regexp_legacy_match(re_oid, input_sid, &m);
                Ok(build_match_array(heap, compiled, input_sid, &m))
            }
            None => Ok(JsValue::NULL),
        };
    }
    let k_last = heap.intern("lastIndex");
    set_last_index(heap, invoker, re_oid, JsValue::from_i32(0))?;
    ensure_heap_input_cache(heap, input_sid, full_unicode);
    let mut results = Vec::new();
    let mut last_match = None;
    while let Some(m) = regexp_exec_match(heap, invoker, re_oid, compiled, input_sid)? {
        let (su, eu) = m.captures[0].unwrap_or((0, 0));
        last_match = Some(m);
        let matched = JsValue::from_str_id(alloc_heap_input_slice(
            heap,
            input_sid,
            full_unicode,
            su,
            eu,
        ));
        results.push(matched);
        if su == eu {
            let cur = heap.to_number(heap.get_object_prop(re_oid, k_last)) as usize;
            let next = {
                let u16_input = borrow_heap_input(heap, input_sid, full_unicode);
                advance_string_index(&u16_input, cur, full_unicode)
            };
            set_last_index(heap, invoker, re_oid, JsValue::from_number(next as f64))?;
        }
    }
    // No user code runs between the matches, so only the last one is
    // observable in the legacy static properties.
    if let Some(m) = &last_match {
        heap.record_regexp_legacy_match(re_oid, input_sid, m);
    }
    if results.is_empty() {
        Ok(JsValue::NULL)
    } else {
        Ok(JsValue::from_arr_id(heap.alloc_array(results)))
    }
}

pub fn regexp_sym_match_all(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let input_sid = symbol_method_input(heap, invoker, this_val, args, "[Symbol.matchAll]")?;
    let mark = heap.push_gc_roots(&[this_val, JsValue::from_str_id(input_sid)]);
    let res = (|| -> JsResult<JsValue> {
        let (matcher, global, full_unicode) = match heap.pristine_regexp(this_val) {
            // `Construct(%RegExp%, « R, flags »)` copies the matcher of `R`.
            Some(compiled)
                if heap.regexp_species_is_pristine() && heap.regexp_is_regexp_is_pure(this_val) =>
            {
                let k_last = heap.regexp_pristine.last_index;
                let re_oid = this_val.as_obj_id().expect("pristine RegExp is an object");
                let last_index = heap.to_number(heap.get_object_prop(re_oid, k_last));
                let clone_oid = heap.alloc_regexp_compiled(compiled.clone());
                heap.set_object_prop(
                    clone_oid,
                    k_last,
                    JsValue::from_number(to_length(last_index) as f64),
                );
                let flags = compiled.flags;
                (
                    JsValue::from_obj_id(clone_oid),
                    flags.global,
                    flags.unicode || flags.unicode_sets,
                )
            }
            _ => regexp_protocol::match_all_matcher(heap, invoker, this_val)?,
        };
        heap.temp_roots.push(matcher);
        let it = heap.alloc_lazy_regexp_string_iterator(matcher, input_sid, global, full_unicode);
        Ok(JsValue::from_obj_id(it))
    })();
    heap.truncate_gc_roots(mark);
    res
}

pub fn regexp_sym_search(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let input_sid = symbol_method_input(heap, invoker, this_val, args, "[Symbol.search]")?;
    // The generic algorithm sets `lastIndex` to 0 and back, which throws when
    // `lastIndex` is not writable. The fast path does not touch `lastIndex`.
    let fast = heap
        .pristine_regexp(this_val)
        .filter(|_| last_index_writable(heap, this_val));
    let Some(compiled) = fast else {
        let mark = heap.push_gc_roots(&[this_val, JsValue::from_str_id(input_sid)]);
        let res = regexp_protocol::sym_search(heap, invoker, this_val, input_sid);
        heap.truncate_gc_roots(mark);
        return res;
    };
    let full_unicode = compiled.flags.unicode || compiled.flags.unicode_sets;
    ensure_heap_input_cache(heap, input_sid, full_unicode);
    let matched = {
        let u16_input = borrow_heap_input(heap, input_sid, full_unicode);
        compiled.exec_at_input(&u16_input, 0)
    };
    match matched {
        Some(m) => {
            let re_oid = this_val.as_obj_id().expect("pristine RegExp is an object");
            heap.record_regexp_legacy_match(re_oid, input_sid, &m);
            let su = m.captures[0].map(|(s, _)| s).unwrap_or(0);
            Ok(JsValue::from_number(su as f64))
        }
        None => Ok(JsValue::from_i32(-1)),
    }
}

pub fn regexp_sym_replace(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let repl_val = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let mark = heap.push_gc_roots(&[this_val, repl_val]);
    let res = (|| -> JsResult<JsValue> {
        let input_sid = symbol_method_input(heap, invoker, this_val, args, "[Symbol.replace]")?;
        heap.temp_roots.push(JsValue::from_str_id(input_sid));
        let is_fn = heap.is_callable_val(repl_val);
        let repl_sid = if is_fn {
            None
        } else {
            let sid = heap.to_string_checked(invoker, repl_val)?;
            heap.temp_roots.push(JsValue::from_str_id(sid));
            Some(sid)
        };
        match heap.pristine_regexp(this_val) {
            // The fast template parser reads UTF-8. Use GetSubstitution on
            // exact code units when the template contains a lone surrogate.
            Some(compiled) if repl_sid.is_none_or(|sid| heap.unpaired_units(sid).is_none()) => {
                let re_oid = this_val.as_obj_id().expect("pristine RegExp is an object");
                let repl_str = repl_sid.map(|sid| heap.get_str(sid).to_owned());
                sym_replace_fast(
                    heap, invoker, re_oid, &compiled, input_sid, repl_val, repl_str,
                )
            }
            _ => {
                let template = repl_sid.map(|sid| heap.string_units(sid));
                regexp_protocol::sym_replace(
                    heap,
                    invoker,
                    this_val,
                    input_sid,
                    repl_val,
                    template.as_deref(),
                )
            }
        }
    })();
    heap.truncate_gc_roots(mark);
    res
}

fn sym_replace_fast(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    re_oid: ObjId,
    compiled: &CompiledRegExp,
    input_sid: StrId,
    repl_val: JsValue,
    repl_str: Option<String>,
) -> JsResult<JsValue> {
    let is_fn = repl_str.is_none();
    let repl_str = repl_str.unwrap_or_default();
    let k_last = heap.intern("lastIndex");
    if compiled.flags.global {
        set_last_index(heap, invoker, re_oid, JsValue::from_i32(0))?;
    }

    let mut matches = Vec::new();
    let full_unicode = compiled.flags.unicode || compiled.flags.unicode_sets;
    while let Some(m) = regexp_exec_match(heap, invoker, re_oid, compiled, input_sid)? {
        let (su, eu) = m.captures[0].unwrap_or((0, 0));
        matches.push(m);
        if !compiled.flags.global {
            break;
        }
        if su == eu {
            let cur = heap.to_number(heap.get_object_prop(re_oid, k_last)) as usize;
            let next = {
                let u16_input = borrow_heap_input(heap, input_sid, full_unicode);
                advance_string_index(&u16_input, cur, full_unicode)
            };
            set_last_index(heap, invoker, re_oid, JsValue::from_number(next as f64))?;
        }
    }

    // No user code runs between the matches, so only the last one is
    // observable in the legacy static properties, also to the replacer.
    let Some(last_match) = matches.last() else {
        return Ok(JsValue::from_str_id(input_sid));
    };
    heap.record_regexp_legacy_match(re_oid, input_sid, last_match);

    ensure_heap_input_cache(heap, input_sid, full_unicode);
    let mut out = {
        let u16_input = borrow_heap_input(heap, input_sid, full_unicode);
        ReplaceOutput::for_input(&u16_input)
    };
    let mut last_end = 0usize;
    if is_fn {
        for m in matches {
            let (su, eu) = m.captures[0].unwrap_or((0, 0));
            if su < last_end {
                continue;
            }
            ensure_heap_input_cache(heap, input_sid, full_unicode);
            {
                let u16_input = borrow_heap_input(heap, input_sid, full_unicode);
                out.push_input_slice(&u16_input, last_end, su);
            }
            let mut cb_args = Vec::with_capacity(m.captures.len() + 3);
            for cap in &m.captures {
                if let Some((cs, ce)) = *cap {
                    cb_args.push(JsValue::from_str_id(alloc_heap_input_slice(
                        heap,
                        input_sid,
                        full_unicode,
                        cs,
                        ce,
                    )));
                } else {
                    cb_args.push(JsValue::UNDEFINED);
                }
            }
            cb_args.push(JsValue::from_number(su as f64));
            cb_args.push(JsValue::from_str_id(input_sid));
            if !compiled.named_groups.is_empty() {
                let gobj = heap.alloc_object_with_proto(None);
                for (name, ids) in &compiled.named_groups {
                    let mv = ids
                        .iter()
                        .find_map(|&id| {
                            m.captures
                                .get(id)
                                .copied()
                                .flatten()
                                .and_then(|_| cb_args.get(id).copied())
                        })
                        .unwrap_or(JsValue::UNDEFINED);
                    let kn = heap.intern(name);
                    heap.set_object_prop(gobj, kn, mv);
                }
                cb_args.push(JsValue::from_obj_id(gobj));
            }
            let r = invoker.invoke(heap, repl_val, JsValue::UNDEFINED, &cb_args)?;
            let rsid = heap.to_string_checked(invoker, r)?;
            if let Some(units) = heap.unpaired_units(rsid) {
                if let ReplaceOutput::Ascii(prefix) = &out {
                    out = ReplaceOutput::Utf16(prefix.encode_utf16().collect());
                }
                if let ReplaceOutput::Utf16(buf) = &mut out {
                    buf.extend_from_slice(units);
                }
            } else {
                out.push_str(heap.get_str(rsid));
            }
            last_end = eu;
        }
        ensure_heap_input_cache(heap, input_sid, full_unicode);
        let u16_input = borrow_heap_input(heap, input_sid, full_unicode);
        out.push_input_slice(&u16_input, last_end, u16_input.len());
    } else {
        let u16_input = borrow_heap_input(heap, input_sid, full_unicode);
        for m in matches {
            let (su, eu) = m.captures[0].unwrap_or((0, 0));
            if su < last_end {
                continue;
            }
            out.push_input_slice(&u16_input, last_end, su);
            expand_replacement_template(
                &repl_str,
                &u16_input,
                su,
                eu,
                &m,
                &compiled.named_groups,
                &mut out,
            );
            last_end = eu;
        }
        out.push_input_slice(&u16_input, last_end, u16_input.len());
    }
    Ok(JsValue::from_str_id(out.allocate(heap)))
}

fn expand_replacement_template(
    template: &str,
    input: &Utf16Input<'_>,
    su: usize,
    eu: usize,
    m: &RegExpMatch,
    named_groups: &[(String, Vec<usize>)],
    out: &mut ReplaceOutput,
) {
    let bytes = template.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'$' && i + 1 < bytes.len() {
            match bytes[i + 1] {
                b'$' => {
                    out.push_char('$');
                    i += 2;
                    continue;
                }
                b'&' => {
                    out.push_input_slice(input, su, eu);
                    i += 2;
                    continue;
                }
                b'`' => {
                    out.push_input_slice(input, 0, su);
                    i += 2;
                    continue;
                }
                b'\'' => {
                    out.push_input_slice(input, eu, input.len());
                    i += 2;
                    continue;
                }
                b'0'..=b'9' => {
                    let d1 = (bytes[i + 1] - b'0') as usize;
                    let mut idx = d1;
                    let mut step = 2;
                    if i + 2 < bytes.len() && bytes[i + 2].is_ascii_digit() {
                        let d2 = d1 * 10 + (bytes[i + 2] - b'0') as usize;
                        if d2 > 0 && d2 < m.captures.len() {
                            idx = d2;
                            step = 3;
                        }
                    }
                    if idx > 0 && idx < m.captures.len() {
                        if let Some((cs, ce)) = m.captures[idx] {
                            out.push_input_slice(input, cs, ce);
                        }
                        i += step;
                        continue;
                    }
                }
                b'<' if !named_groups.is_empty() => {
                    if let Some(close) = template[i + 2..].find('>') {
                        let name = &template[i + 2..i + 2 + close];
                        if let Some((_, ids)) = named_groups.iter().find(|(n, _)| n == name)
                            && let Some((cs, ce)) = ids
                                .iter()
                                .find_map(|&id| m.captures.get(id).copied().flatten())
                        {
                            out.push_input_slice(input, cs, ce);
                        }
                        i = i + 2 + close + 1;
                        continue;
                    }
                }
                _ => {}
            }
        }
        let ch = template[i..].chars().next().unwrap();
        out.push_char(ch);
        i += ch.len_utf8();
    }
}

pub fn regexp_sym_split(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let limit_arg = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let mark = heap.push_gc_roots(&[this_val, limit_arg]);
    let res = (|| -> JsResult<JsValue> {
        let input_sid = symbol_method_input(heap, invoker, this_val, args, "[Symbol.split]")?;
        heap.temp_roots.push(JsValue::from_str_id(input_sid));
        match heap.pristine_regexp(this_val) {
            Some(compiled)
                if heap.regexp_species_is_pristine() && heap.regexp_is_regexp_is_pure(this_val) =>
            {
                // The splitter is a copy of `this_val` with the `y` flag, so
                // later changes to `this_val` do not affect it. It is created
                // only when needed: user code cannot observe it before then.
                let limit = if limit_arg.is_undefined() {
                    u32::MAX
                } else {
                    let n = heap.to_number_checked(invoker, limit_arg)?;
                    heap.to_uint32_val(JsValue::from_number(n))
                };
                // `ToUint32(limit)` can run user code that replaces
                // `RegExp.prototype.exec`, which the splitter inherits.
                if heap.regexp_proto_exec_is_builtin() {
                    return Ok(sym_split_fast(heap, &compiled, input_sid, limit as usize));
                }
                let flags = compiled.flags;
                let mut new_flags = flags.canonical_string();
                if !flags.sticky {
                    new_flags.push('y');
                }
                let splitter = JsValue::from_obj_id(
                    heap.alloc_regexp_compiled(compiled.with_flags(&new_flags)?),
                );
                heap.temp_roots.push(splitter);
                regexp_protocol::split_with_splitter(
                    heap,
                    invoker,
                    splitter,
                    input_sid,
                    limit,
                    flags.unicode || flags.unicode_sets,
                )
            }
            _ => regexp_protocol::sym_split(heap, invoker, this_val, input_sid, limit_arg),
        }
    })();
    heap.truncate_gc_roots(mark);
    res
}

fn sym_split_fast(
    heap: &mut Heap,
    compiled: &CompiledRegExp,
    input_sid: StrId,
    limit: usize,
) -> JsValue {
    if limit == 0 {
        return JsValue::from_arr_id(heap.alloc_array(Vec::new()));
    }
    let full_unicode = compiled.flags.unicode || compiled.flags.unicode_sets;
    ensure_heap_input_cache(heap, input_sid, full_unicode);
    let input_len = borrow_heap_input(heap, input_sid, full_unicode).len();
    let non_sticky: Cow<'_, CompiledRegExp> = if compiled.flags.sticky {
        let mut cloned = (*compiled).clone();
        cloned.flags.sticky = false;
        Cow::Owned(cloned)
    } else {
        Cow::Borrowed(compiled)
    };

    // The splitter is a new `%RegExp%` object, so each of its matches updates
    // the legacy static properties.
    if input_len == 0 {
        let matched = {
            let u16_input = borrow_heap_input(heap, input_sid, full_unicode);
            non_sticky.exec_at_input(&u16_input, 0)
        };
        if let Some(m) = &matched {
            heap.regexp_pristine.legacy.record(input_sid, m);
        }
        let parts = if matched.is_some() {
            Vec::new()
        } else {
            vec![JsValue::from_str_id(heap.well_known.empty)]
        };
        return JsValue::from_arr_id(heap.alloc_array(parts));
    }

    let mut parts = Vec::new();
    let mut last_end = 0usize;
    let mut search_from = 0usize;

    while search_from < input_len {
        let Some(m) = ({
            let u16_input = borrow_heap_input(heap, input_sid, full_unicode);
            non_sticky.exec_at_input(&u16_input, search_from)
        }) else {
            break;
        };
        let (su, eu) = m.captures[0].unwrap_or((search_from, search_from));
        if su == input_len && eu == input_len {
            break;
        }
        heap.regexp_pristine.legacy.record(input_sid, &m);
        if su == eu && eu == last_end {
            // Advance by one code unit / code point to avoid empty split at `last_end`.
            let u16_input = borrow_heap_input(heap, input_sid, full_unicode);
            search_from = advance_string_index(&u16_input, search_from, full_unicode);
            continue;
        }
        let seg = JsValue::from_str_id(alloc_heap_input_slice(
            heap,
            input_sid,
            full_unicode,
            last_end,
            su,
        ));
        parts.push(seg);
        if parts.len() >= limit {
            return JsValue::from_arr_id(heap.alloc_array(parts));
        }
        for cap in m.captures.iter().skip(1) {
            let v = match *cap {
                Some((cs, ce)) => JsValue::from_str_id(alloc_heap_input_slice(
                    heap,
                    input_sid,
                    full_unicode,
                    cs,
                    ce,
                )),
                None => JsValue::UNDEFINED,
            };
            parts.push(v);
            if parts.len() >= limit {
                return JsValue::from_arr_id(heap.alloc_array(parts));
            }
        }
        last_end = eu;
        search_from = eu;
        if su == eu {
            let u16_input = borrow_heap_input(heap, input_sid, full_unicode);
            search_from = advance_string_index(&u16_input, search_from, full_unicode);
        }
    }
    let tail = JsValue::from_str_id(alloc_heap_input_slice(
        heap,
        input_sid,
        full_unicode,
        last_end,
        input_len,
    ));
    parts.push(tail);
    JsValue::from_arr_id(heap.alloc_array(parts))
}
