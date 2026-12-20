//! Hidden classes (Shapes) and monomorphic inline caches for O(1) object property access.

use std::cell::Cell;

use rustc_hash::FxHashMap;
use sje_value::StrId;

/// Sentinel indicating an uninitialized inline cache entry.
pub const IC_UNINITIALIZED: u32 = u32::MAX;

/// Maximum number of inline shape transitions before falling back to dictionary mode.
pub const MAX_SHAPE_PROPERTIES: usize = 64;

/// Maximum number of keys scanned linearly before populating `key_to_slot`.
const SMALL_SHAPE_LINEAR_LIMIT: usize = 8;

/// Number of inline transition entries stored directly in each `Shape`.
///
/// While `transitions` is empty, `inline_transitions[..inline_transitions_len]`
/// holds every outgoing edge with zero heap allocation. Once a shape has more
/// than `INLINE_TRANSITIONS` outgoing edges, all edges are stored in
/// `transitions` and `inline_transitions` acts as a 2-entry MRU cache so hot
/// hubs like `EMPTY_SHAPE_ID` still hit without hashing.
const INLINE_TRANSITIONS: usize = 2;

/// Monomorphic property inline cache slot.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShapeIc {
    pub shape_id: u32,
    pub slot: u32,
}

impl Default for ShapeIc {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

impl ShapeIc {
    #[inline(always)]
    pub const fn new() -> Self {
        Self {
            shape_id: IC_UNINITIALIZED,
            slot: 0,
        }
    }
}

/// Hidden class describing an object's property layout.
#[derive(Clone, Debug)]
pub struct Shape {
    pub id: u32,
    pub keys: Vec<StrId>,
    /// Whether `keys` holds an array index key, or `None` until a caller computes it.
    /// `keys` never changes, so the answer stays valid.
    has_index_key: Cell<Option<bool>>,
    key_to_slot: FxHashMap<StrId, u32>,
    inline_transitions: [(StrId, u32); INLINE_TRANSITIONS],
    inline_transitions_len: u8,
    transitions: FxHashMap<StrId, u32>,
}

/// Arena of immutable transition-tree shapes.
#[derive(Debug)]
pub struct ShapeTable {
    shapes: Vec<Shape>,
    last_lit_keys: [StrId; 4],
    last_lit_shape: u32,
}

impl Default for ShapeTable {
    fn default() -> Self {
        Self::new()
    }
}

impl ShapeTable {
    /// Root empty shape id.
    pub const EMPTY_SHAPE_ID: u32 = 0;

    /// Creates a new shape table containing the empty root shape (`id = 0`).
    pub fn new() -> Self {
        Self {
            shapes: vec![Shape {
                id: 0,
                keys: Vec::new(),
                has_index_key: Cell::new(Some(false)),
                key_to_slot: FxHashMap::default(),
                inline_transitions: [(StrId(u32::MAX), 0); INLINE_TRANSITIONS],
                inline_transitions_len: 0,
                transitions: FxHashMap::default(),
            }],
            last_lit_keys: [StrId(u32::MAX); 4],
            last_lit_shape: 0,
        }
    }

    /// Resolves (or creates) the hidden-class shape reached from `EMPTY_SHAPE_ID`
    /// by appending `N` distinct interned keys (`1 <= N <= 4`) in order.
    #[inline]
    pub fn resolve_literal_shape<const N: usize>(&mut self, keys: [StrId; N]) -> u32 {
        debug_assert!((1..=4).contains(&N));
        let mut padded = [StrId(u32::MAX); 4];
        for i in 0..N {
            debug_assert_ne!(keys[i], StrId(u32::MAX));
            padded[i] = keys[i];
        }
        if self.last_lit_keys == padded {
            return self.last_lit_shape;
        }
        self.resolve_literal_shape_slow(&keys, padded)
    }

    #[cold]
    #[inline(never)]
    fn resolve_literal_shape_slow(&mut self, keys: &[StrId], padded: [StrId; 4]) -> u32 {
        let mut shape_id = Self::EMPTY_SHAPE_ID;
        for &key in keys {
            debug_assert!(self.lookup_slot(shape_id, key).is_none());
            shape_id = self
                .transition(shape_id, key)
                .expect("literal property count fits within MAX_SHAPE_PROPERTIES")
                .0;
        }
        self.last_lit_keys = padded;
        self.last_lit_shape = shape_id;
        shape_id
    }

    /// Returns whether the shape `id` has a key for which `is_index` returns `true`,
    /// and caches the answer in the shape.
    pub fn has_index_key(&self, id: u32, is_index: impl Fn(StrId) -> bool) -> bool {
        let shape = &self.shapes[id as usize];
        if let Some(known) = shape.has_index_key.get() {
            return known;
        }
        let found = shape.keys.iter().any(|&k| is_index(k));
        shape.has_index_key.set(Some(found));
        found
    }

    #[inline(always)]
    pub fn get(&self, id: u32) -> &Shape {
        &self.shapes[id as usize]
    }

    /// Looks up the slot index of `key` in `shape_id`.
    #[inline]
    pub fn lookup_slot(&self, shape_id: u32, key: StrId) -> Option<u32> {
        let shape = &self.shapes[shape_id as usize];
        let len = shape.keys.len();
        if len == 0 {
            return None;
        }
        if len <= SMALL_SHAPE_LINEAR_LIMIT {
            for (i, &k) in shape.keys.iter().enumerate() {
                if k == key {
                    return Some(i as u32);
                }
            }
            return None;
        }
        shape.key_to_slot.get(&key).copied()
    }

    /// Looks up an existing outgoing transition from `shape_id` for `key` without creating one.
    #[inline]
    pub fn lookup_transition(&self, shape_id: u32, key: StrId) -> Option<u32> {
        let shape = &self.shapes[shape_id as usize];
        let inline_len = shape.inline_transitions_len as usize;
        if inline_len > 0 {
            if shape.inline_transitions[0].0 == key {
                return Some(shape.inline_transitions[0].1);
            }
            if inline_len > 1 && shape.inline_transitions[1].0 == key {
                return Some(shape.inline_transitions[1].1);
            }
        }
        if !shape.transitions.is_empty() {
            return shape.transitions.get(&key).copied();
        }
        None
    }

    /// Transitions `shape_id` by appending `key`, returning `(new_shape_id, slot_index)`.
    /// Returns `None` if adding `key` exceeds `MAX_SHAPE_PROPERTIES`.
    #[inline]
    pub fn transition(&mut self, shape_id: u32, key: StrId) -> Option<(u32, u32)> {
        let shape = &mut self.shapes[shape_id as usize];
        let slot = shape.keys.len() as u32;
        let inline_len = shape.inline_transitions_len as usize;
        if inline_len > 0 {
            if shape.inline_transitions[0].0 == key {
                return Some((shape.inline_transitions[0].1, slot));
            }
            if inline_len > 1 && shape.inline_transitions[1].0 == key {
                return Some((shape.inline_transitions[1].1, slot));
            }
        }
        if !shape.transitions.is_empty()
            && let Some(&next_id) = shape.transitions.get(&key)
        {
            shape.inline_transitions[1] = shape.inline_transitions[0];
            shape.inline_transitions[0] = (key, next_id);
            return Some((next_id, slot));
        }
        self.transition_slow(shape_id, key)
    }

    #[cold]
    fn transition_slow(&mut self, shape_id: u32, key: StrId) -> Option<(u32, u32)> {
        let current_len = self.shapes[shape_id as usize].keys.len();
        if current_len >= MAX_SHAPE_PROPERTIES {
            return None;
        }

        let new_id = self.shapes.len() as u32;
        let slot = current_len as u32;
        let mut keys = Vec::with_capacity(current_len + 1);
        keys.extend_from_slice(&self.shapes[shape_id as usize].keys);
        keys.push(key);

        let key_to_slot = if keys.len() > SMALL_SHAPE_LINEAR_LIMIT {
            let parent = &self.shapes[shape_id as usize];
            if parent.key_to_slot.is_empty() {
                let mut map = FxHashMap::with_capacity_and_hasher(keys.len(), Default::default());
                for (i, &k) in keys.iter().enumerate() {
                    map.insert(k, i as u32);
                }
                map
            } else {
                let mut map = parent.key_to_slot.clone();
                map.insert(key, slot);
                map
            }
        } else {
            FxHashMap::default()
        };

        self.shapes.push(Shape {
            id: new_id,
            keys,
            has_index_key: Cell::new(None),
            key_to_slot,
            inline_transitions: [(StrId(u32::MAX), 0); INLINE_TRANSITIONS],
            inline_transitions_len: 0,
            transitions: FxHashMap::default(),
        });

        let parent = &mut self.shapes[shape_id as usize];
        let inline_len = parent.inline_transitions_len as usize;
        if parent.transitions.is_empty() && inline_len < INLINE_TRANSITIONS {
            parent.inline_transitions[inline_len] = (key, new_id);
            parent.inline_transitions_len = (inline_len + 1) as u8;
        } else {
            if parent.transitions.is_empty() {
                for &(k, next_id) in &parent.inline_transitions[..inline_len] {
                    parent.transitions.insert(k, next_id);
                }
            }
            parent.transitions.insert(key, new_id);
            parent.inline_transitions[1] = parent.inline_transitions[0];
            parent.inline_transitions[0] = (key, new_id);
            parent.inline_transitions_len = INLINE_TRANSITIONS as u8;
        }
        Some((new_id, slot))
    }
}
