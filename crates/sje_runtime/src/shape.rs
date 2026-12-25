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
    /// Id of the shape this one was reached from, or [`NO_PARENT`] for the root.
    parent: u32,
    /// Whether the shape may hold a key that is interned only weakly, so the garbage
    /// collector can free the shape when no live object uses it.
    collectible: bool,
    pub keys: Vec<StrId>,
    /// Whether `keys` holds an array index key, or `None` until a caller computes it.
    /// `keys` never changes, so the answer stays valid.
    has_index_key: Cell<Option<bool>>,
    key_to_slot: FxHashMap<StrId, u32>,
    inline_transitions: [(StrId, u32); INLINE_TRANSITIONS],
    inline_transitions_len: u8,
    transitions: FxHashMap<StrId, u32>,
}

/// Sets bit `id` of `bits`, and returns whether it was clear.
#[inline]
fn set_bit(bits: &mut [u64], id: u32) -> bool {
    let word = &mut bits[(id >> 6) as usize];
    let bit = 1u64 << (id & 63);
    let was_clear = *word & bit == 0;
    *word |= bit;
    was_clear
}

/// Panics because the code used the shape `id` after the garbage collector freed it.
#[cold]
#[inline(never)]
fn freed_shape(id: u32) -> ! {
    panic!("shape {id} was freed by the garbage collector")
}

/// Parent id of the root shape.
const NO_PARENT: u32 = u32::MAX;

impl Shape {
    /// Removes the outgoing transition for `key`.
    fn remove_transition(&mut self, key: StrId) {
        let sentinel = (StrId(u32::MAX), 0);
        if self.transitions.is_empty() {
            let len = self.inline_transitions_len as usize;
            if let Some(i) = self.inline_transitions[..len]
                .iter()
                .position(|e| e.0 == key)
            {
                self.inline_transitions[i] = self.inline_transitions[len - 1];
                self.inline_transitions[len - 1] = sentinel;
                self.inline_transitions_len -= 1;
            }
            return;
        }
        self.transitions.remove(&key);
        for entry in &mut self.inline_transitions {
            if entry.0 == key {
                *entry = sentinel;
            }
        }
        if self.transitions.is_empty() {
            // Back to the inline layout, which holds every edge.
            self.inline_transitions = [sentinel; INLINE_TRANSITIONS];
            self.inline_transitions_len = 0;
        }
    }
}

/// Arena of immutable transition-tree shapes.
///
/// Shape ids are never reused, so an id that a cache still holds never names a different
/// shape. The garbage collector frees a shape that has a weakly interned key and that no
/// live object uses, and a freed shape keeps only an empty table entry.
#[derive(Debug)]
pub struct ShapeTable {
    shapes: Vec<Option<Box<Shape>>>,
    last_lit_keys: [StrId; 4],
    last_lit_shape: u32,
    /// Ids of the shapes that the garbage collector may free.
    collectible: Vec<u32>,
    /// Bit set of the weakly interned string ids; see [`Self::set_weak_key`].
    weak_keys: Vec<u64>,
    /// Number of freed shapes.
    freed: usize,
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
            shapes: vec![Some(Box::new(Shape {
                id: 0,
                parent: NO_PARENT,
                collectible: false,
                keys: Vec::new(),
                has_index_key: Cell::new(Some(false)),
                key_to_slot: FxHashMap::default(),
                inline_transitions: [(StrId(u32::MAX), 0); INLINE_TRANSITIONS],
                inline_transitions_len: 0,
                transitions: FxHashMap::default(),
            }))],
            last_lit_keys: [StrId(u32::MAX); 4],
            last_lit_shape: 0,
            collectible: Vec::new(),
            weak_keys: Vec::new(),
            freed: 0,
        }
    }

    /// Returns the live shape `id`.
    #[inline(always)]
    fn shape(&self, id: u32) -> &Shape {
        match &self.shapes[id as usize] {
            Some(shape) => shape,
            None => freed_shape(id),
        }
    }

    /// Returns the live shape `id` for mutation.
    #[inline(always)]
    fn shape_mut(&mut self, id: u32) -> &mut Shape {
        match &mut self.shapes[id as usize] {
            Some(shape) => shape,
            None => freed_shape(id),
        }
    }

    /// Records that `key` is a weakly interned string, so a shape that gets `key` as a key
    /// is collectible.
    pub fn set_weak_key(&mut self, key: StrId) {
        let word = (key.0 >> 6) as usize;
        if word >= self.weak_keys.len() {
            self.weak_keys.resize(word + 1, 0);
        }
        self.weak_keys[word] |= 1 << (key.0 & 63);
    }

    /// Records that `key` is no longer a weakly interned string.
    pub fn clear_weak_key(&mut self, key: StrId) {
        if let Some(word) = self.weak_keys.get_mut((key.0 >> 6) as usize) {
            *word &= !(1 << (key.0 & 63));
        }
    }

    #[inline]
    fn is_weak_key(&self, key: StrId) -> bool {
        self.weak_keys
            .get((key.0 >> 6) as usize)
            .is_some_and(|word| word & (1 << (key.0 & 63)) != 0)
    }

    /// Returns the number of shapes that the garbage collector has not freed.
    pub fn live_len(&self) -> usize {
        self.shapes.len() - self.freed
    }

    /// Returns whether the garbage collector may free some shape.
    #[inline]
    pub fn has_collectible(&self) -> bool {
        !self.collectible.is_empty()
    }

    /// Frees the collectible shapes that no live shape needs, and returns how many it freed.
    ///
    /// `used` lists the distinct shapes of the live objects. A shape stays when it is in
    /// `used` or is an ancestor of such a shape, because a transition reaches a shape through
    /// its parent. `mark_key` is called for each key of a live shape. A collectible shape
    /// whose keys are all pinned by now stays and stops being collectible.
    pub fn collect(&mut self, used: &[u32], mut mark_key: impl FnMut(StrId)) -> usize {
        let mut live = vec![0u64; self.shapes.len().div_ceil(64)];
        for &id in used {
            if !set_bit(&mut live, id) {
                continue;
            }
            let shape = self.shape(id);
            for &key in &shape.keys {
                mark_key(key);
            }
            let mut parent = shape.parent;
            while parent != NO_PARENT && set_bit(&mut live, parent) {
                parent = self.shape(parent).parent;
            }
        }
        let mut freed = 0;
        let mut kept = Vec::new();
        for id in core::mem::take(&mut self.collectible) {
            let word = live[(id >> 6) as usize];
            if word & (1 << (id & 63)) != 0 {
                kept.push(id);
                continue;
            }
            if !self.shape(id).keys.iter().any(|&key| self.is_weak_key(key)) {
                self.shape_mut(id).collectible = false;
                continue;
            }
            let (parent, key) = {
                let shape = self.shape(id);
                (
                    shape.parent,
                    *shape.keys.last().expect("collectible shape has a key"),
                )
            };
            if let Some(Some(parent)) = self.shapes.get_mut(parent as usize) {
                parent.remove_transition(key);
            }
            self.shapes[id as usize] = None;
            freed += 1;
        }
        self.collectible = kept;
        self.freed += freed;
        // A cached literal key can name a string that the collector frees next.
        self.last_lit_keys = [StrId(u32::MAX); 4];
        self.last_lit_shape = 0;
        freed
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
        let shape = self.shape(id);
        if let Some(known) = shape.has_index_key.get() {
            return known;
        }
        let found = shape.keys.iter().any(|&k| is_index(k));
        shape.has_index_key.set(Some(found));
        found
    }

    #[inline(always)]
    pub fn get(&self, id: u32) -> &Shape {
        self.shape(id)
    }

    /// Looks up the slot index of `key` in `shape_id`.
    #[inline]
    pub fn lookup_slot(&self, shape_id: u32, key: StrId) -> Option<u32> {
        let shape = self.shape(shape_id);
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
        let shape = self.shape(shape_id);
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
        let shape = self.shape_mut(shape_id);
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
        let current_len = self.shape(shape_id).keys.len();
        // Ids are never reused, so the table can run out of them.
        if current_len >= MAX_SHAPE_PROPERTIES || self.shapes.len() >= NO_PARENT as usize {
            return None;
        }

        let new_id = self.shapes.len() as u32;
        let slot = current_len as u32;
        let mut keys = Vec::with_capacity(current_len + 1);
        keys.extend_from_slice(&self.shape(shape_id).keys);
        keys.push(key);

        let key_to_slot = if keys.len() > SMALL_SHAPE_LINEAR_LIMIT {
            let parent = self.shape(shape_id);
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

        let collectible = self.shape(shape_id).collectible || self.is_weak_key(key);
        if collectible {
            self.collectible.push(new_id);
        }
        self.shapes.push(Some(Box::new(Shape {
            id: new_id,
            parent: shape_id,
            collectible,
            keys,
            has_index_key: Cell::new(None),
            key_to_slot,
            inline_transitions: [(StrId(u32::MAX), 0); INLINE_TRANSITIONS],
            inline_transitions_len: 0,
            transitions: FxHashMap::default(),
        })));

        let parent = self.shape_mut(shape_id);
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
