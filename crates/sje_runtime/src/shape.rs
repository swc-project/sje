//! Hidden classes (Shapes) and monomorphic inline caches for O(1) object property access.

use rustc_hash::FxHashMap;
use sje_value::StrId;

/// Sentinel indicating an uninitialized inline cache entry.
pub const IC_UNINITIALIZED: u32 = u32::MAX;

/// Maximum number of inline shape transitions before falling back to dictionary mode.
pub const MAX_SHAPE_PROPERTIES: usize = 64;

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
    pub key_to_slot: FxHashMap<StrId, u32>,
    pub transitions: FxHashMap<StrId, u32>,
}

/// Arena of immutable transition-tree shapes.
#[derive(Debug)]
pub struct ShapeTable {
    shapes: Vec<Shape>,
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
                key_to_slot: FxHashMap::default(),
                transitions: FxHashMap::default(),
            }],
        }
    }

    #[inline(always)]
    pub fn get(&self, id: u32) -> &Shape {
        &self.shapes[id as usize]
    }

    /// Looks up the slot index of `key` in `shape_id`.
    #[inline]
    pub fn lookup_slot(&self, shape_id: u32, key: StrId) -> Option<u32> {
        self.shapes[shape_id as usize]
            .key_to_slot
            .get(&key)
            .copied()
    }

    /// Transitions `shape_id` by appending `key`, returning `(new_shape_id, slot_index)`.
    /// Returns `None` if adding `key` exceeds `MAX_SHAPE_PROPERTIES`.
    pub fn transition(&mut self, shape_id: u32, key: StrId) -> Option<(u32, u32)> {
        if let Some(&next_id) = self.shapes[shape_id as usize].transitions.get(&key) {
            let slot = self.shapes[next_id as usize].keys.len() as u32 - 1;
            return Some((next_id, slot));
        }

        let current_len = self.shapes[shape_id as usize].keys.len();
        if current_len >= MAX_SHAPE_PROPERTIES {
            return None;
        }

        let new_id = self.shapes.len() as u32;
        let slot = current_len as u32;
        let mut keys = self.shapes[shape_id as usize].keys.clone();
        keys.push(key);
        let mut key_to_slot = self.shapes[shape_id as usize].key_to_slot.clone();
        key_to_slot.insert(key, slot);

        self.shapes.push(Shape {
            id: new_id,
            keys,
            key_to_slot,
            transitions: FxHashMap::default(),
        });
        self.shapes[shape_id as usize]
            .transitions
            .insert(key, new_id);
        Some((new_id, slot))
    }
}
