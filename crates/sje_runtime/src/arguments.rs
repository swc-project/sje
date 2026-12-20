//! Arguments exotic objects (ECMA-262 10.4.4).
//!
//! A mapped arguments object shares its index properties with the parameters of its
//! function: the function keeps each mapped parameter in an upvalue cell, and the
//! [`ExoticObject::MappedArguments`] payload of the object maps each argument index to
//! the cell of its parameter. While an index is mapped, the cell holds the value of the
//! property, so the property operations read and write the cell. Deleting the property,
//! or redefining it as an accessor or a non-writable property, removes the mapping.

use sje_value::{JsValue, NativeFnId, ObjId};

use crate::{
    error::{JsError, JsResult},
    exotic::ExoticObject,
    heap::{Heap, JsInvoker, PropKey, UpvalueId},
    proxy_reflect::{PropertyDescriptor, parse_canonical_array_index},
};

/// The `[[ParameterMap]]` of a mapped arguments object: the upvalue cell of the
/// parameter that each argument index is mapped to, or `None` for an index without a
/// mapping.
#[derive(Clone, Debug)]
pub struct MappedArgumentsState {
    pub cells: Vec<Option<UpvalueId>>,
}

/// The `callee` property of a new arguments object.
#[derive(Clone, Copy, Debug)]
pub enum ArgumentsCallee {
    /// A mapped arguments object: `callee` is a data property with the function.
    Function(JsValue),
    /// An unmapped arguments object: `callee` is an accessor property whose getter and
    /// setter throw a `TypeError`.
    Thrower,
}

fn throw_type_error(
    _: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    Err(JsError::type_error(
        "'callee' of an unmapped arguments object cannot be accessed",
    ))
}

impl Heap {
    /// Returns the `%ThrowTypeError%` function of the realm. The built-ins register it; a
    /// heap without them registers a thrower on first use.
    fn throw_type_error_fn(&mut self) -> NativeFnId {
        if let Some(id) = self.throw_type_error {
            return id;
        }
        let id = self.register_native_fn("", 0, throw_type_error);
        self.throw_type_error = Some(id);
        id
    }

    /// Allocates an arguments object for the argument values `args`
    /// (ECMA-262 CreateMappedArgumentsObject and CreateUnmappedArgumentsObject).
    ///
    /// `mapped` lists each argument index of a mapped arguments object with the upvalue
    /// cell of its parameter. The cells must hold the argument values.
    pub fn alloc_arguments_object(
        &mut self,
        args: &[JsValue],
        callee: ArgumentsCallee,
        mapped: &[(usize, UpvalueId)],
    ) -> ObjId {
        let obj = self.alloc_object();
        self.mark_arguments_object(obj);
        for (i, &v) in args.iter().enumerate() {
            let k = self.intern(&i.to_string());
            self.set_object_prop(obj, k, v);
        }
        let len_key = self.well_known.length;
        self.define_hidden_prop(
            obj,
            PropKey::Str(len_key),
            JsValue::from_i32(args.len() as i32),
        );
        let sym_iter = self.well_known_symbols.iterator;
        let arr_iter = self.get_object_symbol_prop(self.protos.array_proto, sym_iter);
        self.define_hidden_prop(obj, PropKey::Sym(sym_iter), arr_iter);
        let callee_key = PropKey::Str(self.intern("callee"));
        match callee {
            ArgumentsCallee::Function(func) => self.define_hidden_prop(obj, callee_key, func),
            ArgumentsCallee::Thrower => {
                let thrower = JsValue::from_native_fn_id(self.throw_type_error_fn());
                let _ = self.object_define_own_property(
                    obj,
                    callee_key,
                    None,
                    None,
                    Some(thrower),
                    Some(thrower),
                    Some(false),
                    Some(false),
                );
            }
        }
        if let Some(len) = mapped.iter().map(|&(i, _)| i + 1).max() {
            let mut cells = vec![None; len];
            for &(i, cell) in mapped {
                cells[i] = Some(cell);
            }
            self.get_object_mut(obj)
                .set_exotic(ExoticObject::MappedArguments(Box::new(
                    MappedArgumentsState { cells },
                )));
        }
        obj
    }

    /// Defines a writable, non-enumerable, and configurable data property on a new object.
    fn define_hidden_prop(&mut self, obj: ObjId, key: PropKey, value: JsValue) {
        let _ = self.object_define_own_property(
            obj,
            key,
            Some(value),
            Some(true),
            None,
            None,
            Some(false),
            Some(true),
        );
    }

    /// Returns the upvalue cell of the parameter that `key` of the mapped arguments object
    /// `oid` is mapped to, or `None` if `oid` is not a mapped arguments object or `key`
    /// has no mapping.
    #[inline]
    pub fn mapped_argument_cell(&self, oid: ObjId, key: PropKey) -> Option<UpvalueId> {
        let Some(ExoticObject::MappedArguments(state)) = self.get_object(oid).exotic() else {
            return None;
        };
        let PropKey::Str(key) = key else {
            return None;
        };
        let idx = parse_canonical_array_index(self.get_str(key))?;
        state.cells.get(idx).copied().flatten()
    }

    /// Returns whether `oid` is a mapped arguments object with at least one mapped index.
    pub(crate) fn has_argument_mappings(&self, oid: ObjId) -> bool {
        matches!(
            self.get_object(oid).exotic(),
            Some(ExoticObject::MappedArguments(state)) if state.cells.iter().any(Option::is_some)
        )
    }

    /// Removes the mapping of `key` from the mapped arguments object `oid`.
    pub(crate) fn unmap_argument(&mut self, oid: ObjId, key: PropKey) {
        let PropKey::Str(key) = key else {
            return;
        };
        let Some(idx) = parse_canonical_array_index(self.get_str(key)) else {
            return;
        };
        if let Some(ExoticObject::MappedArguments(state)) = self.get_object_mut(oid).exotic_mut()
            && let Some(cell) = state.cells.get_mut(idx)
        {
            *cell = None;
        }
    }

    /// Runs `[[DefineOwnProperty]]` of the mapped arguments object `oid` for the mapped
    /// index `key` whose parameter is in `cell` (ECMA-262 10.4.4.2).
    pub(crate) fn mapped_arguments_define_own_property(
        &mut self,
        invoker: &mut dyn JsInvoker,
        oid: ObjId,
        key: PropKey,
        cell: UpvalueId,
        desc: PropertyDescriptor,
    ) -> JsResult<bool> {
        // The stored value of a mapped property can be stale. Store the value of the
        // parameter, so that a descriptor without `value` keeps it.
        let current = self.get_upvalue(cell);
        self.force_set_own_raw_value(oid, key, current);
        let is_accessor = desc.get.is_some() || desc.set.is_some();
        let defined = self.object_define_own_property_invoker(
            invoker,
            oid,
            key,
            desc.value,
            desc.writable,
            desc.get,
            desc.set,
            desc.enumerable,
            desc.configurable,
        );
        if !matches!(defined, Ok(true)) {
            // The parameter keeps its value if the property did not change.
            self.set_upvalue(cell, current);
            return defined;
        }
        if is_accessor {
            // The parameter keeps its value, whatever the slot of the accessor holds.
            self.set_upvalue(cell, current);
            self.unmap_argument(oid, key);
        } else {
            if let Some(value) = desc.value {
                self.set_upvalue(cell, value);
            }
            if desc.writable == Some(false) {
                self.unmap_argument(oid, key);
            }
        }
        Ok(true)
    }
}
