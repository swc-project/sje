//! Module namespace exotic objects (ECMA-262 10.4.6).
//!
//! A namespace object has no ordinary string-keyed properties. Its string keys are the
//! export names of its module, which module linking resolves to bindings with
//! [`Heap::set_module_exports`]. The module code writes the values of its own exported
//! bindings with [`Heap::set_module_binding`]. The only ordinary property is the
//! non-writable, non-enumerable, and non-configurable `@@toStringTag`.

use rustc_hash::FxHashMap;
use sje_value::{JsValue, ObjId, StrId};

use crate::{
    JsError, JsResult,
    exotic::ExoticObject,
    heap::{Heap, PropAttrs, PropKey, PropKind},
    proxy_reflect::PropertyDescriptor,
};

/// The binding that an export name of a module namespace object resolves to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModuleBinding {
    /// A binding that a module declares. `module` is the namespace object of that module,
    /// and `name` is an export name under which that module stores the binding value.
    Local { module: ObjId, name: StrId },
    /// The namespace object of a module, from `export * as ns from "m"` or a re-export of
    /// `import * as ns from "m"`.
    Namespace(ObjId),
}

/// The state of a module namespace exotic object.
#[derive(Clone, Debug, Default)]
pub struct ModuleNamespaceState {
    /// The values of the exported bindings that the module itself declares, keyed by
    /// export name. A name without an entry is an uninitialized binding.
    pub locals: FxHashMap<StrId, JsValue>,
    /// `[[Exports]]`: the export names, sorted by code unit order.
    pub export_names: Vec<StrId>,
    /// The resolved binding of each name in `export_names`.
    pub bindings: FxHashMap<StrId, ModuleBinding>,
}

impl ModuleNamespaceState {
    /// Calls `f` with every heap value that the state keeps alive.
    pub(crate) fn for_each_value(&self, mut f: impl FnMut(JsValue)) {
        for (&name, &value) in &self.locals {
            f(JsValue::from_str_id(name));
            f(value);
        }
        for (&name, &binding) in &self.bindings {
            f(JsValue::from_str_id(name));
            match binding {
                ModuleBinding::Local { module, name } => {
                    f(JsValue::from_obj_id(module));
                    f(JsValue::from_str_id(name));
                }
                ModuleBinding::Namespace(ns) => f(JsValue::from_obj_id(ns)),
            }
        }
    }
}

/// The attributes of an export of a namespace object.
const EXPORT_ATTRS: PropAttrs = PropAttrs {
    kind: PropKind::Data { writable: true },
    enumerable: true,
    configurable: false,
};

impl Heap {
    /// Allocates a module namespace exotic object without exports. Its `@@toStringTag` is
    /// `"Module"`.
    pub fn alloc_module_namespace(&mut self) -> ObjId {
        let ns = self.alloc_exotic_object(None, ExoticObject::ModuleNamespace(Box::default()));
        let tag = self.well_known_symbols.to_string_tag;
        let module = JsValue::from_str_id(self.intern("Module"));
        self.object_define_own_property(
            ns,
            PropKey::Sym(tag),
            Some(module),
            Some(false),
            None,
            None,
            Some(false),
            Some(false),
        )
        .expect("defining @@toStringTag on a new namespace succeeds");
        self.object_prevent_extensions(ns);
        ns
    }

    /// Returns whether `oid` is a module namespace exotic object.
    #[inline]
    pub fn is_module_namespace(&self, oid: ObjId) -> bool {
        let obj = self.get_object(oid);
        obj.has_exotic() && matches!(obj.exotic(), Some(ExoticObject::ModuleNamespace(_)))
    }

    fn module_namespace(&self, oid: ObjId) -> Option<&ModuleNamespaceState> {
        match self.get_object(oid).exotic() {
            Some(ExoticObject::ModuleNamespace(state)) => Some(state),
            _ => None,
        }
    }

    fn module_namespace_mut(&mut self, oid: ObjId) -> Option<&mut ModuleNamespaceState> {
        match self.get_object_mut(oid).exotic_mut() {
            Some(ExoticObject::ModuleNamespace(state)) => Some(state),
            _ => None,
        }
    }

    /// Initializes or updates the value of the exported binding `name` that the module of
    /// the namespace object `ns` declares.
    pub fn set_module_binding(&mut self, ns: ObjId, name: StrId, value: JsValue) {
        if let Some(state) = self.module_namespace_mut(ns) {
            state.locals.insert(name, value);
        }
    }

    /// Sets `[[Exports]]` of the namespace object `ns` to the export names in `exports`,
    /// with the binding that each name resolves to.
    pub fn set_module_exports(&mut self, ns: ObjId, mut exports: Vec<(StrId, ModuleBinding)>) {
        exports.sort_by(|&(a, _), &(b, _)| {
            self.get_str(a)
                .encode_utf16()
                .cmp(self.get_str(b).encode_utf16())
        });
        if let Some(state) = self.module_namespace_mut(ns) {
            state.export_names = exports.iter().map(|&(name, _)| name).collect();
            state.bindings = exports.into_iter().collect();
        }
    }

    /// Returns the export names of the namespace object `ns` in code unit order.
    pub fn module_export_names(&self, ns: ObjId) -> &[StrId] {
        self.module_namespace(ns)
            .map_or(&[], |state| state.export_names.as_slice())
    }

    /// Returns whether `key` is an export name of the namespace object `ns`.
    pub(crate) fn is_module_export(&self, ns: ObjId, key: StrId) -> bool {
        self.module_namespace(ns)
            .is_some_and(|state| state.bindings.contains_key(&key))
    }

    /// Returns the value of the export `key` of the namespace object `ns`: `None` when
    /// `key` is not an export, and `Some(None)` when its binding is uninitialized.
    pub(crate) fn module_export_value(&self, ns: ObjId, key: StrId) -> Option<Option<JsValue>> {
        match *self.module_namespace(ns)?.bindings.get(&key)? {
            ModuleBinding::Local { module, name } => Some(
                self.module_namespace(module)
                    .and_then(|state| state.locals.get(&name).copied()),
            ),
            ModuleBinding::Namespace(target) => Some(Some(JsValue::from_obj_id(target))),
        }
    }

    /// Reads the export `key` of the namespace object `ns`, as `[[Get]]` and
    /// `[[GetOwnProperty]]` do. Returns `None` when `key` is not an export, and throws a
    /// `ReferenceError` when its binding is uninitialized.
    pub(crate) fn module_export_get(&self, ns: ObjId, key: StrId) -> JsResult<Option<JsValue>> {
        match self.module_export_value(ns, key) {
            None => Ok(None),
            Some(Some(value)) => Ok(Some(value)),
            Some(None) => Err(JsError::reference_error(format!(
                "Cannot access '{}' before initialization",
                self.get_str(key)
            ))),
        }
    }

    /// Throws a `ReferenceError` when an export of the namespace object `ns` is
    /// uninitialized. Operations that read the descriptor of each own property, such as
    /// `Object.keys` and `for-in`, call it.
    pub fn check_module_exports_initialized(&self, ns: ObjId) -> JsResult<()> {
        for &name in self.module_export_names(ns) {
            self.module_export_get(ns, name)?;
        }
        Ok(())
    }

    /// Throws a `ReferenceError` when `oid` is a namespace object and `key` names an
    /// uninitialized export, as `[[GetOwnProperty]]` does.
    pub(crate) fn check_module_export_initialized(&self, oid: ObjId, key: PropKey) -> JsResult<()> {
        if let PropKey::Str(key) = key
            && self.is_module_namespace(oid)
        {
            self.module_export_get(oid, key)?;
        }
        Ok(())
    }

    /// Returns the attributes of the own property `key` of the namespace object `ns`, or
    /// `None` when `key` is a symbol, which the ordinary object holds.
    pub(crate) fn module_namespace_attrs(&self, ns: ObjId, key: StrId) -> Option<PropAttrs> {
        self.is_module_export(ns, key).then_some(EXPORT_ATTRS)
    }

    /// `[[DefineOwnProperty]]` of a module namespace exotic object for the string key
    /// `key` (ECMA-262 10.4.6.6). A symbol key uses the ordinary definition.
    pub(crate) fn module_namespace_define_own_property(
        &mut self,
        ns: ObjId,
        key: StrId,
        desc: &PropertyDescriptor,
    ) -> JsResult<bool> {
        let Some(current) = self.module_export_get(ns, key)? else {
            return Ok(false);
        };
        if desc.configurable == Some(true)
            || desc.enumerable == Some(false)
            || desc.get.is_some()
            || desc.set.is_some()
            || desc.writable == Some(false)
        {
            return Ok(false);
        }
        Ok(desc
            .value
            .is_none_or(|value| self.same_value(value, current)))
    }
}
