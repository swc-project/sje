//! The global environment record (ECMA-262 9.1.1.4).
//!
//! The global environment has two parts. The global object backs its object record, which
//! holds built-ins, `var` and function declarations of scripts, and properties that code
//! adds to the global object. [`Heap::global_lexicals`] is its declarative record, which
//! holds the `let`, `const`, and `class` declarations of scripts.

use sje_value::{JsValue, StrId};

use crate::{
    error::{JsError, JsResult},
    heap::{Heap, JsInvoker, PropKey, PropKind},
};

/// A binding in the declarative record of the global environment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlobalLexical {
    /// The value of the binding, or [`JsValue::EMPTY`] before its declaration runs.
    pub value: JsValue,
    /// Whether the binding is a `let` or `class` binding, not a `const` binding.
    pub mutable: bool,
}

/// The declarations of a script or of eval code that the global environment instantiates.
#[derive(Clone, Copy, Debug, Default)]
pub struct GlobalDeclarationNames<'a> {
    /// Whether the code is eval code (ECMA-262 EvalDeclarationInstantiation). Its bindings
    /// are then deletable.
    pub eval: bool,
    /// Whether the `var` and function bindings of the eval code are in
    /// [`Heap::eval_bindings`]: non-strict eval code from a direct eval call in a function,
    /// and strict eval code that contains a direct eval call.
    pub in_function: bool,
    /// The `let`, `const`, and `class` names, with `true` for `const`. The lexical names of
    /// eval code are only the ones of eval code that contains a direct eval call, and their
    /// bindings are in [`Heap::eval_bindings`].
    pub lexical: &'a [(StrId, bool)],
    /// The names of the top-level function declarations.
    pub functions: &'a [StrId],
    /// The `var` names that are not function names.
    pub vars: &'a [StrId],
    /// The Annex B.3.2 `var` names of block-level functions.
    pub annex_b_functions: &'a [StrId],
}

impl Heap {
    fn global_ident_error(&self, key: StrId) -> JsError {
        JsError::syntax_error(format!(
            "Identifier '{}' has already been declared",
            self.get_str(key)
        ))
    }

    fn uninitialized_global_error(&self, key: StrId) -> JsError {
        JsError::reference_error(format!(
            "Cannot access '{}' before initialization",
            self.get_str(key)
        ))
    }

    /// Returns the value of the global binding `key` when reading it runs no JavaScript
    /// code, so the value stays valid while [`Heap::globals_version`] does not change.
    ///
    /// Returns `None` when the binding does not exist, is not initialized, is an accessor
    /// property, or is inherited by the global object.
    #[inline]
    pub fn global_binding_cacheable(&self, key: StrId) -> Option<JsValue> {
        if !self.eval_bindings.is_empty()
            && let Some(&value) = self.eval_bindings.get(&key)
        {
            return Some(value);
        }
        if !self.global_lexicals.is_empty()
            && let Some(binding) = self.global_lexicals.get(&key)
        {
            return (binding.value != JsValue::EMPTY).then_some(binding.value);
        }
        let obj = self.get_object(self.global_obj);
        let value = *obj.dict()?.get(&key)?;
        // An accessor property stores `undefined` as its value.
        if value != JsValue::UNDEFINED {
            return Some(value);
        }
        let is_data = obj
            .attrs()
            .and_then(|attrs| attrs.get(&PropKey::Str(key)))
            .is_none_or(|attrs| matches!(attrs.kind, PropKind::Data { .. }));
        is_data.then_some(value)
    }

    /// Returns whether the global binding `key` currently holds a closure of the function
    /// `proto_id`, without running JavaScript code.
    #[inline]
    pub fn global_holds_function(&self, key: StrId, proto_id: u32) -> bool {
        self.global_binding_cacheable(key)
            .and_then(JsValue::as_func_id)
            .is_some_and(|fid| self.get_closure(fid).proto_id == proto_id)
    }

    /// Returns the value of the global binding `key` (ECMA-262 GetBindingValue of the
    /// global environment), or `None` when no global binding has the name.
    pub fn get_global_binding(
        &mut self,
        invoker: &mut dyn JsInvoker,
        key: StrId,
    ) -> JsResult<Option<JsValue>> {
        if let Some(&value) = self.eval_bindings.get(&key) {
            return Ok(Some(value));
        }
        if let Some(binding) = self.global_lexicals.get(&key) {
            if binding.value == JsValue::EMPTY {
                return Err(self.uninitialized_global_error(key));
            }
            return Ok(Some(binding.value));
        }
        if let Some(value) = self.global_binding_cacheable(key) {
            return Ok(Some(value));
        }
        // The object record of the global environment ignores `@@unscopables`.
        let global = JsValue::from_obj_id(self.global_obj);
        if !self.has_property_invoker(invoker, global, JsValue::from_str_id(key))? {
            return Ok(None);
        }
        self.get_prop_key_invoker(invoker, global, PropKey::Str(key))
            .map(Some)
    }

    /// Writes an initialized mutable global lexical binding or an own writable data property
    /// of the global object. Returns `false` and does nothing for other bindings.
    #[inline]
    pub fn try_set_global_binding_fast(&mut self, key: StrId, value: JsValue) -> bool {
        if !self.eval_bindings.is_empty()
            && let Some(slot) = self.eval_bindings.get_mut(&key)
        {
            *slot = value;
            self.bump_globals_version();
            return true;
        }
        if !self.global_lexicals.is_empty()
            && let Some(binding) = self.global_lexicals.get_mut(&key)
        {
            if binding.value == JsValue::EMPTY || !binding.mutable {
                return false;
            }
            binding.value = value;
            self.bump_globals_version();
            return true;
        }
        let global = self.global_obj;
        let obj = self.get_object_mut(global);
        if obj.is_frozen() || !obj.has_dict() {
            return false;
        }
        let has_attrs = obj.has_attrs();
        let Some(rare) = obj.rare.as_deref_mut() else {
            return false;
        };
        if has_attrs
            && let Some(attrs) = rare.attrs.as_ref()
            && let Some(attrs) = attrs.get(&PropKey::Str(key))
            && !matches!(attrs.kind, PropKind::Data { writable: true })
        {
            return false;
        }
        match rare.dict.as_mut().and_then(|dict| dict.get_mut(&key)) {
            Some(slot) => {
                *slot = value;
                true
            }
            None => false,
        }
    }

    /// Assigns `value` to the global binding `key` (ECMA-262 PutValue and SetMutableBinding of
    /// the global environment) from code that is strict mode code when `strict` is set. Throws
    /// a `ReferenceError` for a global lexical binding that its declaration has not initialized.
    ///
    /// Creates a property of the global object when no global binding has the name, except in
    /// strict mode code, which throws a `ReferenceError`. A failed `[[Set]]` on the global
    /// object throws a `TypeError` in strict mode code and does nothing in other code.
    pub fn set_global_binding(
        &mut self,
        invoker: &mut dyn JsInvoker,
        key: StrId,
        value: JsValue,
        strict: bool,
    ) -> JsResult<()> {
        if self.try_set_global_binding_fast(key, value) {
            return Ok(());
        }
        if let Some(binding) = self.global_lexicals.get_mut(&key) {
            if binding.value == JsValue::EMPTY {
                return Err(self.uninitialized_global_error(key));
            }
            if !binding.mutable {
                return Err(JsError::type_error("Assignment to constant variable."));
            }
            binding.value = value;
            self.bump_globals_version();
            return Ok(());
        }
        let global = JsValue::from_obj_id(self.global_obj);
        if strict && !self.has_property_invoker(invoker, global, JsValue::from_str_id(key))? {
            return Err(JsError::reference_error(format!(
                "{} is not defined",
                self.get_str(key)
            )));
        }
        if !self.set_prop_key_invoker(invoker, global, PropKey::Str(key), value)? && strict {
            return Err(self.failed_assignment_error(PropKey::Str(key)));
        }
        Ok(())
    }

    /// Initializes the global lexical binding `key` when its declaration runs (ECMA-262
    /// InitializeBinding of the global environment), even when the binding is a constant. For
    /// any other global binding, assigns `value` like [`Self::set_global_binding`].
    pub fn init_global_binding(
        &mut self,
        invoker: &mut dyn JsInvoker,
        key: StrId,
        value: JsValue,
        strict: bool,
    ) -> JsResult<()> {
        if let Some(binding) = self.global_lexicals.get_mut(&key) {
            binding.value = value;
            self.bump_globals_version();
            return Ok(());
        }
        self.set_global_binding(invoker, key, value, strict)
    }

    /// Deletes the global binding `key` (ECMA-262 DeleteBinding of the global environment)
    /// and returns whether the binding no longer exists.
    pub fn delete_global_binding(
        &mut self,
        invoker: &mut dyn JsInvoker,
        key: StrId,
    ) -> JsResult<bool> {
        if self.eval_bindings.remove(&key).is_some() {
            self.bump_globals_version();
            return Ok(true);
        }
        if self.global_lexicals.contains_key(&key) {
            return Ok(false);
        }
        let global = self.global_obj;
        if !self.has_own_object_prop(global, key) {
            return Ok(true);
        }
        self.delete_element_invoker(
            invoker,
            JsValue::from_obj_id(global),
            JsValue::from_str_id(key),
        )
    }

    /// ECMA-262 CanDeclareGlobalVar.
    fn can_declare_global_var(&self, key: StrId) -> bool {
        let global = self.global_obj;
        self.has_own_object_prop(global, key) || self.get_object(global).is_extensible()
    }

    /// ECMA-262 CanDeclareGlobalFunction.
    fn can_declare_global_function(&self, key: StrId) -> bool {
        let global = self.global_obj;
        match self.get_own_prop_attrs(global, PropKey::Str(key)) {
            None => self.get_object(global).is_extensible(),
            Some(attrs) => {
                attrs.configurable
                    || (attrs.enumerable && matches!(attrs.kind, PropKind::Data { writable: true }))
            }
        }
    }

    /// ECMA-262 CreateGlobalVarBinding, which leaves an existing property unchanged.
    fn create_global_var_binding(&mut self, key: StrId, deletable: bool) -> JsResult<()> {
        let global = self.global_obj;
        if !self.has_own_object_prop(global, key) && self.get_object(global).is_extensible() {
            self.object_define_own_property(
                global,
                PropKey::Str(key),
                Some(JsValue::UNDEFINED),
                Some(true),
                None,
                None,
                Some(true),
                Some(deletable),
            )?;
        }
        Ok(())
    }

    /// The part of ECMA-262 CreateGlobalFunctionBinding that runs before the function
    /// object exists: makes the binding a writable and enumerable data property. The
    /// declaration then assigns the function object to the binding.
    fn create_global_function_binding(&mut self, key: StrId, deletable: bool) -> JsResult<()> {
        let global = self.global_obj;
        let configurable = self
            .get_own_prop_attrs(global, PropKey::Str(key))
            .is_none_or(|attrs| attrs.configurable);
        if configurable {
            self.object_define_own_property(
                global,
                PropKey::Str(key),
                Some(JsValue::UNDEFINED),
                Some(true),
                None,
                None,
                Some(true),
                Some(deletable),
            )?;
        }
        Ok(())
    }

    /// Checks the declarations of a script (ECMA-262 GlobalDeclarationInstantiation) or of
    /// eval code whose variable environment is the global environment (ECMA-262
    /// EvalDeclarationInstantiation) against the global bindings, and creates their bindings.
    ///
    /// Lexical bindings start uninitialized, `var` bindings start as `undefined`, and the code
    /// assigns function objects to their bindings. The bindings that go to
    /// [`Heap::eval_bindings`] start as `undefined` and are not checked.
    pub fn declare_global_bindings(&mut self, decls: GlobalDeclarationNames<'_>) -> JsResult<()> {
        if decls.eval {
            for &(name, _) in decls.lexical {
                self.eval_bindings.entry(name).or_insert(JsValue::UNDEFINED);
            }
        }
        if decls.in_function {
            let names = decls.functions.iter().chain(decls.vars);
            for &name in names.chain(decls.annex_b_functions) {
                self.eval_bindings.entry(name).or_insert(JsValue::UNDEFINED);
            }
            self.bump_globals_version();
            return Ok(());
        }
        let global = self.global_obj;
        if !decls.eval {
            for &(name, _) in decls.lexical {
                if self.global_lexicals.contains_key(&name) {
                    return Err(self.global_ident_error(name));
                }
                // HasRestrictedGlobalProperty: a `var` or function declaration of a script
                // creates a non-configurable property.
                if self
                    .get_own_prop_attrs(global, PropKey::Str(name))
                    .is_some_and(|attrs| !attrs.configurable)
                {
                    return Err(self.global_ident_error(name));
                }
            }
        }
        for &name in decls.functions.iter().chain(decls.vars) {
            if self.global_lexicals.contains_key(&name) {
                return Err(self.global_ident_error(name));
            }
        }
        for &name in decls.functions {
            if !self.can_declare_global_function(name) {
                return Err(JsError::type_error(format!(
                    "Cannot declare global function '{}'",
                    self.get_str(name)
                )));
            }
        }
        for &name in decls.vars {
            if !self.can_declare_global_var(name) {
                return Err(JsError::type_error(format!(
                    "Cannot declare global variable '{}'",
                    self.get_str(name)
                )));
            }
        }
        for &name in decls.annex_b_functions {
            if !self.global_lexicals.contains_key(&name) && self.can_declare_global_var(name) {
                self.create_global_var_binding(name, decls.eval)?;
            }
        }
        // The lexical bindings of eval code are already in `eval_bindings`.
        let script_lexical = if decls.eval { &[][..] } else { decls.lexical };
        for &(name, is_const) in script_lexical {
            self.global_lexicals.insert(
                name,
                GlobalLexical {
                    value: JsValue::EMPTY,
                    mutable: !is_const,
                },
            );
        }
        for &name in decls.functions {
            self.create_global_function_binding(name, decls.eval)?;
        }
        for &name in decls.vars {
            self.create_global_var_binding(name, decls.eval)?;
        }
        self.bump_globals_version();
        Ok(())
    }
}
