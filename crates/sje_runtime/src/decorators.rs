//! Runtime support for ECMAScript decorators (TC39 decorators proposal, stage 3).
//!
//! The compiler emits the evaluation order of decorators. This module creates the context
//! object that a decorator receives and runs the initializers that decorators register.

use sje_value::{JsValue, ObjId};

use crate::{
    error::{JsError, JsResult},
    exotic::ExoticObject,
    heap::{Heap, JsInvoker, NativeFn},
    promise_iter::alloc_closure,
};

/// The kind of the value that a decorator receives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecoratorKind {
    Class,
    Method,
    Getter,
    Setter,
    Field,
    Accessor,
}

impl DecoratorKind {
    /// Returns the `kind` property of the context object.
    fn name(self) -> &'static str {
        match self {
            Self::Class => "class",
            Self::Method => "method",
            Self::Getter => "getter",
            Self::Setter => "setter",
            Self::Field => "field",
            Self::Accessor => "accessor",
        }
    }
}

/// Name of the property of a state object that holds the list of initializers.
const STATE_INITS: &str = "inits";
/// Name of the property of a state object that holds the key of the decorated element.
const STATE_KEY: &str = "key";
/// Name of the property of a state object that tells whether the decorator invocation ended.
const STATE_CLOSED: &str = "closed";

impl Heap {
    /// Creates the context object that a decorator of the given `kind` receives.
    ///
    /// `name` is the property key of the element, or the class name. `inits` is the array
    /// that `context.addInitializer` appends to. Elements get an `access` object for their
    /// public key.
    pub fn new_decorator_context(
        &mut self,
        invoker: &mut dyn JsInvoker,
        kind: DecoratorKind,
        is_static: bool,
        name: JsValue,
        inits: JsValue,
    ) -> JsResult<JsValue> {
        let root_mark = self.push_gc_roots(&[name, inits]);
        let res = self.build_decorator_context(invoker, kind, is_static, name, inits);
        self.truncate_gc_roots(root_mark);
        res
    }

    fn build_decorator_context(
        &mut self,
        invoker: &mut dyn JsInvoker,
        kind: DecoratorKind,
        is_static: bool,
        name: JsValue,
        inits: JsValue,
    ) -> JsResult<JsValue> {
        let ctx = self.alloc_object();
        let ctx_val = JsValue::from_obj_id(ctx);
        let root_mark = self.push_gc_root(ctx_val);
        let res = (|| {
            let kind_str = self.intern(kind.name());
            self.define_context_prop(invoker, ctx_val, "kind", JsValue::from_str_id(kind_str))?;
            // The name of a class that is named by a property key is a string, like the
            // name that `SetFunctionName` gives the class.
            let name = if kind == DecoratorKind::Class && !name.is_undefined() && !name.is_string()
            {
                let text = self.function_name_from_key(name);
                JsValue::from_str_id(self.intern(&text))
            } else {
                name
            };
            self.define_context_prop(invoker, ctx_val, "name", name)?;
            if kind != DecoratorKind::Class {
                self.define_context_prop(
                    invoker,
                    ctx_val,
                    "static",
                    JsValue::from_bool(is_static),
                )?;
                self.define_context_prop(invoker, ctx_val, "private", JsValue::FALSE)?;
                let access = self.alloc_object();
                let access_val = JsValue::from_obj_id(access);
                self.push_gc_root(access_val);
                let key_state = self.alloc_object();
                self.push_gc_root(JsValue::from_obj_id(key_state));
                let k_key = self.intern(STATE_KEY);
                self.set_object_prop(key_state, k_key, name);
                let has_get = matches!(
                    kind,
                    DecoratorKind::Method
                        | DecoratorKind::Getter
                        | DecoratorKind::Field
                        | DecoratorKind::Accessor
                );
                let has_set = matches!(
                    kind,
                    DecoratorKind::Setter | DecoratorKind::Field | DecoratorKind::Accessor
                );
                self.define_context_fn(invoker, access_val, "has", access_has, key_state, 1)?;
                if has_get {
                    self.define_context_fn(invoker, access_val, "get", access_get, key_state, 1)?;
                }
                if has_set {
                    self.define_context_fn(invoker, access_val, "set", access_set, key_state, 2)?;
                }
                self.define_context_prop(invoker, ctx_val, "access", access_val)?;
            }
            let inits_state = self.alloc_object();
            self.push_gc_root(JsValue::from_obj_id(inits_state));
            let k_inits = self.intern(STATE_INITS);
            self.set_object_prop(inits_state, k_inits, inits);
            self.define_context_fn(
                invoker,
                ctx_val,
                "addInitializer",
                add_initializer,
                inits_state,
                1,
            )?;
            Ok(ctx_val)
        })();
        self.truncate_gc_roots(root_mark);
        res
    }

    fn define_context_prop(
        &mut self,
        invoker: &mut dyn JsInvoker,
        ctx: JsValue,
        name: &str,
        value: JsValue,
    ) -> JsResult<()> {
        let key = self.intern(name);
        self.create_data_property_str(invoker, ctx, key, value)
    }

    fn define_context_fn(
        &mut self,
        invoker: &mut dyn JsInvoker,
        target: JsValue,
        name: &str,
        func: NativeFn,
        state: ObjId,
        length: i32,
    ) -> JsResult<()> {
        let f = alloc_closure(self, func, state, length);
        let key = self.intern(name);
        if let Some(oid) = f.as_obj_id() {
            let name_str = JsValue::from_str_id(key);
            let k_name = self.well_known.name;
            self.object_define_own_property(
                oid,
                crate::PropKey::Str(k_name),
                Some(name_str),
                Some(false),
                None,
                None,
                Some(false),
                Some(true),
            )?;
        }
        self.create_data_property_str(invoker, target, key, f)
    }

    /// Ends the decorator invocation that created `ctx`: later calls of its
    /// `addInitializer` throw a `TypeError`. The state of the invocation is the state of
    /// the `addInitializer` function that `build_decorator_context` created. A context
    /// whose `addInitializer` property a decorator replaced stays open.
    pub fn close_decorator_context(&mut self, ctx: JsValue) {
        let Some(ctx_id) = ctx.as_obj_id() else {
            return;
        };
        let k_add = self.intern("addInitializer");
        let add = self.get_object_prop(ctx_id, k_add);
        let Some(add_id) = add.as_obj_id() else {
            return;
        };
        let Some(ExoticObject::BoundNative { state, .. }) = self.get_object(add_id).exotic() else {
            return;
        };
        let state = *state;
        let k_inits = self.intern(STATE_INITS);
        if self.get_object_prop(state, k_inits).as_arr_id().is_some() {
            let k_closed = self.intern(STATE_CLOSED);
            self.set_object_prop(state, k_closed, JsValue::TRUE);
        }
    }

    /// Calls each function in the array `list`. Without `chain`, the calls run in array
    /// order, receive no arguments, and `value` is the result. With `chain`, the array holds
    /// the initializers that field decorators return, in the order that the decorators ran
    /// (last decorator first). The calls run from the end of the array, so that the
    /// initializer of the first decorator runs first. Each call receives `value` and
    /// returns the `value` of the next call, and the result is the last value.
    pub fn run_decorator_initializers(
        &mut self,
        invoker: &mut dyn JsInvoker,
        list: JsValue,
        this_val: JsValue,
        value: JsValue,
        chain: bool,
    ) -> JsResult<JsValue> {
        let Some(aid) = list.as_arr_id() else {
            return Ok(value);
        };
        let mut funcs = self.get_array(aid).elements.clone();
        if chain {
            funcs.reverse();
        }
        let root_mark = self.push_gc_roots(&funcs);
        let mut value = value;
        let res = (|| {
            for f in funcs {
                self.push_gc_root(value);
                if chain {
                    value = invoker.invoke(self, f, this_val, &[value])?;
                } else {
                    invoker.invoke(self, f, this_val, &[])?;
                }
            }
            Ok(value)
        })();
        self.truncate_gc_roots(root_mark);
        res
    }
}

fn state_value(heap: &mut Heap, state: JsValue, key: &str) -> JsValue {
    let k = heap.intern(key);
    state
        .as_obj_id()
        .map_or(JsValue::UNDEFINED, |oid| heap.get_object_prop(oid, k))
}

fn access_target(args: &[JsValue]) -> JsResult<JsValue> {
    match args.first() {
        Some(obj) if obj.is_object_like() => Ok(*obj),
        _ => Err(JsError::type_error(
            "decorator access functions need an object",
        )),
    }
}

/// `context.access.has(object)`.
fn access_has(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    state: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = access_target(args)?;
    let key = state_value(heap, state, STATE_KEY);
    heap.has_property_invoker(invoker, target, key)
        .map(JsValue::from_bool)
}

/// `context.access.get(object)`.
fn access_get(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    state: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = access_target(args)?;
    let key = state_value(heap, state, STATE_KEY);
    let pkey = heap.to_prop_key(key);
    heap.get_prop_key_invoker(invoker, target, pkey)
}

/// `context.access.set(object, value)`.
fn access_set(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    state: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = access_target(args)?;
    let key = state_value(heap, state, STATE_KEY);
    let pkey = heap.to_prop_key(key);
    let value = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    if heap.set_prop_key_invoker(invoker, target, pkey, value)? {
        Ok(JsValue::UNDEFINED)
    } else {
        Err(JsError::type_error(
            "Cannot assign to the decorated element",
        ))
    }
}

/// `context.addInitializer(initializer)`.
fn add_initializer(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    state: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    if state_value(heap, state, STATE_CLOSED) == JsValue::TRUE {
        return Err(JsError::type_error(
            "addInitializer is not available after the decorator returned",
        ));
    }
    let initializer = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if !heap.is_callable_val(initializer) {
        return Err(JsError::type_error(
            "addInitializer needs a function as its argument",
        ));
    }
    let list = state_value(heap, state, STATE_INITS);
    if let Some(aid) = list.as_arr_id() {
        heap.get_array_mut(aid).elements.push(initializer);
        heap.sync_array_view(aid);
    }
    Ok(JsValue::UNDEFINED)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::heap::NoopInvoker;

    fn context(heap: &mut Heap, kind: DecoratorKind) -> JsValue {
        let name = JsValue::from_str_id(heap.intern("m"));
        let inits = JsValue::from_arr_id(heap.alloc_array(Vec::new()));
        heap.new_decorator_context(&mut NoopInvoker, kind, false, name, inits)
            .unwrap()
    }

    fn prop(heap: &mut Heap, obj: JsValue, key: &str) -> JsValue {
        let key = heap.intern(key);
        heap.get_object_prop(obj.as_obj_id().unwrap(), key)
    }

    #[test]
    fn context_properties() {
        let mut heap = Heap::new();
        let ctx = context(&mut heap, DecoratorKind::Method);
        let kind = prop(&mut heap, ctx, "kind");
        assert_eq!(heap.get_str(kind.as_str_id().unwrap()), "method");
        let access = prop(&mut heap, ctx, "access");
        assert!(access.is_object_like());
        assert!(prop(&mut heap, access, "get").is_object_like());
        assert!(prop(&mut heap, access, "set").is_undefined());
        let ctx = context(&mut heap, DecoratorKind::Accessor);
        let access = prop(&mut heap, ctx, "access");
        assert!(prop(&mut heap, access, "get").is_object_like());
        assert!(prop(&mut heap, access, "set").is_object_like());
        let ctx = context(&mut heap, DecoratorKind::Class);
        assert!(prop(&mut heap, ctx, "access").is_undefined());
    }
}
