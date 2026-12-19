use sje_runtime::{Heap, JsInvoker};
use sje_value::JsValue;

use crate::{Context, Error, Result, Value, finish};

/// Access to the current context during value conversion. Implement custom
/// conversions by composing the built-in [`IntoJs`] and [`FromJs`] implementations.
pub struct Scope<'a> {
    pub(crate) heap: &'a mut Heap,
    pub(crate) invoker: &'a mut dyn JsInvoker,
}

/// Converts a Rust value to a rooted value in this context.
pub trait IntoJs {
    fn into_js(self, scope: &mut Scope<'_>) -> Result<Value>;
}

/// Reads a Rust value without implicit JavaScript type coercion.
pub trait FromJs: Sized {
    fn from_js(scope: &mut Scope<'_>, value: &Value) -> Result<Self>;
}

impl Context {
    pub(crate) fn scope(&mut self) -> Scope<'_> {
        Scope {
            heap: &mut self.heap,
            invoker: &mut self.vm,
        }
    }

    /// Converts a Rust value into a JavaScript value.
    pub fn value(&mut self, input: impl IntoJs) -> Result<Value> {
        let result = input.into_js(&mut self.scope());
        let value = self.checkpoint(result)?;
        value.raw(&self.heap)?;
        Ok(value)
    }

    /// Converts a JavaScript value to its Rust representation.
    pub fn read<T: FromJs>(&mut self, value: &Value) -> Result<T> {
        value.raw(&self.heap)?;
        let result = T::from_js(&mut self.scope(), value);
        self.checkpoint(result)
    }
}

impl Scope<'_> {
    /// Reads a named property, including inherited properties and getters.
    pub fn get(&mut self, value: &Value, key: &str) -> Result<Value> {
        let object = value.raw(self.heap)?;
        let key = self.heap.intern(key);
        let result = self.heap.get_property_invoker(self.invoker, object, key);
        finish(self.heap, result)
    }

    fn root(&mut self, raw: JsValue) -> Value {
        Value(self.heap.persist(raw))
    }
}

impl IntoJs for Value {
    fn into_js(self, scope: &mut Scope<'_>) -> Result<Value> {
        self.raw(scope.heap)?;
        Ok(self)
    }
}

impl IntoJs for &Value {
    fn into_js(self, scope: &mut Scope<'_>) -> Result<Value> {
        self.clone().into_js(scope)
    }
}

impl FromJs for Value {
    fn from_js(scope: &mut Scope<'_>, value: &Value) -> Result<Self> {
        value.into_js(scope)
    }
}

impl IntoJs for () {
    fn into_js(self, scope: &mut Scope<'_>) -> Result<Value> {
        Ok(scope.root(JsValue::UNDEFINED))
    }
}

impl FromJs for () {
    fn from_js(scope: &mut Scope<'_>, value: &Value) -> Result<Self> {
        value
            .raw(scope.heap)?
            .is_undefined()
            .then_some(())
            .ok_or_else(|| Error::Conversion("expected undefined".into()))
    }
}

impl IntoJs for bool {
    fn into_js(self, scope: &mut Scope<'_>) -> Result<Value> {
        Ok(scope.root(JsValue::from_bool(self)))
    }
}

impl FromJs for bool {
    fn from_js(scope: &mut Scope<'_>, value: &Value) -> Result<Self> {
        value
            .raw(scope.heap)?
            .as_bool()
            .ok_or_else(|| Error::Conversion("expected boolean".into()))
    }
}

impl IntoJs for f64 {
    fn into_js(self, scope: &mut Scope<'_>) -> Result<Value> {
        Ok(scope.root(JsValue::from_number(self)))
    }
}

impl FromJs for f64 {
    fn from_js(scope: &mut Scope<'_>, value: &Value) -> Result<Self> {
        value
            .raw(scope.heap)?
            .as_number()
            .ok_or_else(|| Error::Conversion("expected number".into()))
    }
}

macro_rules! integer {
    ($ty:ty) => {
        impl IntoJs for $ty {
            fn into_js(self, scope: &mut Scope<'_>) -> Result<Value> {
                f64::from(self).into_js(scope)
            }
        }

        impl FromJs for $ty {
            fn from_js(scope: &mut Scope<'_>, value: &Value) -> Result<Self> {
                let n = f64::from_js(scope, value)?;
                let result = n as Self;
                if f64::from(result) == n {
                    Ok(result)
                } else {
                    Err(Error::Conversion(
                        concat!("expected ", stringify!($ty)).into(),
                    ))
                }
            }
        }
    };
}

integer!(i32);
integer!(u32);

impl IntoJs for &str {
    fn into_js(self, scope: &mut Scope<'_>) -> Result<Value> {
        self.to_owned().into_js(scope)
    }
}

impl IntoJs for String {
    fn into_js(self, scope: &mut Scope<'_>) -> Result<Value> {
        let id = scope.heap.alloc_string(self);
        Ok(scope.root(JsValue::from_str_id(id)))
    }
}

impl FromJs for String {
    fn from_js(scope: &mut Scope<'_>, value: &Value) -> Result<Self> {
        let id = value
            .raw(scope.heap)?
            .as_str_id()
            .ok_or_else(|| Error::Conversion("expected string".into()))?;
        Ok(scope.heap.get_str(id).to_owned())
    }
}

/// `None` becomes `null`.
impl<T: IntoJs> IntoJs for Option<T> {
    fn into_js(self, scope: &mut Scope<'_>) -> Result<Value> {
        match self {
            Some(v) => v.into_js(scope),
            None => Ok(scope.root(JsValue::NULL)),
        }
    }
}

/// Both `null` and `undefined` become `None`.
impl<T: FromJs> FromJs for Option<T> {
    fn from_js(scope: &mut Scope<'_>, value: &Value) -> Result<Self> {
        if value.raw(scope.heap)?.is_nullish() {
            Ok(None)
        } else {
            T::from_js(scope, value).map(Some)
        }
    }
}

/// Converts JSON-compatible Serde data with the `serde` feature.
/// JavaScript numbers have double precision. Serialization runs getters and
/// `toJSON` hooks and applies the usual JSON rules for missing properties.
/// Cycles, BigInt and values without a JSON representation return errors.
///
/// ```
/// # use sje_embed::{Engine, Json};
/// let mut cx = Engine::new().context();
/// let data = cx.value(Json(vec![1, 2]))?;
/// let Json(items) = cx.read::<Json<Vec<i32>>>(&data)?;
/// assert_eq!(items, [1, 2]);
/// # Ok::<_, sje_embed::Error>(())
/// ```
#[cfg(feature = "serde")]
pub struct Json<T>(pub T);

#[cfg(feature = "serde")]
impl<T: serde::Serialize> IntoJs for Json<T> {
    fn into_js(self, scope: &mut Scope<'_>) -> Result<Value> {
        let text = serde_json::to_string(&self.0).map_err(|e| Error::Conversion(e.to_string()))?;
        let result = sje_runtime::json::json_parse(scope.heap, &text);
        finish(scope.heap, result)
    }
}

#[cfg(feature = "serde")]
impl<T: serde::de::DeserializeOwned> FromJs for Json<T> {
    fn from_js(scope: &mut Scope<'_>, value: &Value) -> Result<Self> {
        let input = value.raw(scope.heap)?;
        let result = sje_runtime::builtins_ext::json_stringify_full(
            scope.heap,
            scope.invoker,
            JsValue::UNDEFINED,
            &[input],
        );
        let output = finish(scope.heap, result)?;
        let json = String::from_js(scope, &output)?;
        serde_json::from_str(&json)
            .map(Self)
            .map_err(|e| Error::Conversion(e.to_string()))
    }
}
