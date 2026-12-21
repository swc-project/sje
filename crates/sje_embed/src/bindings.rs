use std::{cell::RefCell, rc::Rc};

use sje_runtime::{ExoticObject, Heap, JsError, JsInvoker, JsResult, heap::PropKey};
use sje_value::JsValue;

use crate::{Context, Error, FromJs, IntoJs, Result, Scope, Value};

/// Rust state shared with a JavaScript object. Each conversion to JavaScript
/// creates a new object. Only the properties you define are visible to scripts.
/// Reading the object back as `Host<T>` recovers the original `Rc<T>`.
///
/// Avoid retaining a handle to the object in its own state. The collector
/// treats every Rust handle as a root until you release it.
pub struct Host<T>(pub Rc<T>);

impl<T: 'static> IntoJs for Host<T> {
    fn into_js(self, scope: &mut Scope<'_>) -> Result<Value> {
        let object = scope.heap.alloc_host_object(self.0);
        Ok(Value(scope.heap.persist(JsValue::from_obj_id(object))))
    }
}

impl<T: 'static> FromJs for Host<T> {
    fn from_js(scope: &mut Scope<'_>, value: &Value) -> Result<Self> {
        let raw = value.raw(scope.heap)?;
        scope.heap.host_data(raw).map(Self).ok_or_else(|| {
            Error::Conversion(format!(
                "expected host object {}",
                std::any::type_name::<T>()
            ))
        })
    }
}

impl<T: IntoJs, E: Into<Error>> IntoJs for std::result::Result<T, E> {
    fn into_js(self, scope: &mut Scope<'_>) -> Result<Value> {
        self.map_err(Into::into)?.into_js(scope)
    }
}

impl From<String> for Error {
    fn from(message: String) -> Self {
        Self::Host(message)
    }
}

impl From<&str> for Error {
    fn from(message: &str) -> Self {
        Self::Host(message.into())
    }
}

impl Error {
    pub(crate) fn into_exception(self, heap: &Heap) -> JsError {
        match self {
            Self::Exception { value, .. } => match value.raw(heap) {
                Ok(raw) => JsError::Thrown(raw),
                Err(e) => JsError::type_error(e.to_string()),
            },
            Self::Syntax(message) => JsError::syntax_error(message),
            Self::Runtime { kind, message } => JsError::runtime(kind, message),
            Self::Host(message) => JsError::error(message),
            Self::Conversion(_) | Self::WrongContext => JsError::type_error(self.to_string()),
        }
    }
}

/// A function or captured closure with zero to six typed parameters.
/// Missing arguments are `undefined`. Extra arguments are ignored.
/// Use `Option<T>` to accept null or missing arguments.
pub trait HostFunction<Args> {
    type Output;
    const ARITY: u16;
    fn invoke(&mut self, scope: &mut Scope<'_>, args: &[Value]) -> Result<Self::Output>;
}

macro_rules! host_function {
    ($($index:tt => $arg:ident),*) => {
        impl<F, R, $($arg: FromJs),*> HostFunction<($($arg,)*)> for F
        where
            F: FnMut($($arg),*) -> R,
        {
            type Output = R;
            const ARITY: u16 = <[&str]>::len(&[$(stringify!($arg)),*]) as u16;

            fn invoke(&mut self, _scope: &mut Scope<'_>, _args: &[Value]) -> Result<R> {
                Ok(self($($arg::from_js(_scope, &_args[$index])?),*))
            }
        }
    };
}

host_function!();
host_function!(0 => A);
host_function!(0 => A, 1 => B);
host_function!(0 => A, 1 => B, 2 => C);
host_function!(0 => A, 1 => B, 2 => C, 3 => D);
host_function!(0 => A, 1 => B, 2 => C, 3 => D, 4 => E);
host_function!(0 => A, 1 => B, 2 => C, 3 => D, 4 => E, 5 => G);

type Invoke = dyn FnMut(&mut Scope<'_>, &[Value]) -> Result<Value>;

struct Callback {
    arity: u16,
    invoke: RefCell<Box<Invoke>>,
}

fn dispatch(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    state: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let callback = heap
        .host_data::<Callback>(state)
        .ok_or_else(|| JsError::type_error("invalid host function"))?;
    let mut invoke = callback
        .invoke
        .try_borrow_mut()
        .map_err(|_| JsError::type_error("recursive call to a Rust closure"))?;
    // Root every argument before conversion. A conversion can invoke JS getters.
    let args: Vec<_> = (0..usize::from(callback.arity))
        .map(|i| Value(heap.persist(args.get(i).copied().unwrap_or(JsValue::UNDEFINED))))
        .collect();
    let mut scope = Scope { heap, invoker };
    invoke(&mut scope, &args)
        .and_then(|v| v.raw(heap))
        .map_err(|e| e.into_exception(heap))
}

impl Context {
    /// Installs a typed Rust function in the global environment. A Rust
    /// `Result<T, E>` with `E: Into<Error>` throws on failure.
    pub fn register<Args, F>(&mut self, name: &str, function: F) -> Result<()>
    where
        F: HostFunction<Args, Output: IntoJs> + 'static,
    {
        let value = self.function(name, function);
        self.set_global(name, value)
    }

    /// Creates a callable value. Captures live as long as the JavaScript
    /// function remains reachable. Recursive calls to the same closure throw.
    pub fn function<Args, F>(&mut self, name: &str, mut function: F) -> Value
    where
        F: HostFunction<Args, Output: IntoJs> + 'static,
    {
        self.callback(
            name,
            F::ARITY,
            Box::new(move |scope, args| function.invoke(scope, args)?.into_js(scope)),
        )
    }

    pub(crate) fn callback(&mut self, name: &str, arity: u16, invoke: Box<Invoke>) -> Value {
        let heap = &mut self.heap;
        let state = heap.alloc_host_object(Rc::new(Callback {
            arity,
            invoke: RefCell::new(invoke),
        }));
        let id = heap.alloc_exotic_object(
            Some(heap.protos.function_proto),
            ExoticObject::BoundNative {
                func: dispatch,
                state,
                is_constructor: false,
            },
        );
        let name = JsValue::from_str_id(heap.intern(name));
        // Like built-in functions, `length` and `name` are read-only, non-enumerable and
        // configurable.
        let length = JsValue::from_i32(arity.into());
        for (key, value) in [
            (heap.well_known.length, length),
            (heap.well_known.name, name),
        ] {
            heap.object_define_own_property(
                id,
                PropKey::Str(key),
                Some(value),
                Some(false),
                None,
                None,
                Some(false),
                Some(true),
            )
            .expect("a new function accepts its name and length");
        }
        Value(heap.persist(JsValue::from_obj_id(id)))
    }

    /// Installs a global binding and a property of `globalThis`.
    pub fn set_global(&mut self, name: &str, input: impl IntoJs) -> Result<()> {
        let value = self.value(input)?;
        let raw = value.raw(&self.heap)?;
        self.heap.set_global(name, raw);
        Ok(())
    }

    /// Defines a writable, enumerable, configurable own property.
    pub fn define(&mut self, object: &Value, name: &str, input: impl IntoJs) -> Result<()> {
        let target = object.raw(&self.heap)?;
        let value = self.value(input)?;
        let raw = value.raw(&self.heap)?;
        let key = self.heap.intern(name);
        let result = self
            .heap
            .create_data_property_str(&mut self.vm, target, key, raw);
        self.finish_execution(result.map(|()| JsValue::UNDEFINED))?;
        Ok(())
    }

    /// Reads a property, running its getter if present.
    pub fn get(&mut self, object: &Value, name: &str) -> Result<Value> {
        let result = self.scope().get(object, name);
        self.checkpoint(result)
    }
}
