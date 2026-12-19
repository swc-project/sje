//! Runtime exception and result types for SJE.

use crate::{Heap, JsInvoker};
use core::fmt;
use sje_value::JsValue;

/// JavaScript runtime exception value.
#[derive(Clone, Debug)]
pub enum JsError {
    /// A thrown JavaScript value (including `Error` objects or arbitrary values).
    Thrown(JsValue),
    /// A structured native runtime error before or outside heap formatting.
    Runtime { kind: &'static str, message: String },
}

/// Conversion trait routing error message arguments to cold out-of-line
/// constructors so error call sites do not inline `String::from`.
pub trait IntoErrorMessage {
    fn into_js_error(self, kind: &'static str) -> JsError;
}

impl IntoErrorMessage for &str {
    #[cold]
    #[inline(never)]
    fn into_js_error(self, kind: &'static str) -> JsError {
        JsError::Runtime {
            kind,
            message: self.to_owned(),
        }
    }
}

impl IntoErrorMessage for String {
    #[cold]
    #[inline(never)]
    fn into_js_error(self, kind: &'static str) -> JsError {
        JsError::Runtime {
            kind,
            message: self,
        }
    }
}

impl JsError {
    #[cold]
    pub fn type_error(message: impl IntoErrorMessage) -> Self {
        message.into_js_error("TypeError")
    }

    #[cold]
    pub fn reference_error(message: impl IntoErrorMessage) -> Self {
        message.into_js_error("ReferenceError")
    }

    #[cold]
    pub fn range_error(message: impl IntoErrorMessage) -> Self {
        message.into_js_error("RangeError")
    }

    #[cold]
    pub fn syntax_error(message: impl IntoErrorMessage) -> Self {
        message.into_js_error("SyntaxError")
    }

    #[cold]
    pub fn error(message: impl IntoErrorMessage) -> Self {
        message.into_js_error("Error")
    }

    #[cold]
    pub fn runtime(kind: &'static str, message: impl IntoErrorMessage) -> Self {
        message.into_js_error(kind)
    }
}

impl fmt::Display for JsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Thrown(val) => write!(f, "Uncaught {val:?}"),
            Self::Runtime { kind, message } => write!(f, "{kind}: {message}"),
        }
    }
}

impl std::error::Error for JsError {}

/// Convenience result alias for runtime operations.
pub type JsResult<T> = Result<T, JsError>;

impl Heap {
    /// Snapshot the original fault before the VM or native code unwinds.
    pub fn capture_exception(&mut self, invoker: &dyn JsInvoker) {
        if self.exception_stack.is_empty() {
            self.exception_stack = invoker.capture_stack(self);
        }
    }

    /// Clear the previous fault when execution resumes.
    pub fn clear_exception(&mut self) {
        self.exception_stack.clear();
    }

    /// Move the trace to a newly materialized runtime error. A rethrow
    /// preserves the stack captured when the error was first constructed.
    pub fn attach_exception_stack(&mut self, value: JsValue) {
        if let Some(id) = value.as_err_id()
            && self.get_error(id).stack.is_empty()
        {
            let mut stack = self.value_to_string(value);
            stack.push_str(&self.exception_stack);
            self.get_error_mut(id).stack.push(stack);
        }
        self.clear_exception();
    }

    /// Formats an escaping error while its heap and last fault are available.
    /// A constructed Error retains its creation stack even after a rethrow.
    pub fn uncaught_error(&self, error: JsError) -> JsError {
        match error {
            JsError::Runtime { kind, mut message } => {
                message.push_str(&self.exception_stack);
                JsError::runtime(kind, message)
            }
            JsError::Thrown(value) => {
                let stack = if let Some(id) = value.as_err_id() {
                    Some(self.get_error(id).stack.join("\n"))
                } else if let Some(id) = value.as_obj_id()
                    && self.is_branded_error(id)
                {
                    self.get_object_prop(id, self.well_known.stack)
                        .as_str_id()
                        .map(|sid| self.get_str(sid).to_owned())
                } else {
                    None
                };
                let text = stack.filter(|s| !s.is_empty()).unwrap_or_else(|| {
                    let mut text = if value
                        .as_obj_id()
                        .is_some_and(|id| !self.is_error_object(id))
                    {
                        self.format_console_value(value, 0)
                    } else {
                        self.value_to_string(value)
                    };
                    text.push_str(&self.exception_stack);
                    text
                });
                JsError::runtime("Uncaught", text)
            }
        }
    }
}
