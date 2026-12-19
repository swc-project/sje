//! Runtime exception and result types for SJE.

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
