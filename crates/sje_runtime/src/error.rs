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

impl JsError {
    #[inline]
    pub fn type_error(message: impl Into<String>) -> Self {
        Self::Runtime {
            kind: "TypeError",
            message: message.into(),
        }
    }

    #[inline]
    pub fn reference_error(message: impl Into<String>) -> Self {
        Self::Runtime {
            kind: "ReferenceError",
            message: message.into(),
        }
    }

    #[inline]
    pub fn range_error(message: impl Into<String>) -> Self {
        Self::Runtime {
            kind: "RangeError",
            message: message.into(),
        }
    }

    #[inline]
    pub fn syntax_error(message: impl Into<String>) -> Self {
        Self::Runtime {
            kind: "SyntaxError",
            message: message.into(),
        }
    }

    #[inline]
    pub fn error(message: impl Into<String>) -> Self {
        Self::Runtime {
            kind: "Error",
            message: message.into(),
        }
    }

    #[inline]
    pub fn runtime(kind: &'static str, message: impl Into<String>) -> Self {
        Self::Runtime {
            kind,
            message: message.into(),
        }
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
