//! Positions in the original input. SWC spans use zero-based UTF-8 byte offsets.

use std::sync::Arc;

use swc_next_ecma_ast::{Diagnostic, Span};

/// One-based line and UTF-16 column, as in JavaScript stack traces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourcePosition {
    pub line: u32,
    pub column: u32,
}

/// Source positions indexed by instruction PC. No source text is retained.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FunctionSource {
    pub filename: Arc<str>,
    pub positions: Vec<SourcePosition>,
}

#[derive(Clone, Debug)]
pub struct CompileDiagnostic {
    pub message: String,
    /// Half-open byte range in the original input.
    pub span: std::ops::Range<u32>,
    pub position: SourcePosition,
}

#[derive(Clone, Debug)]
pub struct CompileError {
    pub filename: Arc<str>,
    pub diagnostics: Vec<CompileDiagnostic>,
    /// Located messages for runtime SyntaxError constructors, without the error kind.
    pub message: String,
}

impl CompileError {
    /// Reports a frontend error at a byte span in the original input.
    pub fn at(source: &str, filename: &str, span: Span, message: String) -> Self {
        SourceIndex::new(filename, source).error(span, message)
    }
}

impl std::fmt::Display for CompileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for (i, d) in self.diagnostics.iter().enumerate() {
            if i != 0 {
                writeln!(f)?;
            }
            write!(
                f,
                "{}:{}:{}: {}",
                self.filename, d.position.line, d.position.column, d.message
            )?;
        }
        Ok(())
    }
}

impl std::error::Error for CompileError {}

pub(crate) struct SourceIndex {
    pub filename: Arc<str>,
    // Byte and UTF-16 offsets at the start of each line.
    lines: Vec<(u32, u32)>,
    // Cumulative difference between byte and UTF-16 offsets after each non-ASCII character.
    corrections: Vec<(u32, u32)>,
}

impl SourceIndex {
    pub fn new(filename: &str, source: &str) -> Self {
        let mut lines = vec![(0, 0)];
        let mut corrections = Vec::new();
        let mut delta = 0;
        for (i, ch) in source.char_indices() {
            let end = (i + ch.len_utf8()) as u32;
            if !ch.is_ascii() {
                delta += (ch.len_utf8() - ch.len_utf16()) as u32;
                corrections.push((end, delta));
            }
            if matches!(ch, '\n' | '\u{2028}' | '\u{2029}')
                || (ch == '\r' && source.as_bytes().get(i + 1) != Some(&b'\n'))
            {
                lines.push((end, end - delta));
            }
        }
        Self {
            filename: filename.into(),
            lines,
            corrections,
        }
    }

    pub fn position(&self, offset: u32) -> SourcePosition {
        let line = self.lines.partition_point(|&(start, _)| start <= offset);
        let n = self.corrections.partition_point(|&(end, _)| end <= offset);
        let delta = self.corrections[..n].last().map_or(0, |&(_, delta)| delta);
        SourcePosition {
            line: line as u32,
            column: offset - delta - self.lines[line - 1].1 + 1,
        }
    }

    fn diagnostic(&self, span: Span, message: String) -> CompileDiagnostic {
        CompileDiagnostic {
            span: span.start..span.end,
            position: self.position(span.start),
            message,
        }
    }

    fn report(&self, diagnostics: Vec<CompileDiagnostic>) -> CompileError {
        use std::fmt::Write;
        let mut message = String::new();
        for d in &diagnostics {
            if !message.is_empty() {
                message.push('\n');
            }
            let text = d
                .message
                .strip_prefix("SyntaxError: ")
                .unwrap_or(&d.message);
            let _ = write!(
                message,
                "{}:{}:{}: {text}",
                self.filename, d.position.line, d.position.column
            );
        }
        CompileError {
            filename: self.filename.clone(),
            diagnostics,
            message,
        }
    }

    pub fn syntax_errors(&self, errors: &[Diagnostic]) -> CompileError {
        self.report(
            errors
                .iter()
                .map(|d| self.diagnostic(d.span, format!("SyntaxError: {}", d.message)))
                .collect(),
        )
    }

    pub fn error(&self, span: Span, message: String) -> CompileError {
        self.report(vec![self.diagnostic(span, message)])
    }
}
