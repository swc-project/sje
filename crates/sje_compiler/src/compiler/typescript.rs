//! Erase types before JavaScript analysis so type bindings never reach the VM.

use std::borrow::Cow;

use swc_next_ecma_ast::{DUMMY_SP, Lang, SourceType};
use swc_next_ecma_parser::{CommentMode, Options, Parser, TokenParserConfig, TokenTag};

use super::{CompileError, CompiledModule, compile_with_original_source, with_parser_allocator};

/// Returns whether a path selects the TypeScript frontend. The frontend
/// rejects unsupported variants such as declaration files, TSX, and CommonJS.
pub fn is_typescript_path(filename: &str) -> bool {
    Lang::from_path(filename).is_typescript()
}

pub(super) fn compile(source: &str, filename: &str) -> Result<CompiledModule, CompileError> {
    let error = |span, message| CompileError::at(source, filename, span, message);
    if Lang::from_path(filename) != Lang::Ts || filename.ends_with(".cts") {
        return Err(error(
            DUMMY_SP,
            "SyntaxError: Unsupported TypeScript file. Use a .ts or .mts module.".into(),
        ));
    }

    let code = with_parser_allocator(|allocator| {
        let options = Options {
            source_type: SourceType::Module,
            lang: Lang::Ts,
            // The eraser needs parentheses to preserve expression boundaries.
            preserve_parens: true,
            comments: CommentMode::None,
            ..Options::default()
        };
        let parsed = Parser::init(allocator, source, options, TokenParserConfig).parse();
        if !parsed.diagnostics.is_empty() {
            return Err(
                super::SourceIndex::new(filename, source).syntax_errors(&parsed.diagnostics)
            );
        }
        // SWC preserves decorators, but SJE cannot execute them.
        if let Some(token) = parsed.tokens.iter().find(|t| t.tag() == TokenTag::At) {
            return Err(error(
                token.span(),
                "SyntaxError: Decorators are not supported".into(),
            ));
        }
        let stripped = swc_next_type_strip::strip_types(&parsed.ast);
        if let Some(unsupported) = stripped.unsupported_syntax {
            return Err(error(unsupported.span, unsupported.kind.message().into()));
        }
        // Release the TS arena before parsing the output as JavaScript.
        Ok(match stripped.code {
            Cow::Borrowed(_) => Cow::Borrowed(source),
            Cow::Owned(code) => Cow::Owned(preserve_byte_offsets(source, code)),
        })
    })?;
    compile_with_original_source(&code, source, filename, SourceType::Module)
}

// SWC replaces each erased UTF-16 code unit with one space. Pad erased
// non-ASCII characters to their original byte width so JavaScript spans
// still index the original UTF-8 input. SourceIndex reads columns from it.
fn preserve_byte_offsets(source: &str, code: String) -> String {
    if source.len() == code.len() {
        return code;
    }
    let mut padded = String::with_capacity(source.len());
    let mut output = code.chars();
    for original in source.chars() {
        let start = padded.len();
        let replacement = output.next().unwrap();
        padded.push(replacement);
        if original.len_utf16() > replacement.len_utf16() {
            padded.push(output.next().unwrap());
        }
        let end = start + original.len_utf8();
        padded.extend(std::iter::repeat_n(' ', end - padded.len()));
    }
    padded
}
