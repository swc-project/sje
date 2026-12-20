//! Fast `JSON.parse` and `fearless_simd`-accelerated `JSON.stringify`.

use std::ops::Range;

use rustc_hash::{FxHashMap, FxHashSet};
use sje_value::{ArrId, JsValue, ObjId, StrId, format_js_i32, format_js_number, simd_str};

use crate::{
    error::{JsError, JsResult},
    heap::Heap,
};

/// Parse-node metadata captured during `JSON.parse` when a reviver is supplied,
/// preserving exact source token spans for primitive values.
#[derive(Debug, Clone)]
pub enum JsonParseNode {
    Primitive(JsValue, Range<usize>),
    Array(ArrId, Vec<JsonParseNode>),
    Object(ObjId, FxHashMap<StrId, JsonParseNode>),
}

/// Parses a JSON string into a heap `JsValue`.
pub fn json_parse(heap: &mut Heap, input: &str) -> JsResult<JsValue> {
    let mut parser = JsonParser {
        bytes: input.as_bytes(),
        pos: 0,
        track_nodes: false,
    };
    parser.skip_ws();
    let (val, _) = parser.parse_value(heap)?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(JsError::syntax_error(format!(
            "Unexpected token in JSON at position {}",
            parser.pos
        )));
    }
    Ok(val)
}

/// Parses a JSON string into a heap `JsValue` together with its parse-node tree
/// for `JSON.parse` reviver `context.source` tracking.
pub fn json_parse_with_nodes(heap: &mut Heap, input: &str) -> JsResult<(JsValue, JsonParseNode)> {
    let mut parser = JsonParser {
        bytes: input.as_bytes(),
        pos: 0,
        track_nodes: true,
    };
    parser.skip_ws();
    let (val, node) = parser.parse_value(heap)?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(JsError::syntax_error(format!(
            "Unexpected token in JSON at position {}",
            parser.pos
        )));
    }
    Ok((val, node.expect("track_nodes always produces a node")))
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    track_nodes: bool,
}

impl<'a> JsonParser<'a> {
    #[inline]
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\n' | b'\r' => self.pos += 1,
                _ => break,
            }
        }
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self, heap: &mut Heap) -> JsResult<(JsValue, Option<JsonParseNode>)> {
        self.skip_ws();
        let start = self.pos;
        let b = self
            .peek()
            .ok_or_else(|| JsError::syntax_error("Unexpected end of JSON input"))?;
        match b {
            b'n' => {
                let val = self.parse_literal(b"null", JsValue::NULL)?;
                let node = self
                    .track_nodes
                    .then_some(JsonParseNode::Primitive(val, start..self.pos));
                Ok((val, node))
            }
            b't' => {
                let val = self.parse_literal(b"true", JsValue::TRUE)?;
                let node = self
                    .track_nodes
                    .then_some(JsonParseNode::Primitive(val, start..self.pos));
                Ok((val, node))
            }
            b'f' => {
                let val = self.parse_literal(b"false", JsValue::FALSE)?;
                let node = self
                    .track_nodes
                    .then_some(JsonParseNode::Primitive(val, start..self.pos));
                Ok((val, node))
            }
            b'"' => {
                let s = self.parse_string()?;
                let val = JsValue::from_str_id(heap.alloc_string(s));
                let node = self
                    .track_nodes
                    .then_some(JsonParseNode::Primitive(val, start..self.pos));
                Ok((val, node))
            }
            b'[' => self.parse_array(heap),
            b'{' => self.parse_object(heap),
            b'-' | b'0'..=b'9' => {
                let val = self.parse_number()?;
                let node = self
                    .track_nodes
                    .then_some(JsonParseNode::Primitive(val, start..self.pos));
                Ok((val, node))
            }
            _ => Err(JsError::syntax_error(format!(
                "Unexpected token '{}' in JSON at position {}",
                b as char, self.pos
            ))),
        }
    }

    fn parse_literal(&mut self, expected: &[u8], val: JsValue) -> JsResult<JsValue> {
        if self.bytes[self.pos..].starts_with(expected) {
            self.pos += expected.len();
            Ok(val)
        } else {
            Err(JsError::syntax_error(format!(
                "Unexpected token in JSON at position {}",
                self.pos
            )))
        }
    }

    fn unicode_escape(&mut self) -> JsResult<u16> {
        let hex = self
            .bytes
            .get(self.pos..self.pos + 4)
            .filter(|bytes| bytes.iter().all(u8::is_ascii_hexdigit))
            .ok_or_else(|| JsError::syntax_error("Invalid Unicode escape in JSON"))?;
        self.pos += 4;
        let hex = std::str::from_utf8(hex).unwrap();
        Ok(u16::from_str_radix(hex, 16).unwrap())
    }

    fn parse_string(&mut self) -> JsResult<String> {
        self.pos += 1; // skip opening '"'
        let start = self.pos;
        // Fast scan for unescaped closing quote.
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                let s = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|_| JsError::syntax_error("Invalid UTF-8 in JSON string"))?
                    .to_owned();
                self.pos += 1;
                return Ok(s);
            }
            if b == b'\\' || b < 0x20 {
                break;
            }
            self.pos += 1;
        }

        let mut out = String::from(
            std::str::from_utf8(&self.bytes[start..self.pos])
                .map_err(|_| JsError::syntax_error("Invalid UTF-8 in JSON string"))?,
        );
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b < 0x20 {
                return Err(JsError::syntax_error(
                    "Bad control character in JSON string",
                ));
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self
                    .bytes
                    .get(self.pos)
                    .ok_or_else(|| JsError::syntax_error("Unterminated escape in JSON string"))?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let first = self.unicode_escape()?;
                        let mut ch = char::from_u32(u32::from(first));
                        if (0xd800..=0xdbff).contains(&first)
                            && self.bytes[self.pos..].starts_with(b"\\u")
                        {
                            let next = self.pos;
                            self.pos += 2;
                            let second = self.unicode_escape()?;
                            if (0xdc00..=0xdfff).contains(&second) {
                                ch = char::decode_utf16([first, second]).next().unwrap().ok();
                            } else {
                                self.pos = next;
                            }
                        }
                        out.push(ch.unwrap_or(char::REPLACEMENT_CHARACTER));
                    }
                    _ => return Err(JsError::syntax_error("Invalid escape sequence in JSON")),
                }
            } else {
                let rest = std::str::from_utf8(&self.bytes[self.pos..])
                    .map_err(|_| JsError::syntax_error("Invalid UTF-8 in JSON string"))?;
                let ch = rest.chars().next().unwrap();
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err(JsError::syntax_error("Unterminated string in JSON"))
    }

    fn parse_number(&mut self) -> JsResult<JsValue> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        let mut is_float = false;
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            while let Some(b) = self.peek() {
                if b.is_ascii_digit() {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            while let Some(b) = self.peek() {
                if b.is_ascii_digit() {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }
        let slice = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| JsError::syntax_error("Invalid number in JSON"))?;
        if !is_float
            && slice != "-0"
            && let Ok(i) = slice.parse::<i32>()
        {
            return Ok(JsValue::from_i32(i));
        }
        let f = slice
            .parse::<f64>()
            .map_err(|_| JsError::syntax_error("Invalid number in JSON"))?;
        Ok(JsValue::from_number(f))
    }

    fn parse_array(&mut self, heap: &mut Heap) -> JsResult<(JsValue, Option<JsonParseNode>)> {
        self.pos += 1; // skip '['
        let mut elements = Vec::new();
        let mut child_nodes = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            let aid = heap.alloc_array(elements);
            let node = self
                .track_nodes
                .then_some(JsonParseNode::Array(aid, child_nodes));
            return Ok((JsValue::from_arr_id(aid), node));
        }
        loop {
            let (v, child_node) = self.parse_value(heap)?;
            elements.push(v);
            if self.track_nodes {
                child_nodes.push(child_node.expect("track_nodes always produces a node"));
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    let aid = heap.alloc_array(elements);
                    let node = self
                        .track_nodes
                        .then_some(JsonParseNode::Array(aid, child_nodes));
                    return Ok((JsValue::from_arr_id(aid), node));
                }
                _ => {
                    return Err(JsError::syntax_error(format!(
                        "Expected ',' or ']' in JSON array at position {}",
                        self.pos
                    )));
                }
            }
        }
    }

    fn parse_object(&mut self, heap: &mut Heap) -> JsResult<(JsValue, Option<JsonParseNode>)> {
        self.pos += 1; // skip '{'
        let obj_id = heap.alloc_object();
        let mut child_nodes = FxHashMap::default();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            let node = self
                .track_nodes
                .then_some(JsonParseNode::Object(obj_id, child_nodes));
            return Ok((JsValue::from_obj_id(obj_id), node));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(JsError::syntax_error(format!(
                    "Expected string key in JSON object at position {}",
                    self.pos
                )));
            }
            let key_str = self.parse_string()?;
            let key_id = heap.intern(&key_str);
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(JsError::syntax_error(format!(
                    "Expected ':' after property name in JSON at position {}",
                    self.pos
                )));
            }
            self.pos += 1;
            let (val, child_node) = self.parse_value(heap)?;
            heap.set_object_prop(obj_id, key_id, val);
            if self.track_nodes {
                child_nodes.insert(
                    key_id,
                    child_node.expect("track_nodes always produces a node"),
                );
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    let node = self
                        .track_nodes
                        .then_some(JsonParseNode::Object(obj_id, child_nodes));
                    return Ok((JsValue::from_obj_id(obj_id), node));
                }
                _ => {
                    return Err(JsError::syntax_error(format!(
                        "Expected ',' or '}}' in JSON object at position {}",
                        self.pos
                    )));
                }
            }
        }
    }
}

/// Serializes a `JsValue` into a JSON string, returning `Ok(None)` when the
/// top-level value is `undefined`, a function, or a symbol.
pub fn json_stringify(heap: &Heap, val: JsValue, indent: Option<&str>) -> JsResult<Option<String>> {
    if val.is_undefined() || val.is_callable() || val.is_symbol() {
        return Ok(None);
    }
    let mut out = String::with_capacity(64);
    let mut seen = FxHashSet::default();
    write_json_value(heap, val, &mut out, &mut seen, indent, 0)?;
    Ok(Some(out))
}

fn write_json_string(s: &str, out: &mut String) {
    out.push('"');
    if !simd_str::needs_json_escape(s.as_bytes()) {
        out.push_str(s);
        out.push('"');
        return;
    }
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_json_value(
    heap: &Heap,
    val: JsValue,
    out: &mut String,
    seen: &mut FxHashSet<u64>,
    indent: Option<&str>,
    depth: usize,
) -> JsResult<()> {
    if val.is_null() {
        out.push_str("null");
    } else if let Some(b) = val.as_bool() {
        out.push_str(if b { "true" } else { "false" });
    } else if let Some(i) = val.as_i32() {
        out.push_str(&format_js_i32(i));
    } else if let Some(n) = val.as_f64_only() {
        if n.is_finite() {
            out.push_str(&format_js_number(n));
        } else {
            out.push_str("null");
        }
    } else if let Some(sid) = val.as_str_id() {
        write_json_string(heap.get_str(sid), out);
    } else if let Some(aid) = val.as_arr_id() {
        if !seen.insert(val.raw_bits()) {
            return Err(JsError::type_error("Converting circular structure to JSON"));
        }
        let elems = &heap.get_array(aid).elements;
        out.push('[');
        for (idx, &el) in elems.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            if let Some(ind) = indent {
                out.push('\n');
                for _ in 0..=depth {
                    out.push_str(ind);
                }
            }
            if el.is_undefined() || el.is_callable() || el.is_symbol() || el.is_empty() {
                out.push_str("null");
            } else {
                write_json_value(heap, el, out, seen, indent, depth + 1)?;
            }
        }
        if !elems.is_empty()
            && let Some(ind) = indent
        {
            out.push('\n');
            for _ in 0..depth {
                out.push_str(ind);
            }
        }
        out.push(']');
        seen.remove(&val.raw_bits());
    } else if let Some(oid) = val.as_obj_id() {
        if !seen.insert(val.raw_bits()) {
            return Err(JsError::type_error("Converting circular structure to JSON"));
        }
        let keys = heap.object_own_keys(oid);
        out.push('{');
        let mut first = true;
        for key in keys {
            let v = heap.get_object_prop(oid, key);
            if v.is_undefined() || v.is_callable() || v.is_symbol() {
                continue;
            }
            if !first {
                out.push(',');
            }
            first = false;
            if let Some(ind) = indent {
                out.push('\n');
                for _ in 0..=depth {
                    out.push_str(ind);
                }
            }
            write_json_string(heap.get_str(key), out);
            out.push(':');
            if indent.is_some() {
                out.push(' ');
            }
            write_json_value(heap, v, out, seen, indent, depth + 1)?;
        }
        if !first && let Some(ind) = indent {
            out.push('\n');
            for _ in 0..depth {
                out.push_str(ind);
            }
        }
        out.push('}');
        seen.remove(&val.raw_bits());
    } else {
        out.push_str("{}");
    }
    Ok(())
}
