//! Executes one Test262 program in this process.
//!
//! The runner starts a child process for each test and calls [`run`] in it.
//! The child reads the program from standard input and writes its result to
//! standard output, one record on each line:
//!
//! - `PRINT <text>` for each call of `print`.
//! - `OK` when the program completes, or `ERROR <name>\t<message>` when it
//!   throws. `<name>` is the name of the error constructor, or empty when the
//!   thrown value is not an object.
//!
//! The records escape `\` and line breaks, so each record is one line. When
//! the child crashes or runs too long, it writes no final record.

use std::{
    io::{self, Read, Write},
    process::ExitCode,
};

use sje_compiler::{compile_module_source, compile_source};
use sje_runtime::{Heap, JsError, JsInvoker, JsResult, exotic::ExoticObject};
use sje_value::JsValue;
use sje_vm::Vm;

/// Runs the program on standard input as a script, or as a module when
/// `module` is true. `path` is the path of the test file. Module imports are
/// resolved relative to it.
pub fn run(path: &str, module: bool) -> ExitCode {
    let mut source = String::new();
    if let Err(e) = io::stdin().read_to_string(&mut source) {
        eprintln!("error: failed to read the program: {e}");
        return ExitCode::FAILURE;
    }

    let compiled = if module {
        compile_module_source(&source, path)
    } else {
        compile_source(&source, path)
    };
    let compiled = match compiled {
        Ok(compiled) => compiled,
        Err(e) => {
            write_record(&format!("ERROR SyntaxError\t{}", escape(&e.message)));
            return ExitCode::SUCCESS;
        }
    };

    let mut heap = Heap::new();
    install_host(&mut heap);
    let mut vm = Vm::new(compiled, &mut heap);
    let result = if module {
        vm.run_module(&mut heap, path).map(drop)
    } else {
        vm.run(&mut heap).map(drop)
    };
    match result {
        Ok(()) => write_record("OK"),
        Err(err) => {
            let (name, message) = describe_error(&mut heap, &err);
            write_record(&format!("ERROR {name}\t{}", escape(&message)));
        }
    }
    ExitCode::SUCCESS
}

fn write_record(record: &str) {
    let mut out = io::stdout().lock();
    let _ = writeln!(out, "{record}");
    let _ = out.flush();
}

/// Escapes `\` and line breaks.
fn escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\u{2028}' => out.push_str("\\u2028"),
            '\u{2029}' => out.push_str("\\u2029"),
            c => out.push(c),
        }
    }
    out
}

/// Returns the constructor name and the message of an uncaught error.
fn describe_error(heap: &mut Heap, err: &JsError) -> (String, String) {
    let value = match err {
        JsError::Runtime { kind, message } => return ((*kind).to_owned(), message.clone()),
        JsError::Thrown(value) => *value,
    };
    if value.as_obj_id().is_none() {
        return (String::new(), heap.value_to_string(value));
    }
    let constructor = heap.intern("constructor");
    let name = heap.intern("name");
    let message = heap.intern("message");
    let error_name = heap
        .get_property(value, constructor)
        .and_then(|ctor| heap.get_property(ctor, name))
        .map(|name| heap.value_to_string(name))
        .unwrap_or_default();
    let error_message = heap
        .get_property(value, message)
        .map(|message| heap.value_to_string(message))
        .unwrap_or_default();
    (error_name, error_message)
}

/// Defines the host functions that Test262 requires: `print` and the `$262`
/// object. `$262` has `global`, `evalScript`, and `detachArrayBuffer`. The
/// host cannot create realms, start agents, or run the garbage collector, so
/// `$262` has no `createRealm`, `agent`, or `gc`.
fn install_host(heap: &mut Heap) {
    let print = heap.register_native_fn("print", 1, host_print);
    heap.set_global("print", JsValue::from_native_fn_id(print));

    let test262 = heap.alloc_object();
    let global = heap.intern("global");
    heap.set_object_prop(test262, global, JsValue::from_obj_id(heap.global_obj));
    for (name, arity, func) in [
        ("evalScript", 1, host_eval_script as sje_runtime::NativeFn),
        ("detachArrayBuffer", 1, host_detach_array_buffer),
    ] {
        let id = heap.register_native_fn(name, arity, func);
        let key = heap.intern(name);
        heap.set_object_prop(test262, key, JsValue::from_native_fn_id(id));
    }
    heap.set_global("$262", JsValue::from_obj_id(test262));
}

fn host_print(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let text = args
        .first()
        .map(|&arg| heap.value_to_string(arg))
        .unwrap_or_default();
    write_record(&format!("PRINT {}", escape(&text)));
    Ok(JsValue::UNDEFINED)
}

fn host_eval_script(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let source = args
        .first()
        .map(|&arg| heap.value_to_string(arg))
        .unwrap_or_default();
    invoker.eval_source(heap, &source)
}

/// Detaches an `ArrayBuffer` with `ArrayBuffer.prototype.transfer`, which
/// detaches its receiver. A detached buffer stays detached, because
/// `DetachArrayBuffer` succeeds on it.
fn host_detach_array_buffer(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let buffer = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let Some(oid) = buffer.as_obj_id() else {
        return Err(JsError::type_error(
            "detachArrayBuffer requires an ArrayBuffer",
        ));
    };
    if let Some(ExoticObject::ArrayBuffer(ab)) = heap.get_object(oid).exotic()
        && ab.detached
    {
        return Ok(JsValue::NULL);
    }
    let transfer = heap.intern("transfer");
    let transfer = heap.get_property(buffer, transfer)?;
    invoker.invoke(heap, transfer, buffer, &[])?;
    Ok(JsValue::NULL)
}
