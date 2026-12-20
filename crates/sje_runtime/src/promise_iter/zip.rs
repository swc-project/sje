//! `Iterator.zip` and `Iterator.zipKeyed` (ECMA-262 27.1.3.2.4 and 27.1.3.2.5).

use std::rc::Rc;

use sje_value::{JsValue, ObjId};

use super::alloc_iterator_helper;
use crate::{
    error::{JsError, JsResult},
    exotic::{GeneratorStatus, IteratorHelperState, IteratorRecord, ZipMode},
    heap::{Heap, JsInvoker, PropKey},
};

/// `Iterator.zip(iterables, options)`.
pub(super) fn iterator_zip(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let iterables = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if !iterables.is_object_like() {
        return Err(JsError::type_error(
            "Iterator.zip iterables is not an object",
        ));
    }
    let options = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let mark = heap.temp_roots_mark();
    let result = zip_with_roots(heap, invoker, iterables, options);
    heap.truncate_gc_roots(mark);
    result
}

fn zip_with_roots(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    iterables: JsValue,
    options: JsValue,
) -> JsResult<JsValue> {
    let (mode, padding_option) = read_zip_options(heap, invoker, options)?;
    let input = heap.get_iterator_record(invoker, iterables, false)?;
    root_record(heap, input);
    let mut iters = Vec::new();
    loop {
        let (value, done) = match heap.iterator_record_step(invoker, input) {
            Ok(step) => step,
            Err(err) => return Err(heap.close_iters_on_error(invoker, &iters, err)),
        };
        if done {
            break;
        }
        match heap.get_iterator_flattenable(invoker, value, false) {
            Ok(iter) => {
                root_record(heap, iter);
                iters.push(iter);
            }
            Err(err) => {
                let err = heap.close_iters_on_error(invoker, &iters, err);
                heap.iterator_close_on_error(invoker, input.iterator, &err);
                return Err(err);
            }
        }
    }
    let padding = if mode != ZipMode::Longest {
        Vec::new()
    } else if padding_option.is_undefined() {
        vec![JsValue::UNDEFINED; iters.len()]
    } else {
        read_padding_iterable(heap, invoker, padding_option, &iters)?
    };
    Ok(alloc_zip(heap, iters, mode, padding, None))
}

/// Reads `iters.len()` padding values from the iterable `padding_option`, closing `iters`
/// when that fails.
fn read_padding_iterable(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    padding_option: JsValue,
    iters: &[IteratorRecord],
) -> JsResult<Vec<JsValue>> {
    let padding_iter = match heap.get_iterator_record(invoker, padding_option, false) {
        Ok(iter) => iter,
        Err(err) => return Err(heap.close_iters_on_error(invoker, iters, err)),
    };
    root_record(heap, padding_iter);
    let mut padding = Vec::with_capacity(iters.len());
    let mut using_iterator = true;
    for _ in 0..iters.len() {
        if using_iterator {
            match heap.iterator_record_step(invoker, padding_iter) {
                Ok((_, true)) => using_iterator = false,
                Ok((value, false)) => {
                    heap.push_gc_root(value);
                    padding.push(value);
                }
                Err(err) => return Err(heap.close_iters_on_error(invoker, iters, err)),
            }
        }
        if !using_iterator {
            padding.push(JsValue::UNDEFINED);
        }
    }
    if using_iterator && let Err(err) = heap.iterator_close_normal(invoker, padding_iter.iterator) {
        return Err(heap.close_iters_on_error(invoker, iters, err));
    }
    Ok(padding)
}

/// `Iterator.zipKeyed(iterables, options)`.
pub(super) fn iterator_zip_keyed(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let iterables = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if !iterables.is_object_like() {
        return Err(JsError::type_error(
            "Iterator.zipKeyed iterables is not an object",
        ));
    }
    let options = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let mark = heap.temp_roots_mark();
    let result = zip_keyed_with_roots(heap, invoker, iterables, options);
    heap.truncate_gc_roots(mark);
    result
}

fn zip_keyed_with_roots(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    iterables: JsValue,
    options: JsValue,
) -> JsResult<JsValue> {
    let (mode, padding_option) = read_zip_options(heap, invoker, options)?;
    let all_keys = if let Some(oid) = iterables.as_obj_id()
        && heap.is_proxy_obj(oid)
    {
        heap.proxy_own_keys(invoker, oid)?
    } else {
        heap.module_namespace_evaluate_val(invoker, iterables, None)?;
        heap.ordinary_own_keys(iterables)?
    };
    for &key in &all_keys {
        heap.push_gc_root(key_value(key));
    }
    let k_enumerable = heap.intern("enumerable");
    let mut keys = Vec::new();
    let mut iters = Vec::new();
    for key in all_keys {
        let step = (|| -> JsResult<Option<IteratorRecord>> {
            let desc = heap.get_own_property_descriptor_val(invoker, iterables, key)?;
            if desc.is_undefined() {
                return Ok(None);
            }
            let enumerable = heap.get_property_invoker(invoker, desc, k_enumerable)?;
            if !heap.to_boolean(enumerable) {
                return Ok(None);
            }
            let value = heap.get_prop_key_invoker(invoker, iterables, key)?;
            if value.is_undefined() {
                return Ok(None);
            }
            heap.get_iterator_flattenable(invoker, value, false)
                .map(Some)
        })();
        match step {
            Ok(None) => {}
            Ok(Some(iter)) => {
                root_record(heap, iter);
                keys.push(key_value(key));
                iters.push(iter);
            }
            Err(err) => return Err(heap.close_iters_on_error(invoker, &iters, err)),
        }
    }
    let mut padding = Vec::new();
    if mode == ZipMode::Longest {
        if padding_option.is_undefined() {
            padding.resize(iters.len(), JsValue::UNDEFINED);
        } else {
            for &key in &keys {
                let key = heap.to_prop_key(key);
                match heap.get_prop_key_invoker(invoker, padding_option, key) {
                    Ok(value) => {
                        heap.push_gc_root(value);
                        padding.push(value);
                    }
                    Err(err) => return Err(heap.close_iters_on_error(invoker, &iters, err)),
                }
            }
        }
    }
    Ok(alloc_zip(heap, iters, mode, padding, Some(keys)))
}

fn key_value(key: PropKey) -> JsValue {
    match key {
        PropKey::Str(s) => JsValue::from_str_id(s),
        PropKey::Sym(s) => JsValue::from_sym_id(s),
    }
}

/// Roots the values of `record` until the caller truncates the GC roots.
fn root_record(heap: &mut Heap, record: IteratorRecord) {
    heap.push_gc_root(record.iterator);
    if let Some(next) = record.next_method {
        heap.push_gc_root(next);
    }
}

/// Reads the `mode` and `padding` options of `Iterator.zip` and `Iterator.zipKeyed`.
fn read_zip_options(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    options: JsValue,
) -> JsResult<(ZipMode, JsValue)> {
    if options.is_undefined() {
        return Ok((ZipMode::Shortest, JsValue::UNDEFINED));
    }
    if !options.is_object_like() {
        return Err(JsError::type_error("options must be an object"));
    }
    let k_mode = heap.intern("mode");
    let mode = heap.get_property_invoker(invoker, options, k_mode)?;
    let mode = if mode.is_undefined() {
        ZipMode::Shortest
    } else {
        match mode.as_str_id().map(|s| heap.get_str(s)) {
            Some("shortest") => ZipMode::Shortest,
            Some("longest") => ZipMode::Longest,
            Some("strict") => ZipMode::Strict,
            _ => {
                return Err(JsError::type_error(
                    "mode must be \"shortest\", \"longest\", or \"strict\"",
                ));
            }
        }
    };
    if mode != ZipMode::Longest {
        return Ok((mode, JsValue::UNDEFINED));
    }
    let k_padding = heap.intern("padding");
    let padding = heap.get_property_invoker(invoker, options, k_padding)?;
    if !padding.is_undefined() && !padding.is_object_like() {
        return Err(JsError::type_error("padding must be an object"));
    }
    heap.push_gc_root(padding);
    Ok((mode, padding))
}

fn alloc_zip(
    heap: &mut Heap,
    iters: Vec<IteratorRecord>,
    mode: ZipMode,
    padding: Vec<JsValue>,
    keys: Option<Vec<JsValue>>,
) -> JsValue {
    alloc_iterator_helper(
        heap,
        IteratorHelperState::Zip {
            iters: iters.into_iter().map(Some).collect(),
            mode,
            padding: Rc::from(padding),
            keys: keys.map(Rc::from),
            status: GeneratorStatus::SuspendedStart,
        },
    )
}

impl Heap {
    /// `IteratorCloseAll(iters, ThrowCompletion(err))`: closes `iters` in reverse order and
    /// returns `err`.
    fn close_iters_on_error(
        &mut self,
        invoker: &mut dyn JsInvoker,
        iters: &[IteratorRecord],
        err: JsError,
    ) -> JsError {
        for iter in iters.iter().rev() {
            self.iterator_close_on_error(invoker, iter.iterator, &err);
        }
        err
    }

    /// `IteratorCloseAll(openIters, ThrowCompletion(err))` for the open iterators of a zip
    /// helper.
    fn close_zip_iters_on_error(
        &mut self,
        invoker: &mut dyn JsInvoker,
        iters: &[Option<IteratorRecord>],
        err: JsError,
    ) -> JsError {
        for iter in iters.iter().rev().flatten() {
            self.iterator_close_on_error(invoker, iter.iterator, &err);
        }
        err
    }

    /// `IteratorCloseAll(openIters, ReturnCompletion(undefined))` for the open iterators of
    /// a zip helper: returns the first error that closing an iterator throws.
    pub(super) fn close_zip_iters(
        &mut self,
        invoker: &mut dyn JsInvoker,
        iters: &[Option<IteratorRecord>],
    ) -> JsResult<()> {
        for (n, iter) in iters.iter().enumerate().rev() {
            let Some(iter) = iter else {
                continue;
            };
            if let Err(err) = self.iterator_close_normal(invoker, iter.iterator) {
                return Err(self.close_zip_iters_on_error(invoker, &iters[..n], err));
            }
        }
        Ok(())
    }

    /// Marks the underlying iterator `i` of the zip helper `oid` as no longer open.
    fn remove_zip_iter(&mut self, oid: ObjId, iters: &mut [Option<IteratorRecord>], i: usize) {
        iters[i] = None;
        if let Some(IteratorHelperState::Zip { iters: slot, .. }) = self.helper_state_mut(oid) {
            slot[i] = None;
        }
    }

    /// Runs the `IteratorZip` closure until it yields the next result or completes.
    pub(super) fn run_zip(
        &mut self,
        invoker: &mut dyn JsInvoker,
        oid: ObjId,
        mut iters: Vec<Option<IteratorRecord>>,
        mode: ZipMode,
        padding: &[JsValue],
        keys: Option<&[JsValue]>,
    ) -> JsResult<(JsValue, bool)> {
        if iters.is_empty() {
            return Ok((JsValue::UNDEFINED, true));
        }
        let mark = self.temp_roots_mark();
        let mut results = Vec::with_capacity(iters.len());
        for i in 0..iters.len() {
            let Some(iter) = iters[i] else {
                results.push(padding[i]);
                continue;
            };
            let (value, done) = match self.iterator_record_step(invoker, iter) {
                Ok(step) => step,
                Err(err) => {
                    self.truncate_gc_roots(mark);
                    self.remove_zip_iter(oid, &mut iters, i);
                    return Err(self.close_zip_iters_on_error(invoker, &iters, err));
                }
            };
            if !done {
                self.push_gc_root(value);
                results.push(value);
                continue;
            }
            self.remove_zip_iter(oid, &mut iters, i);
            match mode {
                ZipMode::Shortest => {
                    self.truncate_gc_roots(mark);
                    self.close_zip_iters(invoker, &iters)?;
                    return Ok((JsValue::UNDEFINED, true));
                }
                ZipMode::Strict => {
                    self.truncate_gc_roots(mark);
                    self.finish_strict_zip(invoker, oid, &mut iters, i)?;
                    return Ok((JsValue::UNDEFINED, true));
                }
                ZipMode::Longest => {
                    if iters.iter().all(Option::is_none) {
                        self.truncate_gc_roots(mark);
                        return Ok((JsValue::UNDEFINED, true));
                    }
                    results.push(padding[i]);
                }
            }
        }
        let result = match keys {
            None => JsValue::from_arr_id(self.alloc_array(results)),
            Some(keys) => {
                let obj = JsValue::from_obj_id(self.alloc_object_with_proto(None));
                for (&key, &value) in keys.iter().zip(&results) {
                    let key = self.to_prop_key(key);
                    self.create_data_property(invoker, obj, key, value)?;
                }
                obj
            }
        };
        self.truncate_gc_roots(mark);
        Ok((result, false))
    }

    /// Handles a done iterator `i` of a strict zip helper: checks that all other
    /// iterators are done too, and throws a `TypeError` after closing the open iterators
    /// when they are not.
    fn finish_strict_zip(
        &mut self,
        invoker: &mut dyn JsInvoker,
        oid: ObjId,
        iters: &mut [Option<IteratorRecord>],
        i: usize,
    ) -> JsResult<()> {
        let mismatch = || JsError::type_error("Iterator.zip iterators have different lengths");
        if i != 0 {
            return Err(self.close_zip_iters_on_error(invoker, iters, mismatch()));
        }
        for k in 1..iters.len() {
            let Some(iter) = iters[k] else {
                continue;
            };
            match self.iterator_record_step_done(invoker, iter) {
                Ok(true) => self.remove_zip_iter(oid, iters, k),
                Ok(false) => return Err(self.close_zip_iters_on_error(invoker, iters, mismatch())),
                Err(err) => {
                    self.remove_zip_iter(oid, iters, k);
                    return Err(self.close_zip_iters_on_error(invoker, iters, err));
                }
            }
        }
        Ok(())
    }
}
