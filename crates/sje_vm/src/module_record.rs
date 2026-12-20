//! Static module records and the export resolution of module linking
//! (ECMA-262 16.2.1.6.3 ResolveExport and 16.2.1.6.4 InitializeEnvironment).

use std::collections::HashMap;

use sje_compiler::{CompiledModule, MODULE_NAME_ALL};
use sje_runtime::JsError;

/// Static import and export entries of one module in the module graph.
pub(crate) enum ModuleLinkRecord {
    /// A Source Text Module Record.
    Source(SourceRecord),
    /// A Synthetic Module Record (a JSON or host module) with these export names.
    Synthetic(Vec<String>),
}

/// Import and export entries of a Source Text Module Record. `None` as an import name means
/// the namespace object of the requested module.
pub(crate) struct SourceRecord {
    imports: Vec<(String, Option<String>)>,
    local_exports: Vec<(String, String)>,
    indirect_exports: Vec<(String, String, Option<String>)>,
    star_exports: Vec<String>,
}

impl SourceRecord {
    /// Copies the module record of `module` out of its string table.
    pub(crate) fn from_compiled(module: &CompiledModule) -> Self {
        let record = &module.module_record;
        let name = |idx: u32| module.strings[idx as usize].clone();
        let opt_name = |idx: u32| (idx != MODULE_NAME_ALL).then(|| name(idx));
        Self {
            imports: record
                .imports
                .iter()
                .map(|e| (name(e.request), opt_name(e.import_name)))
                .collect(),
            local_exports: record
                .local_exports
                .iter()
                .map(|e| (name(e.export_name), name(e.local_name)))
                .collect(),
            indirect_exports: record
                .indirect_exports
                .iter()
                .map(|e| {
                    (
                        name(e.export_name),
                        name(e.request),
                        opt_name(e.import_name),
                    )
                })
                .collect(),
            star_exports: record.star_exports.iter().map(|&r| name(r)).collect(),
        }
    }
}

/// The result of ResolveExport. A binding is a module key and a binding name, where `None` is
/// the namespace object of the module.
#[derive(Debug, PartialEq, Eq)]
enum Resolution<'a> {
    Binding(&'a str, Option<&'a str>),
    NotFound,
    Ambiguous,
}

/// The module records of the module graph, keyed by module key.
#[derive(Default)]
pub(crate) struct ModuleRecords {
    records: HashMap<String, ModuleLinkRecord>,
    /// Module key -> (module request specifier -> requested module key).
    requests: HashMap<String, HashMap<String, String>>,
}

impl ModuleRecords {
    pub(crate) fn insert(&mut self, key: &str, record: ModuleLinkRecord) {
        self.records.insert(key.to_owned(), record);
    }

    pub(crate) fn set_requests(&mut self, key: &str, requests: HashMap<String, String>) {
        self.requests.insert(key.to_owned(), requests);
    }

    pub(crate) fn remove(&mut self, key: &str) {
        self.records.remove(key);
        self.requests.remove(key);
    }

    /// Resolves each import and indirect export of the module `key`, and returns a
    /// `SyntaxError` when one of them names no export or an ambiguous export.
    pub(crate) fn check_links(&self, key: &str) -> Result<(), JsError> {
        let Some(ModuleLinkRecord::Source(record)) = self.records.get(key) else {
            return Ok(());
        };
        for (export_name, request, import_name) in &record.indirect_exports {
            let resolution = self.resolve_export(key, export_name, &mut Vec::new());
            check_resolution(
                resolution,
                request,
                import_name.as_deref().unwrap_or(export_name),
            )?;
        }
        for (request, import_name) in &record.imports {
            let Some(import_name) = import_name else {
                continue;
            };
            let Some(imported) = self.imported_module(key, request) else {
                continue;
            };
            let resolution = self.resolve_export(imported, import_name, &mut Vec::new());
            check_resolution(resolution, request, import_name)?;
        }
        Ok(())
    }

    fn imported_module(&self, key: &str, request: &str) -> Option<&str> {
        self.requests
            .get(key)
            .and_then(|requests| requests.get(request))
            .map(String::as_str)
    }

    /// ECMA-262 ResolveExport. `resolve_set` holds the (module, export name) pairs that the
    /// current resolution already visits, so that circular imports resolve to nothing.
    fn resolve_export<'a>(
        &'a self,
        key: &'a str,
        export_name: &'a str,
        resolve_set: &mut Vec<(&'a str, &'a str)>,
    ) -> Resolution<'a> {
        let Some((key, record)) = self.records.get_key_value(key) else {
            // A module without a static record cannot be checked. Accept the import.
            return Resolution::Binding(key, Some(export_name));
        };
        let record = match record {
            ModuleLinkRecord::Synthetic(names) => {
                return if names.iter().any(|name| name == export_name) {
                    Resolution::Binding(key, Some(export_name))
                } else {
                    Resolution::NotFound
                };
            }
            ModuleLinkRecord::Source(record) => record,
        };
        if resolve_set.contains(&(key.as_str(), export_name)) {
            // A circular import request.
            return Resolution::NotFound;
        }
        resolve_set.push((key, export_name));
        for (name, local) in &record.local_exports {
            if name == export_name {
                return Resolution::Binding(key, Some(local));
            }
        }
        for (name, request, import_name) in &record.indirect_exports {
            if name == export_name {
                let Some(imported) = self.imported_module(key, request) else {
                    return Resolution::Binding(key, Some(export_name));
                };
                return match import_name {
                    None => Resolution::Binding(imported, None),
                    Some(import_name) => self.resolve_export(imported, import_name, resolve_set),
                };
            }
        }
        if export_name == "default" {
            // `export *` never provides a default export.
            return Resolution::NotFound;
        }
        let mut star_resolution = Resolution::NotFound;
        for request in &record.star_exports {
            let Some(imported) = self.imported_module(key, request) else {
                continue;
            };
            match self.resolve_export(imported, export_name, resolve_set) {
                Resolution::Ambiguous => return Resolution::Ambiguous,
                Resolution::NotFound => {}
                resolution => {
                    if star_resolution == Resolution::NotFound {
                        star_resolution = resolution;
                    } else if star_resolution != resolution {
                        return Resolution::Ambiguous;
                    }
                }
            }
        }
        star_resolution
    }
}

fn check_resolution(resolution: Resolution<'_>, request: &str, name: &str) -> Result<(), JsError> {
    match resolution {
        Resolution::Binding(..) => Ok(()),
        Resolution::NotFound => Err(JsError::syntax_error(format!(
            "The requested module '{request}' does not provide an export named '{name}'"
        ))),
        Resolution::Ambiguous => Err(JsError::syntax_error(format!(
            "The requested module '{request}' contains conflicting star exports for name '{name}'"
        ))),
    }
}
