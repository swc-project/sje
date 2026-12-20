//! Static module records and the export resolution of module linking
//! (ECMA-262 16.2.1.6.3 ResolveExport and 16.2.1.6.4 InitializeEnvironment).

use std::collections::HashMap;

use sje_compiler::{CompiledModule, MODULE_NAME_ALL, MODULE_NAME_DEFERRED};
use sje_runtime::JsError;

/// Static import and export entries of one module in the module graph.
pub(crate) enum ModuleLinkRecord {
    /// A Source Text Module Record.
    Source(SourceRecord),
    /// A Synthetic Module Record (a JSON or host module) with these export names.
    Synthetic(Vec<String>),
}

/// The import name of an import entry or of an indirect export entry.
#[derive(Clone, Debug, PartialEq, Eq)]
enum ImportName {
    /// An export of the requested module.
    Name(String),
    /// The namespace object of the requested module (`import * as ns`).
    Namespace,
    /// The deferred namespace object of the requested module (`import defer * as ns`).
    DeferredNamespace,
}

impl ImportName {
    fn name(&self) -> Option<&str> {
        match self {
            Self::Name(name) => Some(name),
            Self::Namespace | Self::DeferredNamespace => None,
        }
    }
}

/// Import and export entries of a Source Text Module Record.
pub(crate) struct SourceRecord {
    imports: Vec<(String, ImportName)>,
    local_exports: Vec<(String, String)>,
    indirect_exports: Vec<(String, String, ImportName)>,
    star_exports: Vec<String>,
}

impl SourceRecord {
    /// Copies the module record of `module` out of its string table.
    pub(crate) fn from_compiled(module: &CompiledModule) -> Self {
        let record = &module.module_record;
        let name = |idx: u32| module.strings[idx as usize].clone();
        let opt_name = |idx: u32| match idx {
            MODULE_NAME_ALL => ImportName::Namespace,
            MODULE_NAME_DEFERRED => ImportName::DeferredNamespace,
            idx => ImportName::Name(name(idx)),
        };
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

/// The result of ResolveExport.
#[derive(Debug, PartialEq, Eq)]
enum Resolution<'a> {
    /// A binding of the module with this key.
    Binding(&'a str, BindingName<'a>),
    NotFound,
    Ambiguous,
}

impl<'a> Resolution<'a> {
    /// The binding that the module `key` stores under the export name `name`.
    fn local(key: &'a str, name: &'a str) -> Self {
        Self::Binding(
            key,
            BindingName::Local {
                local: name,
                export: name,
            },
        )
    }
}

/// The binding name of a resolved export.
#[derive(Clone, Copy, Debug, Eq)]
enum BindingName<'a> {
    /// The local binding `local`. The module stores its value under the export name
    /// `export`, which does not take part in comparisons.
    Local { local: &'a str, export: &'a str },
    /// The namespace object of the module, or its deferred namespace object when
    /// `deferred` is true.
    Namespace { deferred: bool },
}

impl PartialEq for BindingName<'_> {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Local { local: a, .. }, Self::Local { local: b, .. }) => a == b,
            (Self::Namespace { deferred: a }, Self::Namespace { deferred: b }) => a == b,
            _ => false,
        }
    }
}

/// The target of an export of a module namespace object.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ExportTarget<'a> {
    /// The binding that the module with key `module` stores under its export name `name`.
    Local { module: &'a str, name: &'a str },
    /// The namespace object of the module with key `module`, or its deferred namespace
    /// object when `deferred` is true.
    Namespace { module: &'a str, deferred: bool },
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
                import_name.name().unwrap_or(export_name),
            )?;
        }
        for (request, import_name) in &record.imports {
            let Some(import_name) = import_name.name() else {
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
            return Resolution::local(key, export_name);
        };
        let record = match record {
            ModuleLinkRecord::Synthetic(names) => {
                return match names.iter().find(|name| *name == export_name) {
                    Some(name) => Resolution::local(key, name),
                    None => Resolution::NotFound,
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
                return Resolution::Binding(
                    key,
                    BindingName::Local {
                        local,
                        export: name,
                    },
                );
            }
        }
        for (name, request, import_name) in &record.indirect_exports {
            if name == export_name {
                let Some(imported) = self.imported_module(key, request) else {
                    return Resolution::local(key, name);
                };
                return match import_name {
                    ImportName::Namespace => {
                        Resolution::Binding(imported, BindingName::Namespace { deferred: false })
                    }
                    ImportName::DeferredNamespace => {
                        Resolution::Binding(imported, BindingName::Namespace { deferred: true })
                    }
                    ImportName::Name(import_name) => {
                        self.resolve_export(imported, import_name, resolve_set)
                    }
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

    /// ECMA-262 GetExportedNames. `export_star_set` holds the modules whose star exports the
    /// current call already visits.
    fn exported_names<'a>(
        &'a self,
        key: &'a str,
        export_star_set: &mut Vec<&'a str>,
    ) -> Vec<&'a str> {
        let record = match self.records.get(key) {
            None => return Vec::new(),
            Some(ModuleLinkRecord::Synthetic(names)) => {
                return names.iter().map(String::as_str).collect();
            }
            Some(ModuleLinkRecord::Source(record)) => record,
        };
        if export_star_set.contains(&key) {
            // A circular `export *` request.
            return Vec::new();
        }
        export_star_set.push(key);
        let mut names: Vec<&str> = record
            .local_exports
            .iter()
            .map(|(name, _)| name.as_str())
            .chain(
                record
                    .indirect_exports
                    .iter()
                    .map(|(name, ..)| name.as_str()),
            )
            .collect();
        for request in &record.star_exports {
            let Some(imported) = self.imported_module(key, request) else {
                continue;
            };
            for name in self.exported_names(imported, export_star_set) {
                if name != "default" && !names.contains(&name) {
                    names.push(name);
                }
            }
        }
        names
    }

    /// Returns the exports of the namespace object of the module `key` (ECMA-262
    /// GetModuleNamespace steps 3.b-d): each export name that resolves to a binding, without
    /// the ambiguous names of `export *`, and the target of the name.
    pub(crate) fn namespace_exports<'a>(
        &'a self,
        key: &'a str,
    ) -> Vec<(&'a str, ExportTarget<'a>)> {
        let mut exports = Vec::new();
        for name in self.exported_names(key, &mut Vec::new()) {
            if let Resolution::Binding(module, binding) =
                self.resolve_export(key, name, &mut Vec::new())
            {
                let target = match binding {
                    BindingName::Local { export, .. } => ExportTarget::Local {
                        module,
                        name: export,
                    },
                    BindingName::Namespace { deferred } => {
                        ExportTarget::Namespace { module, deferred }
                    }
                };
                exports.push((name, target));
            }
        }
        exports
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
