//! Host policy for module names and contents.

use std::{collections::HashMap, fs, path::Path};

use sje_compiler::CompiledModule;
use sje_runtime::{Heap, JsError, JsResult};
use sje_value::JsValue;

/// Resolves module requests and supplies their contents synchronously.
///
/// Return a stable, canonical key for each module. The VM uses it as the cache
/// identity, compiler filename, and referrer for that module's dependencies.
/// A failed request propagates to the caller or rejects the dynamic import.
/// The VM never retries a custom loader's request on the filesystem.
pub trait ModuleLoader: Send + Sync {
    /// Resolve an entry or import. The referrer is absent for an entry or an
    /// anonymous script. A prepared entry only needs a key and is never loaded.
    fn resolve(&self, specifier: &str, referrer: Option<&str>) -> JsResult<String>;

    /// Resolve with access to keys already linked by the VM, including the
    /// prepared entry. The default preserves the host's resolution policy.
    fn resolve_with_cache(
        &self,
        specifier: &str,
        referrer: Option<&str>,
        _cached: &dyn Fn(&str) -> bool,
    ) -> JsResult<String> {
        self.resolve(specifier, referrer)
    }

    /// Supply a module on a cache miss. A failed link can cause a later retry.
    fn load(&self, key: &str) -> JsResult<ModuleSource>;

    /// Return the value of `import.meta.url` for a canonical key.
    fn import_meta_url(&self, key: &str) -> String {
        key.to_owned()
    }
}

/// Creates named exports on the current heap when the VM links a host module.
/// Use the name `default` for a default export.
pub type HostModule = fn(&mut Heap) -> JsResult<Vec<(String, JsValue)>>;

/// Contents returned by a [`ModuleLoader`].
#[derive(Clone)]
pub enum ModuleSource {
    /// Source passed to `sje_compiler::compile_module_source`, or parsed as
    /// JSON for an import with the JSON attribute.
    Source(String),
    /// JSON text whose parsed value becomes the default export.
    Json(String),
    /// Trusted ES module bytecode produced by the module compiler.
    Compiled(Box<CompiledModule>),
    /// Exports created in Rust, without compiling JavaScript.
    Host(HostModule),
}

const EXTENSIONS: [&str; 4] = ["", ".js", ".mjs", ".json"];

fn relative(specifier: &str) -> bool {
    specifier.starts_with("./") || specifier.starts_with("../")
}

fn text_source(key: &str, text: String) -> ModuleSource {
    if key.ends_with(".json") {
        ModuleSource::Json(text)
    } else {
        ModuleSource::Source(text)
    }
}

/// The default CLI loader. Relative imports try the exact path and then
/// `.js`, `.mjs`, and `.json`. Existing files use their canonical paths.
pub struct FileSystemLoader;

impl ModuleLoader for FileSystemLoader {
    fn resolve(&self, specifier: &str, referrer: Option<&str>) -> JsResult<String> {
        self.resolve_with_cache(specifier, referrer, &|_| false)
    }

    fn resolve_with_cache(
        &self,
        specifier: &str,
        referrer: Option<&str>,
        cached: &dyn Fn(&str) -> bool,
    ) -> JsResult<String> {
        if specifier.starts_with('<') {
            return Ok(specifier.to_owned());
        }
        if let Some(base) = referrer
            && let Some(parent) = Path::new(base).parent()
            && relative(specifier)
        {
            let joined = parent.join(specifier);
            let key = join_key(base, specifier);
            for ext in EXTENSIONS {
                let name = format!("{key}{ext}");
                if cached(&name) {
                    return Ok(name);
                }
                let mut candidate = joined.as_os_str().to_owned();
                candidate.push(ext);
                match fs::canonicalize(candidate) {
                    // A directory is not a module. Try the next extension.
                    Ok(path) if path.is_dir() => continue,
                    Ok(path) => return Ok(path.to_string_lossy().into_owned()),
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                    Err(e) => {
                        return Err(JsError::error(format!(
                            "Cannot resolve module '{specifier}': {e}"
                        )));
                    }
                }
            }
            // A prepared entry may have no file on disk.
            return Ok(key);
        }
        Ok(fs::canonicalize(specifier)
            .map(|path| path.to_string_lossy().into_owned())
            .unwrap_or_else(|_| specifier.to_owned()))
    }

    fn load(&self, key: &str) -> JsResult<ModuleSource> {
        let source = fs::read_to_string(key)
            .map_err(|e| JsError::error(format!("Cannot load module '{key}': {e}")))?;
        Ok(text_source(key, source))
    }

    fn import_meta_url(&self, key: &str) -> String {
        if key.starts_with('/') {
            format!("file://{key}")
        } else {
            key.to_owned()
        }
    }
}

/// A closed set of modules with slash-separated keys. Missing modules fail
/// without reading files. Register entries by their normalized names.
///
/// ```
/// use sje_compiler::compile_module_source;
/// use sje_runtime::Heap;
/// use sje_vm::{MemoryLoader, ModuleSource, Vm};
///
/// let mut modules = MemoryLoader::default();
/// modules.insert("app/math.js", ModuleSource::Source("export default 42".into()));
/// let entry = compile_module_source("import n from './math'; export default n", "app/main.js").unwrap();
/// let mut heap = Heap::new();
/// let mut vm = Vm::with_module_loader(entry, &mut heap, modules);
/// let ns = vm.run_module(&mut heap, "app/main.js").unwrap();
/// let key = heap.intern("default");
/// assert_eq!(heap.get_object_prop(ns, key).as_i32(), Some(42));
/// ```
#[derive(Default)]
pub struct MemoryLoader {
    modules: HashMap<String, ModuleSource>,
}

impl MemoryLoader {
    /// Register or replace the contents for a canonical key.
    pub fn insert(&mut self, key: impl Into<String>, source: ModuleSource) {
        let key = key.into();
        let source = match source {
            ModuleSource::Source(text) => text_source(&key, text),
            other => other,
        };
        self.modules.insert(key, source);
    }

    pub(crate) fn find(&self, specifier: &str, referrer: Option<&str>) -> Option<String> {
        if self.modules.is_empty() {
            return None;
        }
        self.find_with_cache(specifier, referrer, &|_| false)
    }

    fn find_with_cache(
        &self,
        specifier: &str,
        referrer: Option<&str>,
        cached: &dyn Fn(&str) -> bool,
    ) -> Option<String> {
        if self.modules.contains_key(specifier) {
            return Some(specifier.to_owned());
        }
        if !relative(specifier) {
            return None;
        }
        let joined = join_key(referrer.unwrap_or_default(), specifier);
        EXTENSIONS
            .into_iter()
            .map(|ext| format!("{joined}{ext}"))
            .find(|key| self.modules.contains_key(key) || cached(key))
    }

    pub(crate) fn get(&self, key: &str) -> Option<ModuleSource> {
        self.modules.get(key).cloned()
    }
}

impl ModuleLoader for MemoryLoader {
    fn resolve(&self, specifier: &str, referrer: Option<&str>) -> JsResult<String> {
        self.resolve_with_cache(specifier, referrer, &|_| false)
    }

    fn resolve_with_cache(
        &self,
        specifier: &str,
        referrer: Option<&str>,
        cached: &dyn Fn(&str) -> bool,
    ) -> JsResult<String> {
        if let Some(key) = self.find_with_cache(specifier, referrer, cached) {
            return Ok(key);
        }
        // A cycle can point back to a prepared entry absent from the map.
        Ok(if relative(specifier) {
            join_key(referrer.unwrap_or_default(), specifier)
        } else {
            specifier.to_owned()
        })
    }

    fn load(&self, key: &str) -> JsResult<ModuleSource> {
        self.get(key)
            .ok_or_else(|| JsError::error(format!("Unknown module '{key}'")))
    }
}

fn join_key(referrer: &str, specifier: &str) -> String {
    let base = referrer.rsplit_once('/').map_or("", |(dir, _)| dir);
    let absolute = referrer.starts_with('/');
    let mut parts = Vec::new();
    for part in base.split('/').chain(specifier.split('/')) {
        match part {
            "" | "." => {}
            ".." if parts.last().is_some_and(|p| *p != "..") => {
                parts.pop();
            }
            ".." if absolute => {}
            other => parts.push(other),
        }
    }
    let path = parts.join("/");
    if absolute { format!("/{path}") } else { path }
}
