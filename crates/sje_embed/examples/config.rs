//! Read a TypeScript configuration file without a separate JavaScript runtime.
use sje_embed::{Engine, Result};

fn main() -> Result<()> {
    let path = std::env::args().nth(1).unwrap_or_else(|| {
        concat!(env!("CARGO_MANIFEST_DIR"), "/examples/app.config.ts").to_owned()
    });
    let mut cx = Engine::new().context();
    let module = cx.import_module(&path)?;
    let config = cx.get(&module, "default")?;
    let port = cx.get(&config, "port")?;
    println!("{}", cx.read::<u32>(&port)?);
    Ok(())
}
