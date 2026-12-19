use sje_embed::{Engine, Result};

fn double(n: i32) -> i32 {
    n * 2
}

fn main() -> Result<()> {
    let mut cx = Engine::new().context();
    cx.register("double", double)?;
    let answer = cx.eval("double(21)")?;
    println!("{}", cx.read::<i32>(&answer)?);

    let mut total = 0;
    cx.register("accumulate", move |n: i32| {
        total += n;
        total
    })?;
    let run = cx.eval("n => accumulate(double(n))")?;
    let n = cx.value(7)?;
    for expected in [14, 28, 42] {
        cx.collect_garbage();
        let result = cx.call(&run, std::slice::from_ref(&n))?;
        assert_eq!(cx.read::<i32>(&result)?, expected);
    }
    Ok(())
}
