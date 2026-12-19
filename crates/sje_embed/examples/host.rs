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
    cx.register_async("doubleAsync", |n: i32| async move { double(n) })?;
    let promise = cx.eval("doubleAsync(20).then(n => n + 2)")?;
    // This future is ready on its first poll. Use a local executor for I/O.
    let mut task = std::task::Context::from_waker(std::task::Waker::noop());
    let answer = {
        let wait = std::pin::pin!(cx.await_promise(&promise));
        let std::task::Poll::Ready(result) = wait.poll(&mut task) else {
            panic!("expected an immediately ready future")
        };
        result?
    };
    assert_eq!(cx.read::<i32>(&answer)?, 42);
    Ok(())
}
