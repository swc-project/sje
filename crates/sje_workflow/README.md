# sje_workflow

Run a trusted JavaScript workflow in memory. The workflow exports an async
function as its default export. The host polls for requests, does the work,
and completes each request with a JSON value or error. The VM continues
from the suspended function without replay.

The workflow can use `call`, `sleep`, `waitForEvent`, and `checkpoint`.
The `step` helper waits for a checkpoint after the step succeeds.
A checkpoint only sends a request to the host. Keep the run alive in the
same process. The host cannot save the VM to disk yet.

Use `Workflow::start_with_limits` to set execution budgets, or to cancel a run
from another thread, for example after a timeout. A stopped run reports
`Error::Terminated` with the reason. The limits are cooperative and do not
make untrusted code safe to run.

Run the tests and the Rust usage example with `cargo test -p sje_workflow`.
