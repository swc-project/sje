# sje_workflow

Run a trusted JavaScript workflow in memory. The workflow exports an async
function as its default export. The host polls for requests, does the work,
and completes each request with a JSON value or error. The VM continues
from the suspended function without replay.

The workflow can use `call`, `sleep`, `waitForEvent`, and `checkpoint`.
The `step` helper waits for a checkpoint after the step succeeds.
A checkpoint only sends a request to the host. Keep the run alive in the
same process. The host cannot save the VM to disk yet.

Run the tests and the Rust usage example with `cargo test -p sje_workflow`.
