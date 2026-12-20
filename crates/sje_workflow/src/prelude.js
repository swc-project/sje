(emit) => {
  globalThis.call = (name, payload = null) => emit("call", name, payload);
  globalThis.sleep = (ms) => emit("sleep", "", ms);
  globalThis.waitForEvent = (name) => emit("event", name, null);
  globalThis.checkpoint = (name, value) => emit("checkpoint", name, value);
  globalThis.step = async (name, fn) => {
    const value = await fn();
    await checkpoint(name, value);
    return value;
  };
}
