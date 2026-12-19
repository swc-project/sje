#!/usr/bin/env python3
"""Compares SJE with other JavaScript engines.

Measures the binary size, the startup time, the peak memory, and the run time
of the fixtures for each engine, and writes a Markdown report. See README.md.
"""

import argparse
import json
import math
import os
import platform
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIXTURES = HERE / "fixtures"
BENCHMARKS = ["fib", "loops", "objects", "strings", "arrays", "json"]
BASELINE = "sje"


class Engine:
    """An engine configuration: how to prepare and run a script."""

    def __init__(self, key, label, version, files, prepare):
        self.key = key
        self.label = label
        self.version = version
        # The files that the engine needs to run a script, for the size.
        self.files = files
        # prepare(script, workdir) returns the command that runs `script`.
        self.prepare = prepare


def engines_from_args(args):
    engines = []
    sje = args.sje
    if sje:
        version = args.sje_version or sje_revision()

        def sje_sjec(script, workdir):
            out = workdir / (script.stem + ".sjec")
            check_call([sje, "compile", str(script), "-o", str(out)])
            return [sje, "run", str(out)]

        def sje_aot(script, workdir):
            out = workdir / (script.stem + "-aot")
            check_call([sje, "build", str(script), "-o", str(out)])
            return [str(out)]

        engines += [
            Engine("sje", "SJE (VM)", version, [sje], lambda s, w: [sje, "run", str(s)]),
            Engine("sje-sjec", "SJE (VM, .sjec)", version, [sje], sje_sjec),
            # The size of the AOT engine is the size of the executable that
            # `sje build` makes from an empty script.
            Engine("sje-aot", "SJE (AOT)", version, None, sje_aot),
        ]

    config = {}
    if args.engines:
        config = json.loads(Path(args.engines).read_text())
    if "quickjs-ng" in config:
        c = config["quickjs-ng"]
        engines.append(
            Engine("quickjs-ng", "QuickJS-ng", c["version"], [c["qjs"]], lambda s, w, q=c["qjs"]: [q, str(s)])
        )
    if "hermes" in config:
        c = config["hermes"]

        def hermes_hbc(script, workdir, c=c):
            out = workdir / (script.stem + ".hbc")
            check_call([c["hermesc"], "-O", "-emit-binary", "-out", str(out), str(script)])
            return [c["hvm"], str(out)]

        engines += [
            Engine("hermes", "Hermes", c["version"], [c["hermes"]], lambda s, w, h=c["hermes"]: [h, str(s)]),
            Engine("hermes-hbc", "Hermes (.hbc)", c["version"], [c["hvm"]], hermes_hbc),
        ]
    if "boa" in config:
        c = config["boa"]
        engines.append(Engine("boa", "Boa", c["version"], [c["boa"]], lambda s, w, b=c["boa"]: [b, str(s)]))
    if "v8" in config:
        c = config["v8"]
        engines.append(
            Engine(
                "v8-jitless",
                "V8 (`--jitless`)",
                c["version"],
                [c["d8"], *c.get("files", [])],
                lambda s, w, d=c["d8"]: [d, "--jitless", str(s)],
            )
        )
    if args.only:
        engines = [e for e in engines if e.key in args.only]
    return engines


def sje_revision():
    try:
        out = subprocess.run(
            ["git", "-C", str(HERE), "rev-parse", "--short=12", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "local"


def check_call(argv):
    result = subprocess.run(argv, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"`{' '.join(argv)}` failed: {result.stderr.strip()}")


def stripped_size(path, workdir):
    """Returns the size of `path` without symbols, for ELF files."""
    path = Path(path)
    strip = shutil.which("strip")
    with open(path, "rb") as f:
        is_elf = f.read(4) == b"\x7fELF"
    if not (strip and is_elf):
        return path.stat().st_size
    out = Path(workdir) / ("stripped-" + path.name)
    subprocess.run([strip, "-o", str(out), str(path)], check=True, capture_output=True)
    size = out.stat().st_size
    out.unlink()
    return size


# GNU time reports the peak resident memory of the command that it runs. The
# script does not use the resource usage of its own child processes: Python
# starts them with vfork, so their peak memory includes the memory of Python.
GNU_TIME = "/usr/bin/time"


class Sample:
    def __init__(self, status, wall_ms=None, rss_kib=None, stdout=""):
        self.status = status
        self.wall_ms = wall_ms
        self.rss_kib = rss_kib
        self.stdout = stdout


def run_once(argv, timeout, memory=False):
    """Runs `argv` and returns its wall time and its output. With `memory`,
    the command runs under GNU time, and the sample has its peak memory."""
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err, tempfile.NamedTemporaryFile() as rss:
        if memory:
            argv = [GNU_TIME, "--format=%M", "--output=" + rss.name, *argv]
        start = time.perf_counter()
        proc = subprocess.Popen(
            argv, stdin=subprocess.DEVNULL, stdout=out, stderr=err, start_new_session=True
        )
        # `wait` with a time limit polls with growing delays, which rounds
        # the wall time. Kill the process from a timer instead.
        timer = threading.Timer(timeout, os.killpg, (proc.pid, signal.SIGKILL))
        timer.start()
        proc.wait()
        wall_ms = (time.perf_counter() - start) * 1000
        timer.cancel()
        if wall_ms >= timeout * 1000:
            return Sample("timeout")
        if proc.returncode != 0:
            err.seek(0)
            message = [l for l in err.read().decode(errors="replace").splitlines() if l.strip()]
            return Sample("error: " + (message[-1].strip() if message else f"exit {proc.returncode}"))
        out.seek(0)
        stdout = out.read().decode(errors="replace").strip()
        rss_kib = int(Path(rss.name).read_text().split()[-1]) if memory else None
        return Sample("ok", wall_ms, rss_kib, stdout)


class Measurement:
    def __init__(self, status, samples=(), rss_kib=None):
        self.status = status
        self.wall_ms = [s.wall_ms for s in samples]
        self.rss_kib = rss_kib
        self.stdout = samples[0].stdout if samples else ""

    @property
    def ok(self):
        return self.status == "ok"

    def median_ms(self):
        return statistics.median(self.wall_ms)

    def rss_mib(self):
        return self.rss_kib / 1024 if self.rss_kib is not None else None


def measure(argv, runs, warmups, timeout):
    """Runs `argv` `warmups` times, and then `runs` times for the wall time.
    The first warmup run measures the peak memory."""
    rss_kib = None
    for i in range(warmups):
        sample = run_once(argv, timeout, memory=i == 0 and os.access(GNU_TIME, os.X_OK))
        if sample.status != "ok":
            return Measurement(sample.status)
        rss_kib = rss_kib or sample.rss_kib
    samples = []
    for _ in range(runs):
        sample = run_once(argv, timeout)
        if sample.status != "ok":
            return Measurement(sample.status)
        samples.append(sample)
    return Measurement("ok", samples, rss_kib)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sje", help="the `sje` binary; `sje_aot_launcher` must be next to it")
    parser.add_argument("--sje-version", help="the version label of SJE (default: the git commit)")
    parser.add_argument("--engines", help="the engines.json file of install-engines.sh")
    parser.add_argument("--only", nargs="+", help="measure only these engine keys")
    parser.add_argument("--benchmarks", nargs="+", default=BENCHMARKS, choices=BENCHMARKS)
    parser.add_argument("--runs", type=int, default=5, help="measured runs of each benchmark")
    parser.add_argument("--startup-runs", type=int, default=20, help="measured runs of the empty script")
    parser.add_argument("--timeout", type=float, default=120, help="time limit of one run, in seconds")
    parser.add_argument("--summary", help="write the Markdown report to this file")
    parser.add_argument("--json", help="write the measurements to this JSON file")
    args = parser.parse_args()

    engines = engines_from_args(args)
    if not engines:
        parser.error("no engines: pass --sje or --engines")

    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        sizes = {}
        startup = {}
        results = {name: {} for name in args.benchmarks}
        for engine in engines:
            print(f"Measuring {engine.label}", file=sys.stderr)
            empty_argv = engine.prepare(FIXTURES / "empty.js", workdir)
            files = engine.files if engine.files is not None else [empty_argv[0]]
            sizes[engine.key] = sum(stripped_size(f, workdir) for f in files)
            startup[engine.key] = measure(empty_argv, args.startup_runs, 3, args.timeout)
            for name in args.benchmarks:
                try:
                    argv = engine.prepare(FIXTURES / f"{name}.js", workdir)
                except RuntimeError as e:
                    results[name][engine.key] = Measurement(f"error: {e}")
                    continue
                results[name][engine.key] = measure(argv, args.runs, 1, args.timeout)
                print(f"  {name}: {results[name][engine.key].status}", file=sys.stderr)

    check_outputs(results)
    report = render(engines, sizes, startup, results, args)
    print(report)
    if args.summary:
        Path(args.summary).write_text(report)
    if args.json:
        Path(args.json).write_text(json.dumps(to_json(engines, sizes, startup, results), indent=2) + "\n")


def check_outputs(results):
    """Marks a result as wrong when its output differs from the output of
    most engines."""
    for by_engine in results.values():
        outputs = [m.stdout for m in by_engine.values() if m.ok]
        if not outputs:
            continue
        expected = max(set(outputs), key=outputs.count)
        for m in by_engine.values():
            if m.ok and m.stdout != expected:
                m.status = f"wrong output: {m.stdout[:60]}"


def fmt_ms(ms):
    return f"{ms:.2f} ms" if ms < 10 else f"{ms:.1f} ms" if ms < 100 else f"{ms:.0f} ms"


def fmt_mib(mib):
    return f"{mib:.1f} MiB"


def fmt_status(m):
    return "timeout" if m.status == "timeout" else "error" if m.status.startswith("error") else "wrong output"


def ms_cell(m):
    return (m.median_ms(), fmt_ms(m.median_ms())) if m.ok else (None, fmt_status(m))


def mib_cell(m):
    if not m.ok:
        return (None, fmt_status(m))
    if m.rss_mib() is None:
        return (None, "n/a")
    return (m.rss_mib(), fmt_mib(m.rss_mib()))


def bold_min(values):
    """Formats the cells of one row and makes the smallest value bold."""
    numbers = [v for v, _ in values if v is not None]
    best = min(numbers) if numbers else None
    return [f"**{text}**" if v is not None and v == best else text for v, text in values]


def render(engines, sizes, startup, results, args):
    lines = ["## Engine comparison", ""]
    cpu = cpu_model()
    lines.append(
        f"{platform.system()} {platform.machine()}{', ' + cpu if cpu else ''}. "
        f"Each value is the median of {args.runs} runs ({args.startup_runs} runs for startup). "
        "Run time and memory are of the whole process, including startup. "
        "Memory is the peak resident memory of one run. "
        "Bold values are the best of their row."
    )
    lines += ["", "### Size and startup", ""]
    lines.append("| Engine | Version | Binary size | Startup time | Startup memory |")
    lines.append("| --- | --- | ---: | ---: | ---: |")
    size_cells = bold_min([(sizes[e.key], fmt_mib(sizes[e.key] / 1024 / 1024)) for e in engines])
    time_cells = bold_min([ms_cell(m) for m in (startup[e.key] for e in engines)])
    rss_cells = bold_min([mib_cell(m) for m in (startup[e.key] for e in engines)])
    for i, engine in enumerate(engines):
        lines.append(f"| {engine.label} | `{engine.version}` | {size_cells[i]} | {time_cells[i]} | {rss_cells[i]} |")

    header = "| Benchmark | " + " | ".join(e.label for e in engines) + " |"
    align = "| --- |" + " ---: |" * len(engines)
    for title, cell in [("Run time", ms_cell), ("Peak memory", mib_cell)]:
        lines += ["", f"### {title}", "", header, align]
        for name, by_engine in results.items():
            cells = bold_min([cell(by_engine[e.key]) for e in engines])
            lines.append(f"| `{name}` | " + " | ".join(cells) + " |")
        if title == "Run time" and any(e.key == BASELINE for e in engines):
            lines.append("| Geometric mean, relative to SJE (VM) | " + " | ".join(relative(results, e.key) for e in engines) + " |")

    failures = [
        f"- {e.label}, `{name}`: {by_engine[e.key].status}"
        for name, by_engine in results.items()
        for e in engines
        if not by_engine[e.key].ok
    ]
    if failures:
        lines += ["", "### Failures", "", *failures]
    return "\n".join(lines) + "\n"


def relative(results, key):
    ratios = [
        by_engine[key].median_ms() / by_engine[BASELINE].median_ms()
        for by_engine in results.values()
        if by_engine[key].ok and by_engine[BASELINE].ok
    ]
    if not ratios or len(ratios) < len(results):
        return "—"
    return f"{math.exp(sum(math.log(r) for r in ratios) / len(ratios)):.2f}×"


def cpu_model():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return ""


def to_json(engines, sizes, startup, results):
    def measurement(m):
        return {"status": m.status, "wall_ms": m.wall_ms, "peak_rss_kib": m.rss_kib}

    return {
        "machine": {"system": platform.system(), "arch": platform.machine(), "cpu": cpu_model()},
        "engines": {e.key: {"label": e.label, "version": e.version, "size_bytes": sizes[e.key]} for e in engines},
        "startup": {key: measurement(m) for key, m in startup.items()},
        "benchmarks": {name: {key: measurement(m) for key, m in by.items()} for name, by in results.items()},
    }


if __name__ == "__main__":
    main()
