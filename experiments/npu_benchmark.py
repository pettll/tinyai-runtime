"""Step 9 (experimental): do the project's small models gain from an NPU?

Proposed by the user on 2026-12-28. Runs on an Apple silicon Mac only: the
Neural Engine is reached through Core ML. Start it with
`scripts/run_npu_test.sh`, which asks once for the sudo password that
`powermetrics` needs for the energy readings.

Models:
  trained  the Step 8 byte network (24 bytes of context, embedding 16, two
           hidden layers of 512 with GELU, softmax over 256), retrained with
           seed 1 and learning rate 0.003 in the cloud and saved as
           results/npu/byte-seed1.npz, with its test score.
  wide2k   the same shape with hidden layers of 2,048, random weights
  wide8k   hidden layers of 8,192, random weights
The wide ones are only for timing: they show at what size the Neural Engine
starts to pay. The reader is not tested: its lookups and Viterbi pass are not
the dense matrix work an NPU runs.

Settings: Core ML compute units CPU_ONLY, CPU_AND_GPU, CPU_AND_NE and ALL;
float16 and float32; batches of 1, 64 and 4,096 windows, one model built for
each batch size (static shapes). Baseline: the same weights in numpy on the
CPU, float32. Where each operation was planned to run is read from the Core ML
compute plan, because Core ML moves work to the CPU without saying so.

Measures per setting: load time and first call; warm latency, median and 95th
percentile (1,000 calls for batches of 1 and 64, 100 for 4,096); windows
scored per second (= bytes per second, one window per byte); average CPU, GPU
and Neural Engine power from `powermetrics` during a timed loop of about 10 s,
minus the same reading at rest, giving millijoules per thousand bytes; peak
memory. For the trained model, test bits per byte on the Step 8 test slice
(799,998 bytes from offset 8,200,000 of enwik8, sent as
results/npu/test-slice.bin with its SHA-256) for every compute unit and
precision, at batch 4,096.

Fixed before any run on the Mac:

  Predictions: one window at a time, the Neural Engine is no faster than the
  CPU; at 4,096 it is faster and uses less energy; float16 changes test bits
  per byte by less than 0.01.
  Rule: the runtime gets an NPU path only if, for the trained network, some
  batch size gives at least twice the bytes per second, or at most half the
  energy per byte, of the best CPU setting (numpy or Core ML CPU_ONLY), with
  test bits per byte within 0.01 of the float32 CPU score. Otherwise NPUs
  stay out of scope.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import resource
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "npu"
WEIGHTS = OUT / "byte-seed1.npz"
SLICE = OUT / "test-slice.bin"
SLICE_SHA256 = "53f170a2b6b02663b7df31a402c02d6e6eb3825d57159b0bb286ee93b6c86800"
CONTEXT = 24
EMBED = 16
VOCAB = 256
BATCHES = (1, 64, 4096)
UNITS = ("CPU_ONLY", "CPU_AND_GPU", "CPU_AND_NE", "ALL")
PRECISIONS = ("float16", "float32")
SEED = 20261228
POWER_SECONDS = 10.0


def weights(model: str) -> dict[str, np.ndarray]:
    if model == "trained":
        z = np.load(WEIGHTS)
        return {k: z[k].astype(np.float32) for k in z.files}
    hidden = {"wide2k": 2048, "wide8k": 8192}[model]
    rng = np.random.default_rng(SEED)
    width = CONTEXT * EMBED
    f = lambda *s: rng.standard_normal(s).astype(np.float32)  # noqa: E731
    return {"emb": f(VOCAB, EMBED) * 0.1,
            "w1": f(width, hidden) / math.sqrt(width), "b1": np.zeros(hidden, np.float32),
            "w2": f(hidden, hidden) / math.sqrt(hidden), "b2": np.zeros(hidden, np.float32),
            "w3": f(hidden, VOCAB) / math.sqrt(hidden), "b3": np.zeros(VOCAB, np.float32)}


def gelu(x: np.ndarray) -> np.ndarray:
    """The tanh form, as jax.nn.gelu uses by default."""
    return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))


def numpy_forward(p: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    h = p["emb"][x].reshape(x.shape[0], -1)
    h = gelu(h @ p["w1"] + p["b1"])
    h = gelu(h @ p["w2"] + p["b2"])
    z = h @ p["w3"] + p["b3"]
    z = np.exp(z - z.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def build_coreml(p: dict[str, np.ndarray], batch: int, precision: str, units: str):
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    @mb.program(input_specs=[mb.TensorSpec(shape=(batch, CONTEXT), dtype=types.int32)],
                opset_version=ct.target.macOS14)
    def prog(x):
        h = mb.gather(x=p["emb"], indices=x, axis=0, validate_indices=False)
        h = mb.reshape(x=h, shape=[batch, CONTEXT * EMBED])
        h = mb.gelu(x=mb.linear(x=h, weight=p["w1"].T.copy(), bias=p["b1"]), mode="TANH_APPROXIMATION")
        h = mb.gelu(x=mb.linear(x=h, weight=p["w2"].T.copy(), bias=p["b2"]), mode="TANH_APPROXIMATION")
        z = mb.linear(x=h, weight=p["w3"].T.copy(), bias=p["b3"])
        return mb.softmax(x=z, axis=-1, name="probs")

    return ct.convert(prog, convert_to="mlprogram",
                      compute_precision=getattr(ct.precision, precision.upper()),
                      compute_units=getattr(ct.ComputeUnit, units),
                      minimum_deployment_target=ct.target.macOS14)


def compute_plan(mlmodel, units: str) -> dict[str, int]:
    """Count operations by the device Core ML plans to run them on."""
    try:
        import coremltools as ct
        from coremltools.models.compute_plan import MLComputePlan
        plan = MLComputePlan.load_from_path(path=mlmodel.get_compiled_model_path(),
                                            compute_units=getattr(ct.ComputeUnit, units))
        counts: dict[str, int] = {}
        program = plan.model_structure.program
        for function in program.functions.values():
            for op in function.block.operations:
                usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
                if usage is None:
                    continue
                name = type(usage.preferred_compute_device).__name__
                counts[name] = counts.get(name, 0) + 1
        return counts
    except Exception as error:  # the plan is a check, not a result
        return {"unknown": 0, "error": repr(error)[:200]}


class Power:
    """Average CPU, GPU and Neural Engine power (mW) from powermetrics."""

    def __init__(self, seconds: float) -> None:
        self.n = max(1, int(seconds / 0.25))
        self.proc = subprocess.Popen(
            ["sudo", "-n", "powermetrics", "-i", "250", "-n", str(self.n),
             "--samplers", "cpu_power,gpu_power,ane_power"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    def result(self) -> dict[str, float] | None:
        out, err = self.proc.communicate()
        if self.proc.returncode:
            return None
        values: dict[str, list[float]] = {"cpu": [], "gpu": [], "ane": []}
        for key, label in (("cpu", "CPU Power"), ("gpu", "GPU Power"), ("ane", "ANE Power")):
            values[key] = [float(v) for v in re.findall(label + r": (\d+(?:\.\d+)?) mW", out)]
        return {k: statistics.mean(v) if v else 0.0 for k, v in values.items()}


def timed(call, x: np.ndarray, batch: int) -> dict:
    n = 100 if batch >= 4096 else 1000
    t = time.perf_counter()
    call(x)
    first = time.perf_counter() - t
    times = []
    for _ in range(n):
        t = time.perf_counter()
        call(x)
        times.append(time.perf_counter() - t)
    times.sort()
    median = times[len(times) // 2]
    # power over a loop of about POWER_SECONDS
    reps = max(1, int(POWER_SECONDS / max(median, 1e-6)))
    power = Power(POWER_SECONDS)
    t = time.perf_counter()
    done = 0
    while done < reps or time.perf_counter() - t < POWER_SECONDS:
        call(x)
        done += 1
    loop = time.perf_counter() - t
    watts = power.result()
    return {"first_call_s": first, "median_ms": median * 1e3,
            "p95_ms": times[int(0.95 * (len(times) - 1))] * 1e3,
            "bytes_per_s": batch / median, "power_mw": watts,
            "power_loop_bytes_per_s": done * batch / loop}


def score(predict, data: bytes, batch: int) -> float:
    """Test bits per byte, scored on the same bytes as Step 8."""
    stream = np.frombuffer(data, dtype=np.uint8)
    targets = np.arange(CONTEXT, len(stream))
    total = 0.0
    for i in range(0, len(targets), batch):
        t = targets[i:i + batch]
        pad = batch - len(t)
        tt = np.concatenate([t, np.full(pad, t[-1])]) if pad else t
        x = stream[tt[:, None] + np.arange(-CONTEXT, 0)[None, :]].astype(np.int32)
        probs = predict(x)[: len(t)]
        total += float(-np.log2(np.maximum(probs[np.arange(len(t)), stream[t]], 1e-30)).sum())
    return total / len(targets)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="a few settings, to check the script")
    args = ap.parse_args()
    if platform.system() != "Darwin":
        raise SystemExit("step 9 runs on an Apple silicon Mac (Core ML)")
    import coremltools as ct
    data = SLICE.read_bytes()
    if hashlib.sha256(data).hexdigest() != SLICE_SHA256:
        raise SystemExit("test-slice.bin does not match its SHA-256")
    expected = json.loads((OUT / "byte-seed1.json").read_text())["test_bits_per_byte"]
    rng = np.random.default_rng(SEED)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = OUT / f"npu_benchmark-{stamp}.json"
    record: dict = {"step": "9", "started": stamp, "quick": args.quick,
                    "machine": {"platform": platform.platform(), "machine": platform.machine(),
                                "python": sys.version.split()[0], "numpy": np.__version__,
                                "coremltools": ct.__version__,
                                "chip": subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                                       capture_output=True, text=True).stdout.strip()},
                    "commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                             capture_output=True, text=True).stdout.strip(),
                    "cloud_test_bits_per_byte": expected, "runs": []}

    def save() -> None:
        record["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        out.write_text(json.dumps(record, indent=2))

    rest = Power(POWER_SECONDS)
    time.sleep(POWER_SECONDS)
    record["power_at_rest_mw"] = rest.result()
    print("at rest:", record["power_at_rest_mw"], flush=True)

    models = ("trained",) if args.quick else ("trained", "wide2k", "wide8k")
    batches = (1, 4096) if args.quick else BATCHES
    units = ("CPU_ONLY", "CPU_AND_NE") if args.quick else UNITS
    for model in models:
        p = weights(model)
        if model == "trained":
            s = score(lambda x: numpy_forward(p, x), data, 4096)
            record["numpy_test_bits_per_byte"] = s
            print(f"numpy trained: {s:.4f} bits per byte (cloud {expected:.4f})", flush=True)
        for batch in batches:
            x = rng.integers(0, VOCAB, size=(batch, CONTEXT)).astype(np.int32)
            run = {"model": model, "runner": "numpy", "precision": "float32", "batch": batch}
            run.update(timed(lambda v: numpy_forward(p, v), x, batch))
            record["runs"].append(run)
            print(run, flush=True)
            save()
            for precision in PRECISIONS:
                for unit in units:
                    run = {"model": model, "runner": "coreml", "units": unit,
                           "precision": precision, "batch": batch}
                    try:
                        t = time.perf_counter()
                        ml = build_coreml(p, batch, precision, unit)
                        run["load_s"] = time.perf_counter() - t
                        run["plan"] = compute_plan(ml, unit)
                        call = lambda v, ml=ml: ml.predict({"x": v})["probs"]  # noqa: E731
                        run.update(timed(call, x, batch))
                        if model == "trained" and batch == 4096:
                            run["test_bits_per_byte"] = score(call, data, batch)
                    except Exception as error:
                        run["error"] = repr(error)[:300]
                    record["runs"].append(run)
                    print(run, flush=True)
                    save()
    record["finished"] = datetime.now(timezone.utc).isoformat()
    save()
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
