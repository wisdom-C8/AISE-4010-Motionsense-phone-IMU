#!/usr/bin/env python3
"""Run the deployed model through any of three backends on the same windows and compare them.

    --trt     TensorRT engine           needs: tensorrt, numpy (GPU buffers via ctypes and libcuda.so, which the GPU driver provides)
    --onnx    ONNX Runtime on the CPU   needs: onnxruntime, numpy
    --torch   regular PyTorch model     needs: torch, numpy   (runs on the GPU if torch has CUDA, else the CPU)

Pick any combination; with no flag all three run. A backend you do not select is never imported, so
`python infer.py --trt` works in an environment that has neither torch nor onnxruntime.

Per backend it reports accuracy / macro-F1 on the bundled test windows (sample_windows.npz) and single-batch latency
(median / p95 / mean; the input is already on the device, so it is the model forward pass only). When more than one
backend runs, each is compared with the first one (order: torch, onnx, trt): prediction agreement, max logit
difference and speed-up.

    python infer.py --trt
    python infer.py --torch --trt --runs 500
"""
import argparse
import ctypes
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CLASSES = ["dws", "jog", "sit", "std", "ups", "wlk"]


def need(module, flag, hint):
    """Import `module` or exit with a message that names the flag it belongs to."""
    try:
        return __import__(module)
    except ImportError:
        sys.exit(f"--{flag} needs the '{module}' package ({hint}), which is not installed here. "
                 f"Install it (bash setup_env.sh --{flag}) or leave --{flag} out.")


# ------------------------------------------------------------------------------------------------- CUDA memory (ctypes)
class CudaRT:
    """Just enough GPU memory handling (malloc / copies / synchronize) to feed TensorRT without torch or pycuda.

    Uses the CUDA *driver* library (libcuda.so, present whenever the GPU driver is) and falls back to the CUDA
    *runtime* library (libcudart.so*) if the driver library cannot be loaded.
    """

    def __init__(self):
        self.mode = None
        lib = self._load(["libcuda.so.1", "libcuda.so"] + sorted(glob.glob("/usr/lib/*/libcuda.so*") + glob.glob("/usr/lib/*/nvidia/libcuda.so*")))
        if lib is not None:
            self._init_driver(lib)
            return
        pip_libs = [p for base in sys.path for p in sorted(glob.glob(os.path.join(base, "nvidia", "*", "lib", "libcudart.so*")))]
        lib = self._load(["libcudart.so", "libcudart.so.13", "libcudart.so.12", "libcudart.so.11.0"] + pip_libs
                         + sorted(glob.glob("/usr/local/cuda*/lib64/libcudart.so*") + glob.glob("/usr/local/cuda*/targets/*/lib/libcudart.so*")))
        if lib is None:
            sys.exit("Could not load the CUDA driver library (libcuda.so.1) or the runtime library (libcudart.so*). "
                     "Check `ldconfig -p | grep -E 'libcuda|cudart'` and that the NVIDIA driver is installed.")
        self._init_runtime(lib)

    @staticmethod
    def _load(candidates):
        for name in candidates:
            try:
                return ctypes.CDLL(name)
            except OSError:
                continue
        return None

    def _init_driver(self, lib):
        vp, sz, u64, ci = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_int
        spec = {"cuInit": [ctypes.c_uint], "cuDeviceGet": [ctypes.POINTER(ci), ci],
                "cuDevicePrimaryCtxRetain": [ctypes.POINTER(vp), ci], "cuCtxSetCurrent": [vp],
                "cuMemAlloc_v2": [ctypes.POINTER(u64), sz], "cuMemcpyHtoD_v2": [u64, vp, sz],
                "cuMemcpyDtoH_v2": [vp, u64, sz], "cuCtxSynchronize": []}
        for name, argtypes in spec.items():
            fn = getattr(lib, name)
            fn.argtypes, fn.restype = argtypes, ci
        self.lib, self.mode = lib, "driver"
        self._ck(lib.cuInit(0), "cuInit")
        dev, ctx = ci(), vp()
        self._ck(lib.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
        self._ck(lib.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev), "cuDevicePrimaryCtxRetain")   # the context TensorRT will use
        self._ck(lib.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")

    def _init_runtime(self, lib):
        vp, sz = ctypes.c_void_p, ctypes.c_size_t
        lib.cudaMalloc.argtypes = [ctypes.POINTER(vp), sz]
        lib.cudaMemcpy.argtypes = [vp, vp, sz, ctypes.c_int]
        lib.cudaDeviceSynchronize.argtypes = []
        for f in (lib.cudaMalloc, lib.cudaMemcpy, lib.cudaDeviceSynchronize):
            f.restype = ctypes.c_int
        self.lib, self.mode = lib, "runtime"

    @staticmethod
    def _ck(code, what):
        if code != 0:
            raise RuntimeError(f"{what} failed with CUDA error {code}")

    def malloc(self, nbytes):
        if self.mode == "driver":
            p = ctypes.c_uint64()
            self._ck(self.lib.cuMemAlloc_v2(ctypes.byref(p), nbytes), "cuMemAlloc")
        else:
            p = ctypes.c_void_p()
            self._ck(self.lib.cudaMalloc(ctypes.byref(p), nbytes), "cudaMalloc")
        return p.value

    def h2d(self, dst, arr):
        arr = np.ascontiguousarray(arr)
        if self.mode == "driver":
            self._ck(self.lib.cuMemcpyHtoD_v2(dst, arr.ctypes.data, arr.nbytes), "cuMemcpyHtoD")
        else:
            self._ck(self.lib.cudaMemcpy(dst, arr.ctypes.data, arr.nbytes, 1), "cudaMemcpy (host to device)")

    def d2h(self, arr, src):
        if self.mode == "driver":
            self._ck(self.lib.cuMemcpyDtoH_v2(arr.ctypes.data, src, arr.nbytes), "cuMemcpyDtoH")
        else:
            self._ck(self.lib.cudaMemcpy(arr.ctypes.data, src, arr.nbytes, 2), "cudaMemcpy (device to host)")

    def sync(self):
        if self.mode == "driver":
            self._ck(self.lib.cuCtxSynchronize(), "cuCtxSynchronize")
        else:
            self._ck(self.lib.cudaDeviceSynchronize(), "cudaDeviceSynchronize")


# ----------------------------------------------------------------------------------------------------------- backends
class TRTBackend:
    def __init__(self, engine_path):
        trt = need("tensorrt", "trt", "installed from apt on Jetson, from pypi.nvidia.com on x86")
        self.cuda = CudaRT()
        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f:
            engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
        if engine is None:
            sys.exit(f"Could not load {engine_path} - build it on this device with this TensorRT (python compile_trt.py)")
        self.engine, self.ctx = engine, engine.create_execution_context()
        names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
        self.in_name = next(n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
        self.out_name = next(n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT)

        shape = tuple(engine.get_tensor_shape(self.in_name))
        if min(shape) < 0:                                  # profile-based engine: use its (fixed) shape
            shape = tuple(engine.get_tensor_profile_shape(self.in_name, 0)[2])
            self.ctx.set_input_shape(self.in_name, shape)
        self.batch = shape[0]
        self.in_shape = shape
        self.out_shape = tuple(self.ctx.get_tensor_shape(self.out_name))
        self.d_in = self.cuda.malloc(int(np.prod(self.in_shape)) * 4)
        self.d_out = self.cuda.malloc(int(np.prod(self.out_shape)) * 4)
        self.ctx.set_tensor_address(self.in_name, self.d_in)
        self.ctx.set_tensor_address(self.out_name, self.d_out)
        self.name = "TensorRT"

    def _execute(self):
        if not self.ctx.execute_async_v3(0):                # stream 0 = default stream
            raise RuntimeError("TensorRT execute_async_v3 failed")
        self.cuda.sync()

    def __call__(self, x):
        self.cuda.h2d(self.d_in, x.astype(np.float32, copy=False))
        self._execute()
        out = np.empty(self.out_shape, dtype=np.float32)
        self.cuda.d2h(out, self.d_out)
        return out

    def bind(self, x):
        """Zero-argument callable that runs only the forward pass on an input already on the GPU."""
        self.cuda.h2d(self.d_in, x.astype(np.float32, copy=False))
        return self._execute


class ONNXBackend:
    def __init__(self, path, threads):
        ort = need("onnxruntime", "onnx", "pip install onnxruntime")
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name
        self.name = "ONNX Runtime (CPU)"

    def __call__(self, x):
        return self.sess.run(None, {self.in_name: x.astype(np.float32, copy=False)})[0]

    def bind(self, x):
        x = x.astype(np.float32, copy=False)
        return lambda: self.sess.run(None, {self.in_name: x})


class TorchBackend:
    def __init__(self, weights, device):
        self.torch = need("torch", "torch", "CUDA build on Jetson")
        torch = self.torch
        sys.path.insert(0, HERE)
        from model_def import load_checkpoint               # imports torch: only reached with --torch
        if device == "cuda" and not torch.cuda.is_available():
            sys.exit("--torch-device cuda was requested but this torch has no CUDA (torch.version.cuda = "
                     f"{torch.version.cuda}). Use --torch-device cpu or install a CUDA build.")
        self.dev = torch.device("cuda" if device in ("auto", "cuda") and torch.cuda.is_available() else "cpu")
        self.model = load_checkpoint(weights, self.dev)[0]
        self.name = f"PyTorch ({self.dev.type})"

    def __call__(self, x):
        with self.torch.no_grad():
            return self.model(self.torch.from_numpy(x).to(self.dev)).cpu().numpy()

    def bind(self, x):
        t = self.torch.from_numpy(x).to(self.dev)
        sync = self.torch.cuda.synchronize if self.dev.type == "cuda" else (lambda: None)

        def call():
            with self.torch.no_grad():
                self.model(t)
            sync()
        return call


# --------------------------------------------------------------------------------------------------------- measuring
def latency(call, warmup, runs):
    for _ in range(warmup):
        call()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        call()
        times.append(time.perf_counter() - t0)
    t = np.asarray(times) * 1e3
    return {"median_ms": float(np.median(t)), "p95_ms": float(np.percentile(t, 95)), "mean_ms": float(t.mean())}


def run_all(backend, X, batch):
    """Logits for every window in fixed-size batches (the last batch is padded by repeating its final window)."""
    out = []
    for i in range(0, len(X), batch):
        xb = X[i:i + batch]
        n = len(xb)
        if n < batch:
            xb = np.concatenate([xb, np.repeat(xb[-1:], batch - n, axis=0)])
        out.append(np.array(backend(xb))[:n])
    return np.concatenate(out)


def macro_f1(y, p):
    f1s = []
    for c in range(len(CLASSES)):
        tp = np.sum((p == c) & (y == c))
        prec = tp / max(np.sum(p == c), 1)
        rec = tp / max(np.sum(y == c), 1)
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return float(np.mean(f1s))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trt", action="store_true", help="run the TensorRT engine")
    ap.add_argument("--onnx", action="store_true", help="run the ONNX model with ONNX Runtime (CPU)")
    ap.add_argument("--torch", action="store_true", help="run the PyTorch model")
    ap.add_argument("--weights", default=os.path.join(HERE, "model_weights.pt"))
    ap.add_argument("--onnx-file", default=os.path.join(HERE, "model.onnx"))
    ap.add_argument("--engine", default=os.path.join(HERE, "model.engine"))
    ap.add_argument("--data", default=os.path.join(HERE, "sample_windows.npz"))
    ap.add_argument("--batch", type=int, default=1, help="batch size (with --trt it is the engine's fixed batch)")
    ap.add_argument("--n-windows", type=int, default=0, help="use only the first N windows (default: all)")
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--runs", type=int, default=300)
    ap.add_argument("--threads", type=int, default=0, help="ONNX Runtime CPU threads (default: its choice)")
    ap.add_argument("--torch-device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--json", default="", help="write the results to this JSON file")
    args = ap.parse_args()
    if not (args.trt or args.onnx or args.torch):
        args.trt = args.onnx = args.torch = True

    d = np.load(args.data)
    if "mu" not in d.files:
        sys.exit(f"{args.data} has no mu/sigma - re-run the notebook to regenerate sample_windows.npz")
    X_raw, y = d["X"], d["y"]
    if args.n_windows:
        X_raw, y = X_raw[:args.n_windows], y[:args.n_windows]
    X = ((X_raw - d["mu"]) / d["sigma"]).astype(np.float32)          # same standardisation as training

    backends = []                                                    # reference = first entry
    if args.torch:
        backends.append(TorchBackend(args.weights, args.torch_device))
    if args.onnx:
        backends.append(ONNXBackend(args.onnx_file, args.threads))
    if args.trt:
        backends.append(TRTBackend(args.engine))
    batch = next((b.batch for b in backends if isinstance(b, TRTBackend)), args.batch)
    print(f"{len(X)} windows {X.shape[1:]} | batch {batch} | backends: {', '.join(b.name for b in backends)}")

    rows, logits = {}, {}
    probe = X[np.arange(batch) % len(X)]
    for b in backends:
        logits[b.name] = run_all(b, X, batch)
        pred = logits[b.name].argmax(1)
        lat = latency(b.bind(probe), args.warmup, args.runs)
        rows[b.name] = {"accuracy": float((pred == y).mean()), "macro_F1": macro_f1(y, pred), **lat,
                        "windows_per_s": 1e3 * batch / lat["median_ms"]}

    ref = backends[0].name
    for name in rows:
        rows[name]["agreement_with_ref"] = float((logits[ref].argmax(1) == logits[name].argmax(1)).mean())
        rows[name]["max_logit_diff_vs_ref"] = float(np.abs(logits[ref] - logits[name]).max())
        rows[name]["speedup_vs_ref"] = rows[ref]["median_ms"] / rows[name]["median_ms"]

    w = max(len(n) for n in rows) + 1
    print(f"\n{'backend':{w}} {'acc':>7} {'macroF1':>8} {'median ms':>10} {'p95 ms':>8} {'mean ms':>8} {'windows/s':>10}")
    for name, r in rows.items():
        print(f"{name:{w}} {r['accuracy']:7.4f} {r['macro_F1']:8.4f} {r['median_ms']:10.3f} {r['p95_ms']:8.3f} "
              f"{r['mean_ms']:8.3f} {r['windows_per_s']:10.0f}")
    if len(rows) > 1:
        print(f"\nvs reference '{ref}':")
        for name, r in rows.items():
            if name != ref:
                print(f"  {name}: {100 * r['agreement_with_ref']:.2f}% identical predictions, "
                      f"max |logit diff| {r['max_logit_diff_vs_ref']:.2e}, speed-up {r['speedup_vs_ref']:.2f}x")
    print(f"\nlatency is per batch of {batch}, input already on the device (model forward pass only)")

    if args.json:
        with open(args.json, "w") as f:
            json.dump({"batch": batch, "reference": ref, "backends": rows}, f, indent=2)


if __name__ == "__main__":
    main()
