import argparse, time, numpy as np, tvm
from tvm.contrib.graph_executor import GraphModule

def bench_module(lib, dev, input_name, shape=(1,3,32,32), runs=200, warmup=20):
    mod = GraphModule(lib["default"](dev))
    x = np.random.randn(*shape).astype("float32")
    mod.set_input(input_name, x)
    for _ in range(warmup):
        mod.run()
    times = []
    for _ in range(runs):
        t0 = time.time()
        mod.run()
        dev.sync()
        times.append((time.time() - t0)*1000)
    return np.percentile(times, 50), np.percentile(times, 90)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default="results/cifar_resnet18_tvm.so")
    ap.add_argument("--target", default="cuda", choices=["cuda","llvm"])
    ap.add_argument("--input", default="data")
    ap.add_argument("--runs", type=int, default=200)
    args = ap.parse_args()

    dev = tvm.cuda() if args.target=="cuda" else tvm.cpu()
    lib = tvm.runtime.load_module(args.lib)
    p50, p90 = bench_module(lib, dev, args.input, runs=args.runs)
    print(f"Latency p50: {p50:.2f} ms | p90: {p90:.2f} ms")