import argparse, os, sys, glob, csv, time
import numpy as np
from PIL import Image

import tvm
from tvm import runtime
from tvm.contrib.graph_executor import GraphModule

# ===== CIFAR-10 labels =====
CIFAR10_LABELS = [
    "airplane","automobile","bird","cat","deer",
    "dog","frog","horse","ship","truck"
]

# ===== preprocessing (match training) =====
_MEAN = np.array([0.4914, 0.4822, 0.4465], dtype="float32").reshape(3,1,1)
_STD  = np.array([0.2470, 0.2435, 0.2616], dtype="float32").reshape(3,1,1)

def preprocess_cifar10(path):
    """Load an image -> (1,3,32,32) float32 normalized (NCHW)."""
    img = Image.open(path).convert("RGB").resize((32, 32))
    arr = np.array(img, dtype="float32") / 255.0         # HWC in [0,1]
    arr = (arr.transpose(2,0,1) - _MEAN) / _STD          # NCHW normalize
    return arr[np.newaxis, ...]                          # add batch dim

def collect_images(args):
    paths = []
    # explicit files
    if args.img:
        for p in args.img:
            paths.extend(glob.glob(p))
    # directory
    if args.dir:
        exts = tuple(e.lower() for e in args.exts)
        for root, _, files in os.walk(args.dir):
            for f in files:
                if f.lower().endswith(exts):
                    paths.append(os.path.join(root, f))
    # sanity
    paths = sorted({p for p in paths if os.path.isfile(p)})
    if not paths:
        raise SystemExit("No images found. Use --img pattern(s) and/or --dir.")
    return paths

def load_module(lib_path, target, device_id=0):
    lib = runtime.load_module(lib_path)
    dev = tvm.cuda(device_id) if target.startswith("cuda") else tvm.cpu()
    return GraphModule(lib["default"](dev)), dev

def softmax(x):
    x = x - np.max(x, axis=1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=1, keepdims=True)

def infer_one(rt, input_name, img_path, topk):
    x = preprocess_cifar10(img_path).astype("float32")
    rt.set_input(input_name, x)
    t0 = time.time()
    rt.run()
    dt = (time.time() - t0) * 1000.0  # ms
    logits = rt.get_output(0).numpy()  # (1,10)
    probs = softmax(logits)[0]
    idxs = np.argsort(-probs)[:topk]
    top = [(int(i), float(probs[i]), CIFAR10_LABELS[int(i)]) for i in idxs]
    return dt, top

def main():
    ap = argparse.ArgumentParser(description="TVM CIFAR-10 inference (single or multiple images)")
    ap.add_argument("--lib", required=True, help="Path to TVM .so (e.g., results/cifar_resnet18_tuned.so)")
    ap.add_argument("--target", default="cuda", choices=["cuda","llvm"], help="Inference target")
    ap.add_argument("--input-name", default="data", help="Relay input tensor name (default: data)")
    ap.add_argument("--img", nargs="*", help="One or more image paths or glob patterns (e.g. img.jpg or 'imgs/.png')")
    ap.add_argument("--dir", help="Directory to scan for images (recursive)")
    ap.add_argument("--exts", nargs="*", default=[".jpg",".jpeg",".png",".bmp",".webp"], help="Extensions for --dir")
    ap.add_argument("--topk", type=int, default=5, help="Top-K predictions to show")
    ap.add_argument("--save-csv", default=None, help="Save results to this CSV path")
    args = ap.parse_args()

    # Load images
    imgs = collect_images(args)
    print(f"Found {len(imgs)} image(s).")

    # Load TVM module/device
    rt, dev = load_module(args.lib, args.target)
    # Ensure arch is correct on CUDA builds if needed:
    # export TVM_CUDA_TARGET_ARCH=sm_86  (already set in your env)

    # Optional CSV
    writer = None
    if args.save_csv:
        os.makedirs(os.path.dirname(args.save_csv) or ".", exist_ok=True)
        f = open(args.save_csv, "w", newline="")
        writer = csv.writer(f)
        writer.writerow(["image","latency_ms"] + [f"top{i}_id" for i in range(1, args.topk+1)]
                        + [f"top{i}_label" for i in range(1, args.topk+1)]
                        + [f"top{i}_prob" for i in range(1, args.topk+1)])

    # Run
    total_ms = 0.0
    for p in imgs:
        try:
            dt, top = infer_one(rt, args.input_name, p, args.topk)
        except Exception as e:
            print(f"[ERROR] {p}: {e}", file=sys.stderr)
            continue

        total_ms += dt
        print(f"\n{p}")
        print(f"  latency: {dt:.2f} ms")
        for i, (cls_id, prob, label) in enumerate(top, 1):
            print(f"  {i}. {label:10s} (id={cls_id})  prob={prob:.4f}")

        if writer:
            row = [p, f"{dt:.2f}"]
            row += [t[0] for t in top] + [t[2] for t in top] + [f"{t[1]:.6f}" for t in top]
            writer.writerow(row)

    if writer:
        f.close()
        print(f"\nSaved CSV -> {args.save_csv}")

    avg = total_ms / max(1, len(imgs))
    print(f"\nProcessed {len(imgs)} image(s). Avg latency: {avg:.2f} ms")

if __name__ == "__main__":
    main()