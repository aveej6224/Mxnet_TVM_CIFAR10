
# MXNet → ONNX → TVM (CUDA) on CIFAR‑10

End‑to‑end project you can show in interviews: train a ResNet‑18 on CIFAR‑10 with **MXNet**, export to **ONNX**, compile and **tune** with **Apache TVM** for **RTX A2000 (GA106, `sm_86`)**, and run a neat inference CLI (single or multiple images) with CSV export.

---

##  Highlights

- **Accuracy:** 78.58% top‑1 on CIFAR‑10 (15 epochs, CPU training)
- **Deployment:** MXNet → ONNX → TVM (CUDA `sm_86`)
- **Performance:**  
  - **Baseline (untuned):** p50 **2.63 ms**, p90 **2.63 ms**  
  - **Tuned (AutoScheduler):** p50 **0.90 ms**, p90 **0.90 ms**  
  - **Speedup:** **~2.9×** latency improvement
- **Inference CLI:** multi‑image, prints class names, optional CSV output
- **GPU:** NVIDIA RTX A2000 12GB (GA106), CUDA 12.x

---

##  Environment

- OS: Ubuntu 24.04 (Noble)
- GPU: RTX A2000 12GB (SM `86`)
- CUDA toolkit: 12.8 (NVRTC installed)
- LLVM: 16 (works), 18 also ok with newer TVM
- Conda env: `mxnet-tvm310` (Python 3.10)

> We built TVM from source with CUDA enabled and set a runtime workaround (`LD_PRELOAD`) to force the real NVIDIA `libcuda.so` (avoid CUDA stubs). You can remove that once you rebuild TVM without linking stubs.

Minimal Python deps (already used in this project):
```
numpy==1.23.5 pillow matplotlib tqdm decorator psutil tornado
mxnet==1.9.1 onnx==1.14.1 onnxruntime==1.16.3 scipy==1.10.1 attrs==23.2.0
cloudpickle==2.2.1  # for AutoScheduler Local RPC path (not needed for LocalRunner)
# Optional (for default XGBoost cost model):
xgboost==1.7.6
```

---

##  Repo layout (key parts)

```
mxnet_train/
  train.py                 # Train ResNet-18 on CIFAR-10 (MXNet)
  export_to_onnx.py        # Export trained symbol/params -> ONNX
tvm_opt/
  build_and_run.py         # Compile ONNX with TVM and run a sanity check
  bench.py                 # Benchmark a compiled TVM .so (p50/p90)
  tune_cuda_local.py       # AutoScheduler tuning with LocalRunner (no RPC)
  utils.py                 # Preprocessing helpers
app/
  infer.py                 # Inference CLI: single or multiple images + CSV
results/
  cifar_resnet18_tvm.so    # Baseline TVM (untuned)
  cifar_resnet18_tuned.so  # Tuned TVM shared library
  auto_scheduler.log       # Tuning log (history best)
mxnet_train/checkpoints/
  best.params              # Best MXNet weights (78.58%)
  cifar_resnet18.onnx      # Exported ONNX model
tvm/                       # Your local TVM source + build
```

---

##  Quickstart (one‑liners)

> From the repo root.

### 1) Train (MXNet, CPU)
```
python mxnet_train/train.py --epochs 15 --batch 128
# Best val_acc: ~78.6% -> mxnet_train/checkpoints/best.params
```

### 2) Export to ONNX
```
python mxnet_train/export_to_onnx.py
# -> mxnet_train/checkpoints/cifar_resnet18.onnx
```

### 3) Compile baseline TVM module (CUDA)
```
python tvm_opt/build_and_run.py   --model mxnet_train/checkpoints/cifar_resnet18.onnx   --target cuda --arch sm_86
# -> results/cifar_resnet18_tvm.so
```

### 4) Tune on GPU (AutoScheduler, no RPC, no XGBoost required)
```
python tvm_opt/tune_cuda_local.py --trials 800 --arch sm_86
# -> results/auto_scheduler.log, results/cifar_resnet18_tuned.so
```

### 5) Benchmark (baseline vs tuned)
```
python tvm_opt/bench.py --lib results/cifar_resnet18_tvm.so  --target cuda --input data --runs 200
python tvm_opt/bench.py --lib results/cifar_resnet18_tuned.so --target cuda --input data --runs 200
# Observed on RTX A2000:
# Baseline: p50 2.63 ms | p90 2.63 ms
# Tuned:    p50 0.90 ms | p90 0.90 ms   (~2.9× faster)
```

### 6) Inference (single or many images + CSV)
```
# Create a sample image from CIFAR-10 test set (optional)
python - <<'PY'
from mxnet.gluon.data.vision import CIFAR10
from PIL import Image
import os, numpy as np
os.makedirs("samples", exist_ok=True)
img, label = CIFAR10(train=False)[0]
arr = img.asnumpy() if hasattr(img, "asnumpy") else np.array(img)
Image.fromarray(arr).save("samples/cifar_test0.jpg")
print("Saved samples/cifar_test0.jpg  label=", label)
PY

# Inference with tuned .so
python app/infer.py   --lib results/cifar_resnet18_tuned.so   --dir samples   --target cuda   --save-csv results/infer_results.csv
```

Sample output:
```
Found 1 image(s).
samples/cifar_test0.jpg
  latency: 0.42 ms
  1. cat        (id=3)  prob=0.9241
  2. dog        (id=5)  prob=0.0720
  3. horse      (id=7)  prob=0.0023
  4. bird       (id=2)  prob=0.0007
  5. deer       (id=4)  prob=0.0002
Saved CSV -> results/infer_results.csv
```

---

##  Building TVM (summary of what worked)

We built TVM from source with CUDA + LLVM, then exposed it to Python:

- **Enable LLVM and CUDA** in `build/config.cmake`:
  ```cmake
  set(USE_LLVM "/usr/bin/llvm-config-16")   # or 18 on newer TVM
  set(USE_CUDA ON)
  set(CUDA_ARCH "sm_86")                    # RTX A2000 (GA106)
  set(CUDA_TOOLKIT_ROOT_DIR "/usr/local/cuda-12.8")
  set(CMAKE_CUDA_COMPILER   "/usr/local/cuda-12.8/bin/nvcc")
  # Optional: be explicit if CMake complains:
  # set(CUDA_NVRTC_LIBRARY "/usr/local/cuda-12.8/lib64/libnvrtc.so")
  cmake_policy(SET CMP0146 OLD)
  ```
- **Configure & build:**
  ```bash
  cmake -G Ninja .. && ninja -j"$(nproc)"
  ```
- **Python environment variables (add to `~/.bashrc`):**
  ```bash
  export TVM_HOME=~/Desktop/avee_project/tvm
  export PYTHONPATH="$TVM_HOME/python:$PYTHONPATH"
  export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:$TVM_HOME/build:$LD_LIBRARY_PATH"
  export TVM_CUDA_TARGET_ARCH=sm_86
  # Workaround to force real libcuda at runtime (avoid stubs)
  export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libcuda.so
  ```

**Notes**
- If TVM can’t detect CUDA arch and defaults to `sm_50`, always pass `--arch sm_86` or set `TVM_CUDA_TARGET_ARCH=sm_86`.
- If you hit `CUDA: unknown error`, it’s usually because the build linked a **CUDA stub** (`.../targets/x86_64-linux/lib/stubs/libcuda.so`). The `LD_PRELOAD` above fixes it immediately; a clean rebuild can remove the stub from link lines.

---

##  Reproducing the exact results

1) Train:
```
python mxnet_train/train.py --epochs 15 --batch 128
# Best val_acc: 78.58%
```
2) Export:
```
python mxnet_train/export_to_onnx.py
```
3) Build baseline:
```
python tvm_opt/build_and_run.py --model mxnet_train/checkpoints/cifar_resnet18.onnx --target cuda --arch sm_86
```
4) Tune (no RPC, no XGBoost):
```
python tvm_opt/tune_cuda_local.py --trials 800 --arch sm_86
```
5) Benchmark:
```
python tvm_opt/bench.py --lib results/cifar_resnet18_tvm.so  --target cuda --input data --runs 200
python tvm_opt/bench.py --lib results/cifar_resnet18_tuned.so --target cuda --input data --runs 200
```

---

##  Troubleshooting (what we solved)

- **`ModuleNotFoundError: No module named 'tvm'`** → export `PYTHONPATH=$TVM_HOME/python` and `LD_LIBRARY_PATH=$TVM_HOME/build`.
- **`CUDA: unknown error` on first alloc** → preload the real driver:  
  `export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libcuda.so`.
- **`Unable to detect CUDA version, default to -arch=sm_50`** → pass `--arch sm_86` or export `TVM_CUDA_TARGET_ARCH=sm_86`.
- **TVM CMake error `CUDA_NVRTC_LIBRARY NOTFOUND`** → install a complete toolkit (12.8) that includes NVRTC (`libnvrtc.so`).
- **AutoScheduler RPC tracker errors** → use our `tune_cuda_local.py` (LocalRunner, no RPC).
- **XGBoost required** → either install `xgboost==1.7.6` or use our RandomModel fallback (already in `tune_cuda_local.py` route).
- **MXNet + NumPy** (`np.bool` removed) → pin `numpy==1.23.5` with MXNet 1.9.1.



