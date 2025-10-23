import argparse
import numpy as np
import mxnet as mx

# Prefer the new path; fall back to contrib if needed
try:
    from mxnet.onnx import export_model as export_model_fn
except Exception:
    from mxnet.contrib.onnx import export_model as export_model_fn

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="mxnet_train/checkpoints/best.params")
    ap.add_argument("--symbol", default="mxnet_train/checkpoints/cifar_resnet18-symbol.json")
    ap.add_argument("--onnx",   default="mxnet_train/checkpoints/cifar_resnet18.onnx")
    ap.add_argument("--opset",  type=int, default=12)  # used only if supported
    args = ap.parse_args()

    # Fallback if best.params isn't present (MXNet export() creates -0000.params)
    params_path = args.params
    try:
        open(params_path, "rb").close()
    except FileNotFoundError:
        params_path = "mxnet_train/checkpoints/cifar_resnet18-0000.params"

    input_shape = (1, 3, 32, 32)

    # Call the exporter; some versions don't support opset_version kwarg
    try:
        export_model_fn(args.symbol, params_path, [input_shape], np.float32,
                        args.onnx, opset_version=args.opset)
    except TypeError:
        # Retry without opset_version
        export_model_fn(args.symbol, params_path, [input_shape], np.float32, args.onnx)

    print("Exported:", args.onnx)