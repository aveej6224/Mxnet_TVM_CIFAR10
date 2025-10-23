import os, argparse, numpy as np
import tvm
from tvm import relay
from tvm.contrib.graph_executor import GraphModule

# Choose one import path: ONNX recommended
def load_from_onnx(onnx_path):
    import onnx
    model = onnx.load(onnx_path)
    shape_dict = {"data": (1,3,32,32)}
    mod, params = relay.frontend.from_onnx(model, shape_dict, dtype="float32")
    return mod, params, "data"

def load_from_mxnet(sym_path, params_path):
    import mxnet as mx
    sym = mx.sym.load(sym_path)
    save_dict = mx.nd.load(params_path)
    params = {k: v.asnumpy() for k,v in save_dict.items()}
    mod, relay_params = relay.frontend.from_mxnet(sym, shape={"data": (1,3,32,32)}, dtype="float32", params=params)
    return mod, relay_params, "data"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mxnet_train/checkpoints/cifar_resnet18.onnx")
    ap.add_argument("--target", default="cuda")  # "cuda" or "llvm"
    ap.add_argument("--arch", default="sm_86")   # RTX A2000 → sm_86
    ap.add_argument("--use_mxnet_sym", action="store_true")
    ap.add_argument("--sym", default="mxnet_train/checkpoints/cifar_resnet18-symbol.json")
    ap.add_argument("--params", default="mxnet_train/checkpoints/cifar_resnet18-0000.params")
    args = ap.parse_args()

    if args.use_mxnet_sym:
        mod, params, input_name = load_from_mxnet(args.sym, args.params)
    else:
        mod, params, input_name = load_from_onnx(args.model)

    target = tvm.target.Target(f"{args.target} -arch={args.arch}") if args.target=="cuda" else tvm.target.Target("llvm")

    with tvm.transform.PassContext(opt_level=3):
        lib = relay.build(mod, target=target, params=params)

    dev = tvm.cuda() if args.target=="cuda" else tvm.cpu()
    rt = GraphModule(lib["default"](dev))

    # sanity input
    x = np.random.randn(1,3,32,32).astype("float32")
    rt.set_input(input_name, x)
    rt.run()
    out = rt.get_output(0).numpy()
    print("OK. Output shape:", out.shape)
    # Save compiled artifact (optional)
    os.makedirs("results", exist_ok=True)
    lib.export_library("results/cifar_resnet18_tvm.so")
    print("Saved: results/cifar_resnet18_tvm.so")