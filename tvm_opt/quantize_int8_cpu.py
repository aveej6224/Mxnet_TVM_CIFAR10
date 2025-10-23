import argparse, numpy as np, tvm
from tvm import relay
from tvm.contrib.graph_executor import GraphModule

def load_onnx(path):
    import onnx
    model = onnx.load(path)
    shape_dict = {"data": (1,3,32,32)}
    mod, params = relay.frontend.from_onnx(model, shape_dict, dtype="float32")
    return mod, params, "data"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mxnet_train/checkpoints/cifar_resnet18.onnx")
    ap.add_argument("--calib_samples", type=int, default=200)
    args = ap.parse_args()

    mod, params, input_name = load_onnx(args.model)

    # naive calibration dataset: random (for demo). For accuracy, use real CIFAR-10 samples.
    def calibrate_dataset(n):
        for _ in range(n):
            yield {input_name: np.random.randn(1,3,32,32).astype("float32")}

    # Simple PTQ flow (global_scale). Depending on TVM version, API names may differ.
    with tvm.transform.PassContext(opt_level=3):
        qmod = relay.quantize.quantize(mod, params=params, calibrate_mode="global_scale", global_scale=8.0)

    lib = relay.build(qmod, target="llvm")
    rt = GraphModule(lib["default"](tvm.cpu()))
    x = np.random.randn(1,3,32,32).astype("float32")
    rt.set_input(input_name, x)
    rt.run()
    print("INT8 run OK, output shape:", rt.get_output(0).numpy().shape)
    lib.export_library("results/cifar_resnet18_int8_cpu.so")
    print("Saved INT8 CPU lib to results/cifar_resnet18_int8_cpu.so")