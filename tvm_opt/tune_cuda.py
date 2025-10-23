# tvm_opt/tune_cuda.py
import argparse, tvm
from tvm import relay

def load_onnx(path):
    import onnx
    model = onnx.load(path)
    shape_dict = {"data": (1,3,32,32)}
    mod, params = relay.frontend.from_onnx(model, shape_dict, dtype="float32")
    return mod, params, "data"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mxnet_train/checkpoints/cifar_resnet18.onnx")
    ap.add_argument("--arch",  default="sm_86")         # RTX A2000 (GA106) = sm_86
    ap.add_argument("--trials", type=int, default=800)
    ap.add_argument("--out", default="results/cuda_tuning_db.json")
    args = ap.parse_args()

    mod, params, input_name = load_onnx(args.model)
    target = tvm.target.Target(f"cuda -arch={args.arch}")

    try:
        # -------- Preferred: MetaSchedule (newer TVM) --------
        from tvm import meta_schedule as ms
        print("[tune] Using MetaSchedule…")
        # Some TVM versions don’t expose TuneConfig; pass the knobs directly to tune_relay
        db = ms.tune_relay(
            mod=mod,
            params=params,
            target=target,
            work_dir="results/ms_work",
            max_trials_global=args.trials,
            # The following kwargs are accepted in most recent versions:
            builder=ms.builder.LocalBuilder(),
            runner=ms.runner.LocalRunner(repeat=3, number=50, timeout=10),
            strategy="evolutionary",
            num_trials_per_iter=64,
        )
        # Save DB if supported
        if hasattr(db, "dump"):
            db.dump(args.out)
            print("[tune] Saved database:", args.out)

        # Build with the best records
        with tvm.transform.PassContext(opt_level=3):
            with db:
                lib = relay.build(mod, target=target, params=params)
        lib.export_library("results/cifar_resnet18_tuned.so")
        print("[tune] Saved tuned lib: results/cifar_resnet18_tuned.so")

    except Exception as e:
        # -------- Fallback: AutoScheduler (Ansor) --------
        print("[tune] MetaSchedule unavailable or failed:", repr(e))
        print("[tune] Falling back to AutoScheduler…")
        from tvm import auto_scheduler

        log_file = "results/auto_scheduler.log"

        # Extract tasks
        print("[tune] Extracting tasks…")
        tasks, task_weights = auto_scheduler.extract_tasks(mod["main"], params, target)

        if not tasks:
            raise RuntimeError("No tasks extracted for tuning. Check the model/target.")

        # Runner/context
        measure_ctx = auto_scheduler.LocalRPCMeasureContext(
            repeat=1, min_repeat_ms=300, timeout=10
        )
        tuner = auto_scheduler.TaskScheduler(tasks, task_weights)

        tune_opts = auto_scheduler.TuningOptions(
            num_measure_trials=args.trials,            # total trials across tasks
            runner=measure_ctx.runner,
            measure_callbacks=[auto_scheduler.RecordToFile(log_file)],
            verbose=1,
        )

        tuner.tune(tune_opts)
        print("[tune] Tuning complete. Log:", log_file)

        # Build with best history
        with auto_scheduler.ApplyHistoryBest(log_file):
            with tvm.transform.PassContext(
                opt_level=3,
                config={"relay.backend.use_auto_scheduler": True}
            ):
                lib = relay.build(mod, target=target, params=params)
        lib.export_library("results/cifar_resnet18_tuned.so")
        print("[tune] Saved tuned lib: results/cifar_resnet18_tuned.so")