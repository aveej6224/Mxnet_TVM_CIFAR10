import os, time, json, argparse
import numpy as np
import mxnet as mx
from mxnet import gluon, autograd, nd
from mxnet.gluon import nn
from mxnet.gluon.data.vision import transforms

def get_data(batch):
    # CIFAR-10: 32x32 RGB
    transform_train = transforms.Compose([
        transforms.RandomResizedCrop(size=(32, 32), scale=(0.9, 1.0)),  # instead of RandomCrop(32, pad=4)
        transforms.RandomFlipLeftRight(),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.4914, 0.4822, 0.4465),
                             std=(0.2470, 0.2435, 0.2616)),
    ])
    transform_test = transforms.Compose([
        transforms.Resize(size=(32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.4914, 0.4822, 0.4465),
                             std=(0.2470, 0.2435, 0.2616)),
    ])

    train = gluon.data.vision.CIFAR10(train=True).transform_first(transform_train)
    test  = gluon.data.vision.CIFAR10(train=False).transform_first(transform_test)

    train_loader = gluon.data.DataLoader(train, batch_size=batch, shuffle=True,  num_workers=4)
    test_loader  = gluon.data.DataLoader(test,  batch_size=256,  shuffle=False, num_workers=4)
    return train_loader, test_loader

def get_model(ctx):
    # Small ResNet-18 from model_zoo (32x32 works fine)
    net = gluon.model_zoo.vision.resnet18_v1(classes=10, pretrained=False, ctx=ctx)
    net.initialize(mx.init.MSRAPrelu(), ctx=ctx)
    net.hybridize(static_alloc=True, static_shape=True)
    return net

def accuracy(net, loader, ctx):
    metric = mx.metric.Accuracy()
    for x, y in loader:
        x = x.as_in_context(ctx)
        y = y.as_in_context(ctx)
        out = net(x)
        metric.update(y, out)
    return metric.get()[1]

def train(args):
    os.makedirs("mxnet_train/checkpoints", exist_ok=True)
    ctx = mx.gpu() if mx.context.num_gpus() > 0 else mx.cpu()
    train_loader, test_loader = get_data(args.batch)
    net = get_model(ctx)
    loss = gluon.loss.SoftmaxCrossEntropyLoss()
    trainer = gluon.Trainer(net.collect_params(), 'adam', {'learning_rate': args.lr})

    best_acc, best_path = 0.0, None
    for epoch in range(1, args.epochs+1):
        tic, total_loss, n = time.time(), 0.0, 0
        for x, y in train_loader:
            x = x.as_in_context(ctx); y = y.as_in_context(ctx)
            with autograd.record():
                out = net(x)
                l = loss(out, y)
            l.backward()
            trainer.step(x.shape[0])
            total_loss += l.mean().asscalar() * x.shape[0]
            n += x.shape[0]
        val_acc = accuracy(net, test_loader, ctx)
        print(f"Epoch {epoch:03d} | loss {total_loss/n:.4f} | val_acc {val_acc*100:.2f}% | time {time.time()-tic:.1f}s")
        if val_acc > best_acc:
            best_acc = val_acc
            best_path = f"mxnet_train/checkpoints/best.params"
            net.save_parameters(best_path)

    # Export a symbolic graph for TVM or ONNX exporter
    dummy = nd.random.uniform(shape=(1,3,32,32), ctx=ctx)
    net(dummy)  # run once
    net.export("mxnet_train/checkpoints/cifar_resnet18")
    with open("mxnet_train/checkpoints/metrics.json", "w") as f:
        json.dump({"best_val_acc": best_acc}, f, indent=2)
    print(f"Saved best params to {best_path}, best_acc={best_acc*100:.2f}%")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()
    train(args)