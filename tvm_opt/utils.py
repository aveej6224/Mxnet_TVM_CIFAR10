import numpy as np
from PIL import Image

# CIFAR-10 normalization (match training)
MEAN = np.array([0.4914, 0.4822, 0.4465], dtype="float32")
STD  = np.array([0.2470, 0.2435, 0.2616], dtype="float32")

def preprocess_cifar10(img_path):
    img = Image.open(img_path).convert("RGB").resize((32,32))  # ensure 32x32
    x = np.asarray(img).astype("float32") / 255.0
    x = (x - MEAN) / STD
    x = np.transpose(x, (2,0,1))             # HWC -> CHW
    x = np.expand_dims(x, 0)                 # NCHW
    return x