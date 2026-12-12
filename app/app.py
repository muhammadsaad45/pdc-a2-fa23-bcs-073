import io
import json

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
from torchvision import models, transforms

torch.set_num_threads(2)
with open("model/metrics.json") as f:
    METRICS = json.load(f)
ckpt = torch.load("model/model.pt", map_location="cpu", weights_only=True)
CLASSES = ckpt["classes"]
net = models.resnet50()
net.fc = torch.nn.Linear(net.fc.in_features, len(CLASSES))
net.load_state_dict(ckpt["state_dict"])
net.eval()

# identical to EVAL_TF in kaggle/train.py
TF = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
FIELDS = ["accuracy", "model_version", "trained_on_batch", "gpus",
          "train_minutes", "student_id"]

app = FastAPI()


@app.get("/accuracy")
def accuracy():
    return {k: METRICS[k] for k in FIELDS}


@app.post("/predict")
def predict(image: UploadFile = File(...)):
    try:
        img = Image.open(io.BytesIO(image.file.read())).convert("RGB")
    except Exception:
        raise HTTPException(400, "not a readable image")
    with torch.inference_mode():
        probs = net(TF(img).unsqueeze(0)).softmax(1)[0]
    conf, i = probs.max(0)
    return {"label": CLASSES[int(i)], "confidence": round(conf.item(), 4)}
