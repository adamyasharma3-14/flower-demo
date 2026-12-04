import json, os, urllib.request
import torch, torch.nn as nn
import torchvision.transforms as T
from torchvision import models
from PIL import Image
import streamlit as st

BASE = "https://huggingface.co/spaces/adamshar/flower-classifier/resolve/main/"
for f in ["flower_resnet18.pth", "cat_to_name.json"]:
    if not os.path.exists(f):
        urllib.request.urlretrieve(BASE + f, f)

@st.cache_resource
def load():
    ck = torch.load("flower_resnet18.pth", map_location="cpu")
    c2n = json.load(open("cat_to_name.json"))
    names = [c2n[c].title() for c in ck["classes"]]
    m = models.resnet18()
    m.fc = nn.Linear(512, len(names))
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, names

model, names = load()
tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

st.title("Flower Classifier (ResNet-18, fine-tuned)")
up = st.file_uploader("Upload a flower photo", type=["jpg", "jpeg", "png"])
cam = st.camera_input("Or take a photo")
src = up or cam
if src:
    img = Image.open(src).convert("RGB")    
    st.image(img, width=300)
    with torch.no_grad():
        p = torch.softmax(model(tf(img).unsqueeze(0)), 1)[0]
    top = p.topk(3)
    for s, i in zip(top.values, top.indices):
        st.write(f"**{names[i]}**: {float(s) * 100:.1f}%")
