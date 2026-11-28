import os
import numpy as np

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ["OMP_NUM_THREADS"] = "1"

import torch
import json
import open_clip
import faiss
from PIL import Image
from pathlib import Path

ckpt_path = "checkpoints/RemoteCLIP-ViT-B-32.pt"
device = "mps" if torch.backends.mps.is_available() else "cpu"
model, _, preprocess_val = open_clip.create_model_and_transforms("ViT-B-32")
model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
model.to(device).eval()
tokenizer = open_clip.get_tokenizer("ViT-B-32")
filenames = np.load("npy_files/image_filenames.npy", allow_pickle=True)
index = faiss.read_index("rscid.index")
caption_index = faiss.read_index("captions.index")
with open("captions.json", "r") as f:
    caption_data = json.load(f)


def text_to_image(query, k=5):
    tokens = tokenizer(query).to(device)
    with torch.no_grad():
        text_features = model.encode_text(tokens)
        text_features /= text_features.norm(dim=-1, keepdim=True)
        print("the query has dimensions:", text_features.shape)

    query_vector = text_features.cpu().numpy().astype("float32")

    scores, idx = index.search(query_vector, k)
    return [
        (str(filenames[idx]), round(float(score), 3))
        for idx, score in zip(idx[0], scores[0])
    ]


def image_to_image(path_or_image, k):  # accept a PIL.image for streamlit or image path
    img1path0 = 1 if (isinstance(path_or_image, Image.Image)) else 0
    img = (
        path_or_image.convert("RGB")
        if (img1path0)
        else Image.open(path_or_image).convert("RGB")
    )  # img input/ ]path route

    processedimage = preprocess_val(img).unsqueeze(0).to(device)
    with torch.inference_mode():
        feats = model.encode_image(processedimage)
        feats = feats / feats.norm(dim=-1, keepdim=True)

    query_vector = np.ascontiguousarray(feats.cpu().numpy(), dtype=np.float32)
    scores, idx = index.search(query_vector, k + 1)

    pairs = [(filenames[i], float(s)) for i, s in zip(idx[0], scores[0])]
    if scores[0][0] > 0.999 or (
        not isinstance(path_or_image, Image.Image)
        and Path(path_or_image).name == pairs[0][0]
    ):
        return pairs[1 : k + 1]
    return pairs[:k]


def image_to_text(path_or_image, k):
    img1path0 = isinstance(path_or_image, Image.Image)
    img = (
        path_or_image.convert("RGB")
        if (img1path0)
        else Image.open(path_or_image).convert("RGB")
    )  # img input/ ]path route

    processedimage = preprocess_val(img).unsqueeze(0).to(device)
    with torch.inference_mode():
        feats = model.encode_image(processedimage)
        feats = feats / feats.norm(dim=-1, keepdim=True)
    query_vector = np.ascontiguousarray(feats.cpu().numpy(), dtype=np.float32)
    scores, idx = caption_index.search(query_vector, k)
    return [
        (caption_data[i]["caption"], round(float(score), 3), caption_data[i]["image"])
        for i, score in zip(idx[0], scores[0])
    ]


if __name__ == "__main__":
    ip = int(input("image : 1 / text : 2/image to text :3"))
    if ip == 1:
        input_query = input("Enter the query text:")
        print(text_to_image(input_query,5))
    elif ip == 2:
        image_query = input("Enter the image/path , path for now:")
        print(image_to_image(image_query,5))
    elif ip == 3:
        image_query = input("Enter the image/path:")
        print(image_to_text(image_query,5))
