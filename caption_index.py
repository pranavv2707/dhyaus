import json
import numpy as np
import torch
import open_clip
import faiss
from pathlib import Path
from tqdm import tqdm

ckpt_path = "checkpoints/RemoteCLIP-ViT-B-32.pt"
device = "mps" if torch.backends.mps.is_available() else "cpu"
model, _, preprocess_val = open_clip.create_model_and_transforms("ViT-B-32")
model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
model.to(device).eval()
tokenizer = open_clip.get_tokenizer("ViT-B-32")

text = Path("data/rscid/dataset_rsicd.json").read_text()
data, end = json.JSONDecoder().raw_decode(text)
captions, caption_images = [], []

for i in data["images"]:
    for caption in i["sentences"]:
        captions.append(caption["raw"])
        caption_images.append(i["filename"])

all_embeddings = []
for start in tqdm(
    range(0, len(captions), 128), desc="Encoding"
):  # just adds a progress bar
    batch = captions[start : start + 128]
    tokens = tokenizer(batch).to(device)
    with torch.inference_mode():
        text_features = model.encode_text(tokens)
        text_features /= text_features.norm(dim=-1, keepdim=True)
    all_embeddings.append(text_features.cpu())

caption_embeddings = torch.cat(all_embeddings, dim=0).numpy()
caption_embeddings = caption_embeddings.astype("float32")
np.save("caption_embeddings.npy", caption_embeddings)

print("Embedding shape:", caption_embeddings.shape)
print("Total captions:", len(captions))
print("Total image mappings:", len(caption_images))

caption_index = faiss.IndexFlatIP(512)
caption_index.add(caption_embeddings)

faiss.write_index(caption_index, "captions.index")

tobewritten = [
    {"caption": caption, "image": image}
    for caption, image in zip(captions, caption_images)
]
with open("captions.json", "w") as f:
    json.dump(tobewritten, f)  # write onto the json
