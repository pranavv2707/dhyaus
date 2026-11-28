import os
import numpy as np

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ["OMP_NUM_THREADS"] = "1"

import torch
import open_clip
import faiss
import json
from PIL import Image
from pathlib import Path
from tqdm import tqdm # the progress bar


ckpt_path = "checkpoints/RemoteCLIP-ViT-B-32.pt"
device = "mps" if torch.backends.mps.is_available() else "cpu"
model, _, preprocess_val = open_clip.create_model_and_transforms("ViT-B-32")
model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
model.to(device).eval()
tokenizer = open_clip.get_tokenizer("ViT-B-32")


text = Path("data/rscid/dataset_rsicd.json").read_text()
data, _ = json.JSONDecoder().raw_decode(text)

test_images=[r for r in data["images"] if r.get("split") == "test"]
filenames=(np.load("npy_files/image_filenames.npy"))
embeddings=np.load("npy_files/image_embeddings.npy")
filename_to_idx,rows = {str(filename):i for i,filename in enumerate(filenames)},[]

for i in test_images:
    rows.append(embeddings[filename_to_idx[i['filename']]])
img_embeddings=np.stack(rows)
all_captions,whichimage,captionsforeachimage=[],[],[]
for imgidx,entry in enumerate(test_images):
    captionidsinthisentry=[]
    for i in entry['sentences']:
        captionidsinthisentry.append(len(all_captions))
        all_captions.append(i['raw'])
        whichimage.append(imgidx)
    captionsforeachimage.append(captionidsinthisentry)
'''
all captions looks like [caption1,caption2,.............. etc like every single one] len=5465 (5x)

which image looks like [0,0,0,0,0,1,1,1,1,1........ etc like which image those respective captions belong to] len=5465 (5x)

and captions for each image is like [ [0,1,2,3,4] , [5,6,7,8,9]... etc like which caption set is for which image ] len =1095 (5x)

'''

chunks=[]
for start in tqdm(range(0,len(all_captions),128),desc="Encoding"): # just adds a progress bar
    batch=all_captions[start:start+128]
    tokens=tokenizer(batch).to(device)
    with torch.inference_mode():
        text_features = model.encode_text(tokens)
        text_features /= text_features.norm(dim=-1, keepdim=True)
    chunks.append(text_features.cpu())

txt_t = torch.cat(chunks, dim=0).float()
img_t = torch.from_numpy(img_embeddings).float()
print(txt_t.shape, img_t.shape)

sim = txt_t @ img_t.T # multiplication w transpose 

top10_imgs = torch.topk(sim, k=10, dim=1).indices.tolist()
top10_caps = torch.topk(sim.T, k=10, dim=1).indices.tolist()
torf = np.array(whichimage)[:, None]
t2i,i2t={},{}
for k in (1,5,10): #recalls 
    correcthits=0
    for c in range(len(whichimage)):
        correctimage=whichimage[c]
        guesses = top10_imgs[c][:k]
        if correctimage in guesses:
            correcthits += 1
    t2i[f"R@{k}"] = round(correcthits / len(whichimage) * 100, 2)

    correcthitsimg=0
    for imgidx in range(len(captionsforeachimage)):
        true_caption=captionsforeachimage[imgidx]
        guesses = top10_caps[imgidx][:k]
        for g in guesses:
            if g in true_caption:
                correcthitsimg += 1
                break
    i2t[f"R@{k}"] = round(correcthitsimg / len(captionsforeachimage) * 100, 2)

metrics = {
    "dataset": "RSICD",
    "split": "test",
    "num_images": len(test_images),
    "num_captions": len(all_captions),
    "text_to_image": t2i,
    "image_to_text": i2t,
}

Path("results").mkdir(exist_ok=True)
Path("results/metrics.json").write_text(json.dumps(metrics, indent=2))

print("\nRSICD Test Recall:")
print(f"Text -> Image | R@1: {t2i['R@1']}% | R@5: {t2i['R@5']}% | R@10: {t2i['R@10']}%")
print(f"Image -> Text | R@1: {i2t['R@1']}% | R@5: {i2t['R@5']}% | R@10: {i2t['R@10']}%")




        


