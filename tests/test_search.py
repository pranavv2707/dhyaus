import os
import numpy as np
import torch
import open_clip
import faiss


os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ["OMP_NUM_THREADS"] = "1"


ckpt_path = "checkpoints/RemoteCLIP-ViT-B-32.pt"
model,_,preprocess_val=open_clip.create_model_and_transforms('ViT-B-32')
model.load_state_dict(torch.load(ckpt_path, map_location='cpu'))
model.eval()


#testing
tokenizer = open_clip.get_tokenizer('ViT-B-32')

query = ["airplanes parked near an airport"]
tokens = tokenizer(query)

with torch.no_grad():
    text_features = model.encode_text(tokens)
    text_features /= text_features.norm(dim=-1, keepdim=True)

print(text_features.shape)

filenames = np.load('npy_files/image_filenames.npy')
# if(filenames):
#     print("got the npy file!")

query_vector = text_features.cpu().numpy().astype('float32')

index = faiss.read_index('rscid.index')
scores,idx=index.search(query_vector,5)
for i,s in zip(idx[0],scores[0]):
    print("index",idx[0],"filename:",filenames[i],"score:",round(float(s),3))


#not quite necessary but its fine
# np.save(
#     'query_embedding.npy',
#     text_features.cpu().numpy().astype('float32')
# )