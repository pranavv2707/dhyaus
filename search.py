import numpy as np
import torch
import open_clip

import os
os.environ["OMP_NUM_THREADS"] = "1"


ckpt_path= 'checkpoints/models--chendelong--RemoteCLIP/snapshots/bf1d8a3ccf2ddbf7c875705e46373bfe542bce38/RemoteCLIP-ViT-B-32.pt'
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

filenames = np.load('image_filenames.npy')

query_vector = text_features.cpu().numpy().astype('float32')


np.save(
    'query_embedding.npy',
    text_features.cpu().numpy().astype('float32')
)