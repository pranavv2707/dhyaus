import open_clip
import torch

# Load the RemoteCLIP checkpoint into open_clip's CLIP architecture
model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32')
checkpoint = torch.load('checkpoints/models--chendelong--RemoteCLIP/snapshots/bf1d8a3ccf2ddbf7c875705e46373bfe542bce38/RemoteCLIP-ViT-B-32.pt', map_location='cpu')
model.load_state_dict(checkpoint)
model.eval()

print("Model loaded successfully")
print(model)

import torch
import torch.nn.functional as F

a = torch.tensor([1.0, 2.0, 3.0])
b = torch.tensor([2.0, 4.0, 6.0])   # same direction, just scaled

print(F.cosine_similarity(a, b, dim=0).item()) 