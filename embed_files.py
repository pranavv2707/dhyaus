import os 
import numpy as np
import torch
from PIL import Image
import open_clip

ckpt_path= 'checkpoints/models--chendelong--RemoteCLIP/snapshots/bf1d8a3ccf2ddbf7c875705e46373bfe542bce38/RemoteCLIP-ViT-B-32.pt'
model,_,preprocess_val=open_clip.create_model_and_transforms('ViT-B-32')
model.load_state_dict(torch.load(ckpt_path, map_location='cpu'))
print("RemoteCLIP checkpoint loaded successfully")
device = 'mps' if torch.backends.mps.is_available() else 'cpu'
model= model.to(device).eval()
print('model is ready')

images_dir='/Users/medurarvind/dhyaus/data/rscid/RSICD_images'
batch_size,all_embeddings,valid_files=32,[],[]
image_files=sorted(f for f in os.listdir(images_dir) if f.endswith('.jpg'))
for i in range(0,len(image_files),batch_size):
    batch_files=image_files[i:min(i+batch_size,len(image_files))]
    batch_images=[]
    for j in batch_files:
        fullpath=os.path.join(images_dir,j)
        img=Image.open(fullpath).convert('RGB')
        image=preprocess_val(img)#.unsqueeze(0).to(device)
        batch_images.append(image)
    images = torch.stack(batch_images).to(device)

    with torch.inference_mode():
        features=model.encode_image(images)
        features=features/features.norm(dim=-1, keepdim=True)
    all_embeddings.append(features.cpu().numpy())
    valid_files.extend(batch_files)
    print(f"Processed {len(valid_files)}/{len(image_files)}")

embeddings=np.concatenate(all_embeddings,axis=0)
np.save('image_embeddings.npy', embeddings)
np.save('image_filenames.npy', np.array(valid_files))
print(embeddings.shape)







