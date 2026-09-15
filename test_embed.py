import open_clip
import torch
from PIL import Image
model,preprocess_val,preprocess_train=open_clip.create_model_and_transforms('ViT-L-14',pretrained='laion2b_s32b_b82k')
model.eval()
image=Image.open('data/rsicd/RSICD_images/airport_1.jpg' )
image_input=image.preprocess_val(image).unsqueeze(0)
with torch.no_grad():
    image_embedding=model.encode_image(image_input)
text=['wtv text']
text_tokenised= open_clip.tokenize(text)
with torch.no_grad():
    text_embedding=model.encode_text(text_tokenised)

print(f"Image embedding shape: {image_embedding.shape}")
print(f"Text embeddings shape: {text_embedding.shape}")

similarity = torch.cosine_similarity(image_embedding, text_embedding)

