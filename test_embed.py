import open_clip
import torch
from PIL import Image

model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32')
checkpoint = torch.load('checkpoints/models--chendelong--RemoteCLIP/snapshots/bf1d8a3ccf2ddbf7c875705e46373bfe542bce38/RemoteCLIP-ViT-B-32.pt', map_location='cpu')
model.load_state_dict(checkpoint)
model.eval()

tokenizer = open_clip.get_tokenizer('ViT-B-32')

# pick any one image from your unzipped RSICD folder to test with
image_path = 'data/rsicd/RSICD_images/airport_1.jpg'  # change filename to one that actually exists
image = preprocess(Image.open(image_path)).unsqueeze(0)

text = tokenizer(['an airport with several planes'])

with torch.no_grad():
    image_features = model.encode_image(image)
    text_features = model.encode_text(text)

print('Image embedding shape:', image_features.shape)
print('Text embedding shape:', text_features.shape)

similarity = torch.cosine_similarity(image_features, text_features)
print('Similarity score:', similarity.item())