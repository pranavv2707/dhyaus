import open_clip
import torch
from PIL import Image
model,preprocess_train,preprocess_val=open_clip.create_model_and_transforms('ViT-L-14',pretrained='laion2b_s32b_b82k')
model.eval()
image=Image.open('/Users/medurarvind/dhyaus/data/rscid/RSICD_images/baseballfield_76.jpg').convert('RGB')
#/Users/medurarvind/dhyaus/data/rscid/RSICD_images/baseballfield_76.jpg
image_input=preprocess_val(image).unsqueeze(0)
with torch.no_grad():
    image_embedding=model.encode_image(image_input)
    # 00880.jpg -> a brige on a river
    #airport_9 -> planes in ariport
    #viaduct_276 -> roads of a roundabout
    #baseball field
text=["a photo of an airport" , "a photo of a plane on a runway", "a photo of a forest", "a picture of a  ground" , "a scenic river with a brige" , "a brigdge" , "a river" , "a roads ", " roundabout" , "network fo roads"]
text2=[""]
text_tokenised= open_clip.tokenize(text)
with torch.no_grad():
    text_embedding=model.encode_text(text_tokenised)

image_embedding = image_embedding / image_embedding.norm(dim=-1, keepdim=True)
text_embedding = text_embedding / text_embedding.norm(dim=-1, keepdim=True)
similarity = image_embedding @ text_embedding.T # @ is the matrix multiplication operator, .T gives the transpose

print(f"Image embedding shape: {image_embedding.shape}")
print(f"Text embeddings shape: {text_embedding.shape}")
for i in range(len(text)):
    print(f"The score for the text input: {text[i]} is: {similarity[0,i]}")

similarity = torch.cosine_similarity(image_embedding, text_embedding)

