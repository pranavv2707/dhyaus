import numpy as np
import faiss

embeddings=np.load('image_embeddings.npy')
index = faiss.IndexFlatIP(512)
index.add(embeddings)
faiss.write_index(index,'rscid.index')

