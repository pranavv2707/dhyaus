import numpy as np
import faiss

index = faiss.read_index('rscid.index')
print("Index loaded:", index.ntotal, flush=True)

query = np.random.rand(1, 512).astype('float32')
query /= np.linalg.norm(query, axis=1, keepdims=True)

scores, indices = index.search(query, 5)
print("Search works:", indices, scores, flush=True)