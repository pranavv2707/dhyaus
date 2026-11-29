
import numpy as np
import faiss

index = faiss.read_index('rscid.index')
filenames = np.load('npy_files/image_filenames.npy')
query = np.load('npy_files/query_embedding.npy')

scores, indices = index.search(query, 5)

for score, idx in zip(scores[0], indices[0]):
    print(filenames[idx], score)
