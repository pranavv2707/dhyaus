
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os

image_dir = 'data/rscid/RSICD_images'

filenames = np.load('npy_files/image_filenames.npy')
query = np.load('npy_files/query_embedding.npy')

import faiss
index = faiss.read_index('rscid.index')
scores, indices = index.search(query, 5)

plt.figure(figsize=(15, 5))

for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
    path = os.path.join(image_dir, str(filenames[idx]))
    img = Image.open(path)

    plt.subplot(1, 5, i + 1)
    plt.imshow(img)
    plt.title(f'{filenames[idx]}\nScore: {score:.3f}')
    plt.axis('off')

plt.tight_layout()
plt.show()
