# import numpy as np, faiss
# e = np.load('image_embeddings.npy'); print(e.shape, e.dtype)
# print(faiss.read_index('rscid.index').ntotal)
# import json
# from pathlib import Path

# text = Path("data/rscid/dataset_rsicd.json").read_text()

# print(len(text))
# print(text[12470750:12470850])
# print(text.count('"images"'))
# print(text.count('"dataset"'))

# import re

# for match in re.finditer('"images"', text):
#     print(match.start(), text[match.start()-50:match.start()+100])

import json
from pathlib import Path


text = Path("data/rscid/dataset_rsicd.json").read_text()
obj, end = json.JSONDecoder().raw_decode(text)
print("file length:", len(text))
print("first object ends at:", end)
print("images in first object:", len(obj["images"]))
rest = text[end:].strip()
print("leftover chars:", len(rest))
print("leftover starts with:", rest[:80])
print("leftover is a duplicate:", rest == text[:end].strip())