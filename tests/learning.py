import torch 

a = torch.tensor([[1., 2.]])
b = torch.tensor([[3., 4.],
                  [5., 6.]])
print(a @ b.T)

import os

import os

# for root, dirs, files in os.walk("."):
#     for f in files:
#         if f.endswith("dataset_rsicd.json"):
#             print(os.path.join(root, f))


from pathlib import Path

from pathlib import Path
import json

text = Path("data/rscid/dataset_rsicd.json").read_text()
data = json.loads(text[:12470775])

print(type(data))
print(data.keys())
print(data["images"][:1])



