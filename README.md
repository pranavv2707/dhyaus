# Dhyaus

Cross-modal satellite image retrieval. Search remote sensing imagery with natural-language descriptions, find visually similar scenes from an uploaded image, or get captions for an image, all through a shared embedding space.

Built on [RemoteCLIP](https://github.com/ChenDelong1999/RemoteCLIP) (ViT-B/32) and FAISS, evaluated on the RSICD benchmark.


## What it does

| Mode | Input | Output |
|---|---|---|
| Text → Image | A text description | Closest satellite images |
| Image → Image | An uploaded image | Visually similar satellite images |
| Image → Text | An uploaded image | Closest captions, with the image each came from |

RemoteCLIP maps images and text into the same 512-dimensional space. Every image and caption is embedded once and L2-normalized, so an inner-product search in FAISS is exactly cosine similarity. A query is embedded with the encoder that matches its modality and searched against the index of whatever should be retrieved.


## Results

Evaluated on the RSICD test split: 1,093 images and 5,465 captions (5 per image). Recall@K counts a query as correct if the ground-truth image (or any of the image's 5 captions) appears in the top K.

| | Image → Text | | | Text → Image | | | Mean |
|---|---|---|---|---|---|---|---|
| | R@1 | R@5 | R@10 | R@1 | R@5 | R@10 | Recall |
| **This repo (zero-shot)** | 16.29 | 36.69 | 50.41 | 10.67 | 32.59 | 49.20 | 32.64 |
| RemoteCLIP ViT-B/32 (paper) | 17.02 | 37.97 | 51.51 | 13.71 | 37.11 | 54.25 | 35.26 |
| RemoteCLIP ViT-L/14 (paper) | 18.39 | 37.42 | 51.05 | 14.73 | 39.93 | 56.58 | 36.35 |

Image → Text lands within about a point of the published ViT-B/32 numbers. Text → Image is 3 to 5 points lower, and I haven't tracked down why; evaluation protocol details are the likely cause. Image → Image has no standard benchmark and is a qualitative feature.

## Setup

Tested on macOS (Apple Silicon, MPS). It falls back to CPU if MPS isn't available.

```bash
git clone https://github.com/pranavv2707/dhyaus.git
cd dhyaus
python3 -m venv venv
venv/bin/python3 -m pip install -r requirements.txt
```

Download the following (none of them are tracked in git):

- **RemoteCLIP checkpoint:** `RemoteCLIP-ViT-B-32.pt` from [chendelong/RemoteCLIP](https://huggingface.co/chendelong/RemoteCLIP), placed in `checkpoints/`
- **RSICD images:** into `data/rscid/RSICD_images/`
- **RSICD annotations:** `dataset_rsicd.json`, placed in `data/rscid/`

## Build the indexes

Run these once, in order, from the repo root:

```bash
venv/bin/python3 embed_files.py       # image embeddings -> npy_files/
venv/bin/python3 build_index.py       # FAISS image index -> rscid.index
venv/bin/python3 caption_index.py     # caption embeddings, captions.json, captions.index
```

## Run

```bash
venv/bin/python3 -m streamlit run app.py     # demo
venv/bin/python3 evaluate.py                 # Recall@K, writes results/metrics.json
venv/bin/python3 search.py                   # command-line search
```

## Project layout

```
embed_files.py     batch-embed all images with RemoteCLIP
build_index.py     build the FAISS image index
caption_index.py   embed all captions, build the caption index
search.py          text_to_image, image_to_image, image_to_text
evaluate.py        Recall@K on the RSICD test split
app.py             Streamlit demo
```

## Notes and limitations

- **Demo pool vs. benchmark pool.** The demo searches all 10,921 images and 54,605 captions. The metrics above search only the test split, so the demo has roughly 10x more candidates to confuse.
- **Training overlap.** RemoteCLIP was trained on RSICD's training data, so demo queries that hit train images look better than real-world performance. The test-split numbers are the honest ones.
- **Always returns top K.** FAISS has no concept of "no match", so an out-of-domain query still returns results, just with lower scores.
- **Zero-shot.** The model isn't fine-tuned on RSICD here.


## Stack

PyTorch, OpenCLIP, RemoteCLIP, FAISS, Streamlit

## Disclosure

The code for the model was written by myself with the only AI usage being LLMs providing guidance for debugging, methodology chekcking and reference from the pre-existing paper RemoteCLIP: [A Vision Language Foundation
Model for Remote Sensing](https://arxiv.org/pdf/2306.11029). 
The Streamlit demo and well as parts of the README.md formatting were done with the help of LLMs. 
