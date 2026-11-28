import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from pathlib import Path

import streamlit as st
from PIL import Image
import search as retrieval


st.set_page_config(
    page_title="Dhyaus | Satellite Image Retrieval",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

IMAGE_DIR = Path("data/rscid/RSICD_images")


@st.cache_resource
def load_resources():
    return (
        retrieval.model,
        retrieval.index,
        retrieval.filenames,
        retrieval.preprocess_val,
        retrieval.tokenizer,
        retrieval.device
    )


model, index, filenames, preprocess, tokenizer, device = load_resources()


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&family=Space+Grotesk:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Manrope', sans-serif;
}

h1, h2, h3 {
    font-family: 'Space Grotesk', sans-serif !important;
    letter-spacing: -0.7px;
}

.stApp {
    background: #0B1120;
    color: #E2E8F0;
}

[data-testid="stSidebar"] {
    background: #101B2E;
}

.stButton > button {
    background: #2563EB;
    color: white;
    border: 1px solid #3B82F6;
    border-radius: 9px;
    font-weight: 700;
    transition: 0.2s ease;
}

.stButton > button:hover {
    background: #1D4ED8;
    border-color: #60A5FA;
    color: white;
}

.stTextInput input {
    border-radius: 9px;
}

[data-testid="stImage"] img {
    border-radius: 10px;
}

[data-testid="stMetric"] {
    background: #111C30;
    border: 1px solid #1E3A5F;
    padding: 14px;
    border-radius: 12px;
}

hr {
    border-color: #1E293B;
}

.result-caption {
    color: #94A3B8;
    font-size: 0.85rem;
    margin-top: 4px;
}

.score {
    color: #60A5FA;
    font-weight: 700;
}
</style>
""", unsafe_allow_html=True)


def resolve_image(filename):
    path = Path(str(filename))

    if path.is_file():
        return path

    return IMAGE_DIR / path.name


def display_results(results):
    if not results:
        st.info("No results found.")
        return

    st.markdown(f"### Retrieved images · {len(results)} results")

    for start in range(0, len(results), 4):
        cols = st.columns(4)

        for col, result in zip(cols, results[start:start + 4]):
            filename, score = result
            image_path = resolve_image(filename)

            with col:
                if image_path.exists():
                    st.image(str(image_path), width="stretch")
                else:
                    st.warning(f"Image not found: {Path(str(filename)).name}")

                st.markdown(
                    f"**{Path(str(filename)).name}**",
                    help=str(filename)
                )
                st.markdown(
                    f'<div class="score">Similarity: {float(score):.3f}</div>',
                    unsafe_allow_html=True
                )


def display_caption_results(results):
    if not results:
        st.info("No results found.")
        return

    st.markdown(f"### Retrieved captions · {len(results)} results")

    for start in range(0, len(results), 4):
        cols = st.columns(4)

        for col, result in zip(cols, results[start:start + 4]):
            caption, score, source_image = result
            image_path = resolve_image(source_image)

            with col:
                if image_path.exists():
                    st.image(str(image_path), width="stretch")

                st.markdown(f"**{caption}**")
                st.markdown(
                    f'<div class="score">Similarity: {float(score):.3f}</div>',
                    unsafe_allow_html=True
                )
                st.markdown(
                    f'<div class="result-caption">{Path(str(source_image)).name}</div>',
                    unsafe_allow_html=True
                )


# Sidebar
with st.sidebar:
    st.markdown("# 🌍 Dhyaus")
    st.caption("Cross-modal satellite image retrieval")

    st.markdown("---")

    st.markdown("### About")
    st.write(
        "Dhyaus enables satellite image retrieval through natural-language "
        "queries and visual similarity using RemoteCLIP."
    )

    st.markdown("### Model")
    st.write("RemoteCLIP · ViT-B/32")
    st.write("FAISS · Cosine similarity")

    st.markdown("---")

    st.markdown("### Recall @ K")
    st.caption("RSICD test split · 1,093 images · 5,465 captions")

    st.markdown("""
    **Text → Image**

    | K | Recall |
    |---|---:|
    | 1 | 10.67% |
    | 5 | 32.59% |
    | 10 | 49.20% |

    **Image → Text**

    | K | Recall |
    |---|---:|
    | 1 | 16.29% |
    | 5 | 36.69% |
    | 10 | 50.41% |
    """)

    st.markdown("---")
    st.caption("Built with PyTorch · OpenCLIP · FAISS · Streamlit")


# Main page
st.markdown("# Dhyaus")
st.markdown(
    "### Discover satellite imagery through language and visual similarity."
)
st.markdown("---")

top_k = st.slider("Number of results", min_value=1, max_value=20, value=8)

text_tab, image_tab, caption_tab = st.tabs(
    ["Text-to-Image", "Image-to-Image", "Image-to-Text"]
)


# Text-to-image search
with text_tab:
    st.markdown("### Search using a text description")

    with st.form("text_search_form"):
        query = st.text_input(
            "Describe the satellite image",
            placeholder="e.g. dense residential areas near a river"
        )
        submitted = st.form_submit_button(
            "Search images",
            width="stretch"
        )

    if submitted:
        if not query.strip():
            st.warning("Enter a description to search.")
        else:
            with st.spinner("Searching satellite imagery..."):
                try:
                    st.session_state["text_results"] = (
                        retrieval.text_to_image(query.strip(), top_k)
                    )
                    st.session_state["text_query"] = query.strip()
                except Exception as e:
                    st.error(f"Search failed: {e}")
                    st.session_state.pop("text_results", None)

    if "text_results" in st.session_state:
        st.caption(f'Results for: "{st.session_state["text_query"]}"')
        display_results(st.session_state["text_results"])


# Image-to-image search
with image_tab:
    st.markdown("### Find visually similar satellite images")

    uploaded_image = st.file_uploader(
        "Upload a satellite image",
        type=["jpg", "jpeg", "png"],
        key="image_to_image_upload"
    )

    if uploaded_image:
        image = Image.open(uploaded_image).convert("RGB")

        st.image(
            image,
            caption="Uploaded query image",
            width=300
        )

        if st.button("Find similar images", width="stretch"):
            with st.spinner("Finding visually similar images..."):
                try:
                    st.session_state["image_results"] = (
                        retrieval.image_to_image(image, top_k)
                    )
                except Exception as e:
                    st.error(f"Search failed: {e}")
                    st.session_state.pop("image_results", None)

    if "image_results" in st.session_state:
        display_results(st.session_state["image_results"])


# Image-to-text search
with caption_tab:
    st.markdown("### Find captions that describe a satellite image")

    caption_upload = st.file_uploader(
        "Upload a satellite image",
        type=["jpg", "jpeg", "png"],
        key="image_to_text_upload"
    )

    if caption_upload:
        caption_image = Image.open(caption_upload).convert("RGB")

        st.image(
            caption_image,
            caption="Uploaded query image",
            width=300
        )

        if st.button("Find matching captions", width="stretch"):
            with st.spinner("Matching captions..."):
                try:
                    st.session_state["caption_results"] = (
                        retrieval.image_to_text(caption_image, top_k)
                    )
                except Exception as e:
                    st.error(f"Search failed: {e}")
                    st.session_state.pop("caption_results", None)

    if "caption_results" in st.session_state:
        display_caption_results(st.session_state["caption_results"])