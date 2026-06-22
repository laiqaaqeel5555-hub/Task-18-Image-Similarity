"""
main.py — Image Similarity Search Engine using ResNet50 + Cosine Similarity
Task 18: Create an Image Similarity Search Engine using Feature Extraction

Usage:
    python main.py --build                      # Build feature database from dataset/
    python main.py --query query.jpg            # Find similar images
    python main.py --query query.jpg --top 5    # Return top-5 similar images
    python main.py --build --query query.jpg    # Build then search in one step
"""

import argparse
import os
import numpy as np
import pickle
import cv2
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics.pairwise import cosine_similarity
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.models import Model

# ── Configuration ────────────────────────────────────────────────────────────
DATASET_FOLDER  = "dataset"
FEATURES_FILE   = "features.pkl"
IMG_SIZE        = (224, 224)

# ── Load ResNet50 feature extractor (no top classification layer) ─────────────
_base   = ResNet50(weights="imagenet", include_top=False, pooling="avg")
_model  = Model(inputs=_base.input, outputs=_base.output)


# ── Image preprocessing ──────────────────────────────────────────────────────

def preprocess_image(img_path: str) -> np.ndarray:
    """Load, resize, and preprocess an image for ResNet50."""
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {img_path}")
    img = cv2.resize(img, IMG_SIZE)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = np.expand_dims(img.astype("float32"), axis=0)
    return preprocess_input(img)


# ── Feature extraction ───────────────────────────────────────────────────────

def extract_features(img_path: str) -> np.ndarray:
    """Extract a 2048-d feature vector from a single image."""
    img_array = preprocess_image(img_path)
    features  = _model.predict(img_array, verbose=0)
    return features.flatten()


# ── Feature database ─────────────────────────────────────────────────────────

def build_feature_database(dataset_folder: str = DATASET_FOLDER):
    """
    Iterate over all images in the dataset folder,
    extract features, and save them to features.pkl.
    """
    supported = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    image_paths  = []
    features_list = []

    all_files = [
        os.path.join(dataset_folder, f)
        for f in os.listdir(dataset_folder)
        if f.lower().endswith(supported)
    ]

    if not all_files:
        print(f"⚠️  No images found in '{dataset_folder}/'")
        print("   Add 10–50 images (.jpg/.png) then run --build again.")
        return

    print(f"📂 Building feature database from {len(all_files)} images …")
    for i, path in enumerate(all_files, 1):
        try:
            feats = extract_features(path)
            features_list.append(feats)
            image_paths.append(path)
            print(f"  [{i:>3}/{len(all_files)}] {os.path.basename(path)}")
        except Exception as e:
            print(f"  ⚠️  Skipping {path}: {e}")

    features_array = np.array(features_list)
    with open(FEATURES_FILE, "wb") as f:
        pickle.dump({"paths": image_paths, "features": features_array}, f)

    print(f"\n✅ Feature database saved → {FEATURES_FILE}")
    print(f"   {len(image_paths)} images indexed.\n")


# ── Similarity search ────────────────────────────────────────────────────────

def find_similar(query_img: str, top_k: int = 5):
    """
    Given a query image, return the top-K most visually similar
    images from the feature database.
    """
    if not os.path.exists(FEATURES_FILE):
        raise FileNotFoundError(
            f"Feature database not found. Run: python main.py --build"
        )

    with open(FEATURES_FILE, "rb") as f:
        db = pickle.load(f)

    image_paths    = db["paths"]
    features_array = db["features"]

    query_feats  = extract_features(query_img).reshape(1, -1)
    similarities = cosine_similarity(query_feats, features_array)[0]

    # Sort by descending similarity, take top-k
    top_indices = np.argsort(similarities)[::-1][:top_k]
    results = [
        (image_paths[i], round(float(similarities[i]), 4))
        for i in top_indices
    ]
    return results


# ── Visualize results ────────────────────────────────────────────────────────

def visualize_results(query_img: str, results: list, save_path: str = "similarity_results.png"):
    """Display query image + top-K similar images in a grid."""
    n = len(results) + 1
    fig = plt.figure(figsize=(4 * n, 5))
    gs  = gridspec.GridSpec(1, n)

    def load_rgb(path):
        img = cv2.imread(path)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Query image
    ax = fig.add_subplot(gs[0])
    ax.imshow(load_rgb(query_img))
    ax.set_title("🔍 Query", fontweight="bold", fontsize=11)
    ax.axis("off")

    # Similar images
    for i, (path, score) in enumerate(results, 1):
        ax = fig.add_subplot(gs[i])
        ax.imshow(load_rgb(path))
        ax.set_title(f"#{i}  {score:.2%}", fontsize=10)
        ax.axis("off")

    plt.suptitle("Image Similarity Search Results", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=100)
    plt.close()
    print(f"📊 Results visualization saved → {save_path}")


# ── Main entry point ─────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Image Similarity Search — Task 18")
    parser.add_argument("--build", action="store_true",     help="Build feature database from dataset/")
    parser.add_argument("--query", type=str,               help="Path to query image")
    parser.add_argument("--top",   type=int, default=5,    help="Number of similar images to return")
    args = parser.parse_args()

    print("=" * 55)
    print("  🔍 AI Intern – Task 18")
    print("  Image Similarity Search Engine (ResNet50 + Cosine)")
    print("=" * 55 + "\n")

    if not args.build and not args.query:
        parser.print_help()
        return

    if args.build:
        if not os.path.exists(DATASET_FOLDER):
            os.makedirs(DATASET_FOLDER)
            print(f"📁 Created '{DATASET_FOLDER}/' — add images and re-run --build")
            return
        build_feature_database()

    if args.query:
        if not os.path.exists(args.query):
            print(f"❌ Query image not found: {args.query}")
            return

        print(f"🔍 Searching for images similar to: {args.query}")
        results = find_similar(args.query, top_k=args.top)

        print(f"\n📊 Top-{args.top} Similar Images:")
        print("-" * 45)
        for i, (path, score) in enumerate(results, 1):
            bar = "█" * int(score * 30)
            print(f"  {i}. {os.path.basename(path):<30} Score: {score:.4f}  {bar}")
        print("-" * 45)

        visualize_results(args.query, results)


if __name__ == "__main__":
    main()
