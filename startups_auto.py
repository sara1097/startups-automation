# Cron / Trigger
#  ↓
# Read CSV
#  ↓
# Execute Script (Python)
#  ↓
# Vector DB updated


import pandas as pd
import hashlib
import json
import os

from qdrant_client import QdrantClient, models
from qdrant_client.models import PointStruct
from sentence_transformers import SentenceTransformer
from fastembed import SparseTextEmbedding  # نفس اللي عندك

# ================== CONFIG ==================
COLLECTION = "startups"
CSV_PATH = "startups.csv"
IDS_FILE = "ids.json"


API_KEY = os.getenv("QDRANT_API_KEY")
QDRANT_URL = os.getenv("QDRANT_URL")

# ================== INIT ==================
qdrant_client = QdrantClient(url=QDRANT_URL, api_key=API_KEY)
# encoder_model = SentenceTransformer("all-MiniLM-L6-v2")
encoder_model = SentenceTransformer("all-mpnet-base-v2")
sparse_model = SparseTextEmbedding("Qdrant/bm25")

# ================== HELPERS ==================
def generate_id(text):
    text = str(text).strip().lower()
    return hashlib.md5(text.encode()).hexdigest()


def make_doc_text(row):
    return " | ".join(filter(bool, [
        str(row.get("use_case", "")),
        str(row.get("solution", "")),
        str(row.get("description", "")),
        str(row.get("sector", "")),
        str(row.get("domain", ""))
    ]))


def load_ids():
    if os.path.exists(IDS_FILE):
        with open(IDS_FILE, "r") as f:
            return set(json.load(f))
    return set()


def save_ids(new_ids):
    existing = load_ids()
    existing.update(new_ids)
    with open(IDS_FILE, "w") as f:
        json.dump(list(existing), f)


# ================== MAIN ==================
def main():

    print("📥 Loading CSV...")
    df = pd.read_csv(CSV_PATH)

    if df.empty:
        print("❌ CSV empty")
        return

    # ===== Generate IDs =====
    df["id"] = df["description"].apply(generate_id)

    # ===== Incremental =====
    existing_ids = load_ids()
    df = df[~df["id"].isin(existing_ids)]

    if df.empty:
        print("✅ No new data")
        return

    print(f"🆕 New records: {len(df)}")

    # ===== Build text =====
    texts = [make_doc_text(row) for _, row in df.iterrows()]

    # ===== Embeddings =====
    print("🧠 Dense encoding...")
    dense_vecs = encoder_model.encode(
        texts,
        normalize_embeddings=True,
        batch_size=32
    )

    print("🧠 Sparse encoding...")
    sparse_vecs = list(sparse_model.embed(texts))

    # ===== Upload =====
    print("🚀 Uploading to Qdrant...")
    BATCH = 64

    for i in range(0, len(df), BATCH):
        batch_df = df.iloc[i:i+BATCH]

        points = []

        for j, (_, row) in enumerate(batch_df.iterrows()):
            idx = i + j  # مهم جدًا

            points.append(
                PointStruct(
                    id=row["id"],
                    vector={
                        "dense": dense_vecs[idx].tolist(),
                        "sparse": models.SparseVector(
                            indices=sparse_vecs[idx].indices.tolist(),
                            values=sparse_vecs[idx].values.tolist()
                        )
                    },
                    payload=row.to_dict()
                )
            )

        qdrant_client.upsert(
            collection_name=COLLECTION,
            points=points
        )

    # ===== Save IDs =====
    save_ids(df["id"].tolist())

    print(f"✅ Successfully added {len(df)} startups")


# ================== RUN ==================
if __name__ == "__main__":
    main()