import os
import torch
import psycopg2


# =========================
# CONFIG
# =========================

EMBEDDINGS_DIR = r"C:\Robotic Project\Face_Recognition_model\Face_Recognition_model\Database\embeddings"

DB_CONFIG = {
    "host": "localhost",
    "port": 5432,
    "dbname": "XerXes",
    "user": "postgres"
}


# =========================
# DATABASE CONNECTION
# =========================

conn = psycopg2.connect(**DB_CONFIG)
cur = conn.cursor()

print("Connected to XerXes database.")


# =========================
# SELECT TEST FILE
# =========================

test_file = os.path.join(
    EMBEDDINGS_DIR,
    "Akshansh Tamrakar.pt"
)

print(f"Loading: {test_file}")

data = torch.load(
    test_file,
    map_location="cpu",
    weights_only=False
)

embeddings = data["embeddings"]

print(f"Embeddings found: {len(embeddings)}")


# =========================
# TAKE FIRST EMBEDDING
# =========================

def find_embedding(obj):
    if isinstance(obj, torch.Tensor):
        if obj.numel() == 512:
            return obj.detach().cpu().flatten().tolist()

    elif isinstance(obj, dict):
        for value in obj.values():
            result = find_embedding(value)
            if result is not None:
                return result

    elif isinstance(obj, (list, tuple)):
        for value in obj:
            result = find_embedding(value)
            if result is not None:
                return result

    return None


embedding = find_embedding(embeddings[0])

if embedding is None:
    raise ValueError("Could not find a 512-dimensional embedding.")

print("Embedding dimension:", len(embedding))
    



# =========================
# PGVECTOR SEARCH
# =========================

vector_string = "[" + ",".join(map(str, embedding)) + "]"

query = """
SELECT
    p.full_name,
    fe.source,
    1 - (fe.embedding <=> %s::vector) AS similarity
FROM xerxes.face_embeddings fe
JOIN xerxes.people p
    ON p.person_id = fe.person_id
WHERE p.is_active = TRUE
ORDER BY fe.embedding <=> %s::vector
LIMIT 5;
"""

cur.execute(query, (vector_string, vector_string))

results = cur.fetchall()


# =========================
# DISPLAY RESULTS
# =========================

print("\n==============================")
print("TOP 5 FACE MATCHES")
print("==============================")

for rank, (name, source, similarity) in enumerate(results, start=1):
    print(
        f"{rank}. {name}"
        f" | similarity: {similarity:.4f}"
        f" | source: {source}"
    )


# =========================
# CLEANUP
# =========================

cur.close()
conn.close()

print("\nTest completed successfully.")