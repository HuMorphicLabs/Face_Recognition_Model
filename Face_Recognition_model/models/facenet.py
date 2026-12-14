from facenet_pytorch import InceptionResnetV1
from PIL import Image
import torch
import numpy as np


# Load FaceNet
model = InceptionResnetV1(pretrained="vggface2").eval()


def get_embedding(image_path):

    # Open image
    image = Image.open(image_path).convert("RGB")

    print("Loaded:", image_path)

    # Resize image
    image = image.resize((160, 160))

    # Convert image to NumPy array
    image = np.array(image)

    # Convert NumPy array to PyTorch tensor
    image = torch.tensor(image, dtype=torch.float32)

    # Change:
    # Height x Width x Channels
    # to:
    # Channels x Height x Width
    image = image.permute(2, 0, 1)

    # Normalize
    image = (image - 127.5) / 128.0

    # Add batch dimension
    image = image.unsqueeze(0)

    # Generate FaceNet embedding
    with torch.no_grad():
        embedding = model(image)

    return embedding


# =========================
# IMAGE 1
# =========================

embedding1 = get_embedding("Database/faces/man.jpg")

print("\n==============================")
print("EMBEDDING OF MAN")
print("==============================")
print(embedding1)
print("Shape:", embedding1.shape)


# =========================
# IMAGE 2
# =========================

embedding2 = get_embedding("Database/faces/women.jpg")

print("\n==============================")
print("EMBEDDING OF WOMEN")
print("==============================")
print(embedding2)
print("Shape:", embedding2.shape)


# =========================
# COMPARE EMBEDDINGS
# =========================

similarity = torch.nn.functional.cosine_similarity(
    embedding1,
    embedding2
)

print("\n==============================")
print("SIMILARITY")
print("==============================")
print("Similarity:", similarity.item())