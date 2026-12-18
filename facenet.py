import torch
from PIL import Image
from facenet_pytorch import MTCNN, InceptionResnetV1


class FaceNet:
    """
    FaceNet embedding engine for XerXes.

    Pipeline:
        Image -> MTCNN face detection/alignment
              -> InceptionResnetV1 (VGGFace2)
              -> L2-normalized 512D embedding
    """

    def __init__(self):
        print("Loading MTCNN face detector...")

        self.mtcnn = MTCNN(
            image_size=160,
            margin=20,
            keep_all=False,
            post_process=True
        )

        print("Loading FaceNet model...")

        self.model = InceptionResnetV1(
            pretrained="vggface2"
        ).eval()

        print("FaceNet loaded successfully.")

    def get_embedding(self, image_path):
        """
        Generate one normalized 512D embedding from an image.

        Returns:
            torch.Tensor with shape (512,)

        Raises:
            ValueError if no face is detected or the output
            is not 512-dimensional.
        """

        image = Image.open(image_path).convert("RGB")

        # Detect and align the face.
        face = self.mtcnn(image)

        if face is None:
            raise ValueError("No face detected")

        # Generate FaceNet embedding.
        with torch.no_grad():
            embedding = self.model(
                face.unsqueeze(0)
            )

        # L2 normalize, matching the existing enrollment pipeline.
        embedding = torch.nn.functional.normalize(
            embedding,
            p=2,
            dim=1
        )

        # [1, 512] -> [512]
        embedding = embedding.squeeze(0).cpu()

        if embedding.shape != (512,):
            raise ValueError(
                f"Expected 512D embedding, got {tuple(embedding.shape)}"
            )

        return embedding


if __name__ == "__main__":
    print("FaceNet module test")
    print("The model is ready to generate 512D embeddings.")
