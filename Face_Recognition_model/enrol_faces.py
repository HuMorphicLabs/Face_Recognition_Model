import os
import torch
from PIL import Image
from facenet_pytorch import MTCNN, InceptionResnetV1


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FACES_FOLDER = os.path.join(
    BASE_DIR,
    "database",
    "faces"
)

DATABASE_FILE = os.path.join(
    BASE_DIR,
    "database",
    "known_faces.pt"
)


# ==========================================
# LOAD MODELS
# ==========================================

print("Loading face detector...")

mtcnn = MTCNN(
    image_size=160,
    margin=20,
    keep_all=False,
    post_process=True
)

print("Loading FaceNet...")

facenet = InceptionResnetV1(
    pretrained="vggface2"
).eval()

print("Models loaded successfully.")


# ==========================================
# CHECK FACE DIRECTORY
# ==========================================

if not os.path.exists(FACES_FOLDER):

    print("ERROR: Face directory not found:")
    print(FACES_FOLDER)

    exit()


# ==========================================
# FACE DATABASE
# ==========================================

known_faces = {}


# ==========================================
# ENROLL PEOPLE
# ==========================================

for person_name in os.listdir(FACES_FOLDER):

    person_folder = os.path.join(
        FACES_FOLDER,
        person_name
    )

    # Ignore files, only process folders
    if not os.path.isdir(person_folder):
        continue

    print()
    print(f"Processing: {person_name}")

    embeddings = []


    # ======================================
    # PROCESS EACH IMAGE
    # ======================================

    for image_name in os.listdir(person_folder):

        image_path = os.path.join(
            person_folder,
            image_name
        )

        try:

            image = Image.open(
                image_path
            ).convert("RGB")


            # --------------------------------
            # DETECT + ALIGN FACE
            # --------------------------------

            face = mtcnn(image)

            if face is None:

                print(
                    f"  No face detected: {image_name}"
                )

                continue


            # --------------------------------
            # GENERATE FACE EMBEDDING
            # --------------------------------

            with torch.no_grad():

                embedding = facenet(
                    face.unsqueeze(0)
                )


            # --------------------------------
            # NORMALIZE EMBEDDING
            # --------------------------------

            embedding = torch.nn.functional.normalize(
                embedding,
                p=2,
                dim=1
            )


            # Store embedding
            embeddings.append(
                embedding.squeeze(0)
            )

            print(
                f"  Added: {image_name}"
            )


        except Exception as error:

            print(
                f"  Error processing {image_name}: {error}"
            )


    # ======================================
    # SAVE PERSON
    # ======================================

    if embeddings:

        known_faces[person_name] = embeddings

        print(
            f"  Total embeddings: {len(embeddings)}"
        )

    else:

        print(
            f"  No valid faces found for {person_name}"
        )


# ==========================================
# SAVE DATABASE
# ==========================================

os.makedirs(
    os.path.dirname(DATABASE_FILE),
    exist_ok=True
)

torch.save(
    known_faces,
    DATABASE_FILE
)


# ==========================================
# RESULT
# ==========================================

print()
print("================================")
print("FACE DATABASE CREATED")
print("================================")

print(
    f"Database: {DATABASE_FILE}"
)

print(
    f"People enrolled: {len(known_faces)}"
)

print(
    f"Total embeddings: "
    f"{sum(len(v) for v in known_faces.values())}"
)