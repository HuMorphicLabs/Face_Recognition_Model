import os
import json
import torch

from facenet import FaceNet


# ============================================================
# PATH CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

# Your actual member folders are here
DATABASE_DIR = os.path.join(
    BASE_DIR,
    "Database",
    "club"
)

# Generated embeddings will be stored here
OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "Database",
    "embeddings"
)

# Image formats we will process
IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp"
}


# ============================================================
# FIND IMAGES
# ============================================================

def find_images(folder):

    images = []

    for filename in sorted(os.listdir(folder)):

        file_path = os.path.join(
            folder,
            filename
        )

        # Ignore directories
        if not os.path.isfile(file_path):
            continue

        extension = os.path.splitext(
            filename
        )[1].lower()

        if extension in IMAGE_EXTENSIONS:
            images.append(filename)

    return images


# ============================================================
# PROCESS ONE PERSON
# ============================================================

def process_person(
    facenet,
    person_name,
    person_folder
):

    image_files = find_images(
        person_folder
    )

    if not image_files:
        return None

    print()
    print("=" * 60)
    print(f"Processing: {person_name}")
    print(f"Images found: {len(image_files)}")
    print("=" * 60)

    successful_embeddings = []
    failed_images = []

    # --------------------------------------------------------
    # Process every image
    # --------------------------------------------------------

    for sample_number, image_name in enumerate(
        image_files,
        start=1
    ):

        image_path = os.path.join(
            person_folder,
            image_name
        )

        print(
            f"[{sample_number}/{len(image_files)}] "
            f"{image_name}"
        )

        try:

            # IMPORTANT:
            # FaceNet is an object.
            # We call its get_embedding() method.
            embedding = facenet.get_embedding(
                image_path
            )

            # ------------------------------------------------
            # Verify returned data
            # ------------------------------------------------

            if not isinstance(
                embedding,
                torch.Tensor
            ):

                raise TypeError(
                    "FaceNet did not return a "
                    "PyTorch tensor."
                )

            # ------------------------------------------------
            # Verify 512D
            # ------------------------------------------------

            if embedding.shape != (512,):

                raise ValueError(
                    "Expected a 512D embedding, "
                    f"but received {tuple(embedding.shape)}"
                )

            # ------------------------------------------------
            # Store embedding
            # ------------------------------------------------

            successful_embeddings.append({

                "sample_number": sample_number,

                "source_image": image_name,

                "embedding": embedding

            })

            print(
                "    OK - 512D embedding generated"
            )

        except Exception as error:

            print(
                f"    FAILED - {error}"
            )

            failed_images.append({

                "sample_number": sample_number,

                "source_image": image_name,

                "error": str(error)

            })

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    successful_count = len(
        successful_embeddings
    )

    failed_count = len(
        failed_images
    )

    # --------------------------------------------------------
    # Nothing succeeded
    # --------------------------------------------------------

    if successful_count == 0:

        print()
        print(
            f"NO EMBEDDINGS GENERATED "
            f"FOR {person_name}"
        )

        return {

            "person": person_name,

            "status": "failed",

            "total_images": len(image_files),

            "successful": 0,

            "failed": failed_count,

            "output_file": None,

            "errors": failed_images

        }

    # --------------------------------------------------------
    # Save person's embeddings
    # --------------------------------------------------------

    output_file = os.path.join(
        OUTPUT_DIR,
        f"{person_name}.pt"
    )

    torch.save(

        {

            "person_name": person_name,

            "model": "InceptionResnetV1",

            "pretrained": "vggface2",

            "embedding_dimension": 512,

            "total_embeddings": successful_count,

            "embeddings": successful_embeddings,

            "failed_images": failed_images

        },

        output_file

    )

    print()
    print(
        f"SAVED: {output_file}"
    )

    print(
        f"Successful: {successful_count}"
    )

    print(
        f"Failed: {failed_count}"
    )

    return {

        "person": person_name,

        "status": "success",

        "total_images": len(image_files),

        "successful": successful_count,

        "failed": failed_count,

        "output_file": output_file,

        "errors": failed_images

    }


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 60)
    print("XERXES - FACENET EMBEDDING GENERATOR")
    print("=" * 60)

    print(
        f"Database directory : {DATABASE_DIR}"
    )

    print(
        f"Output directory   : {OUTPUT_DIR}"
    )

    print("=" * 60)

    # --------------------------------------------------------
    # Check Database/club
    # --------------------------------------------------------

    if not os.path.isdir(
        DATABASE_DIR
    ):

        print()
        print(
            "ERROR: Member directory not found:"
        )

        print(
            DATABASE_DIR
        )

        return

    # --------------------------------------------------------
    # Create embeddings directory
    # --------------------------------------------------------

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    # ========================================================
    # FIND MEMBER FOLDERS
    # ========================================================

    member_folders = []

    for folder_name in sorted(
        os.listdir(DATABASE_DIR)
    ):

        folder_path = os.path.join(
            DATABASE_DIR,
            folder_name
        )

        # Only directories
        if not os.path.isdir(
            folder_path
        ):
            continue

        # Only folders containing images
        if not find_images(
            folder_path
        ):
            continue

        member_folders.append(
            folder_name
        )

    print(
        f"Member folders     : "
        f"{len(member_folders)}"
    )

    print("=" * 60)

    if not member_folders:

        print()
        print(
            "ERROR: No member folders found."
        )

        print()
        print(
            "Expected structure:"
        )

        print(
            r"Database\club\Person_Name\image.jpg"
        )

        return

    # ========================================================
    # LOAD FACENET ONCE
    # ========================================================

    print()
    print(
        "Initializing FaceNet..."
    )

    facenet = FaceNet()

    # ========================================================
    # PROCESS MEMBERS
    # ========================================================

    results = []

    for person_name in member_folders:

        person_folder = os.path.join(
            DATABASE_DIR,
            person_name
        )

        result = process_person(

            facenet,

            person_name,

            person_folder

        )

        if result is not None:

            results.append(
                result
            )

    # ========================================================
    # SAVE MASTER MANIFEST
    # ========================================================

    manifest_file = os.path.join(
        OUTPUT_DIR,
        "embedding_manifest.json"
    )

    with open(
        manifest_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    total_embeddings = sum(

        result["successful"]

        for result in results

    )

    total_failed = sum(

        result["failed"]

        for result in results

    )

    successful_people = sum(

        1

        for result in results

        if result["successful"] > 0

    )

    failed_people = sum(

        1

        for result in results

        if result["successful"] == 0

    )

    print()
    print("=" * 60)
    print("FINAL SUMMARY")
    print("=" * 60)

    for result in results:

        print(
            f'{result["person"]}: '
            f'{result["successful"]} successful, '
            f'{result["failed"]} failed'
        )

    print("=" * 60)

    print(
        f"People processed     : "
        f"{len(results)}"
    )

    print(
        f"Successful people    : "
        f"{successful_people}"
    )

    print(
        f"Failed people        : "
        f"{failed_people}"
    )

    print(
        f"Total embeddings     : "
        f"{total_embeddings}"
    )

    print(
        f"Total failed images  : "
        f"{total_failed}"
    )

    print(
        f"Manifest             : "
        f"{manifest_file}"
    )

    print("=" * 60)
    print("DONE")
    print("=" * 60)


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()