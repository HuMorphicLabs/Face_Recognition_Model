import os
import re
import torch
import psycopg2


# ============================================================
# CONFIGURATION
# ============================================================

EMBEDDINGS_DIR = r"C:\Robotic Project\Face_Recognition_model\Face_Recognition_model\Database\embeddings"

DB_CONFIG = {
    "host": "localhost",
    "port": 5432,
    "dbname": "XerXes",
    "user": "postgres",
    
}


# ============================================================
# HELPERS
# ============================================================

def normalize_name(name):
    """
    Makes names comparable.

    Example:
    Rishi_Vishwakarma -> rishi vishwakarma
    Rishi Vishwakarma -> rishi vishwakarma
    """
    name = os.path.splitext(name)[0]
    name = name.replace("_", " ")
    name = re.sub(r"\s+", " ", name)
    return name.strip().lower()


def find_tensor(obj):
    """
    Finds a tensor inside the embedding structure.
    Handles tensors, dictionaries and nested lists.
    """

    if isinstance(obj, torch.Tensor):
        return obj

    if isinstance(obj, dict):
        for value in obj.values():
            result = find_tensor(value)
            if result is not None:
                return result

    if isinstance(obj, (list, tuple)):
        for value in obj:
            result = find_tensor(value)
            if result is not None:
                return result

    return None


def extract_embeddings(data):
    """
    Extracts the embeddings list from the .pt dictionary.
    """

    embeddings = data.get("embeddings")

    if embeddings is None:
        raise ValueError("No 'embeddings' key found in .pt file.")

    if not isinstance(embeddings, list):
        raise ValueError("'embeddings' is not a list.")

    result = []

    for item in embeddings:
        tensor = find_tensor(item)

        if tensor is None:
            raise ValueError(
                f"Could not find tensor inside embedding item: {type(item)}"
            )

        tensor = tensor.detach().cpu().float().flatten()

        if tensor.numel() != 512:
            raise ValueError(
                f"Expected 512 dimensions, got {tensor.numel()}"
            )

        result.append(tensor.tolist())

    return result


# ============================================================
# DATABASE
# ============================================================

def get_face_model_id(cursor):

    cursor.execute("""
        SELECT model_id
        FROM xerxes.ai_models
        WHERE model_name = 'FaceNet'
        ORDER BY created_at
        LIMIT 1;
    """)

    row = cursor.fetchone()

    if not row:
        raise RuntimeError(
            "FaceNet model was not found in xerxes.ai_models."
        )

    return row[0]


def find_or_create_person(cursor, full_name):

    normalized = normalize_name(full_name)

    cursor.execute("""
        SELECT person_id, full_name
        FROM xerxes.people
        WHERE lower(replace(full_name, '_', ' ')) = %s
        LIMIT 1;
    """, (normalized,))

    row = cursor.fetchone()

    if row:
        return row[0], False

    # Insert a new person.
    cursor.execute("""
        INSERT INTO xerxes.people (
            full_name,
            is_active
        )
        VALUES (%s, TRUE)
        RETURNING person_id;
    """, (full_name,))

    person_id = cursor.fetchone()[0]

    return person_id, True


# ============================================================
# MAIN IMPORT
# ============================================================

def main():

    print("=" * 60)
    print("XERXES FACE EMBEDDING ENROLLMENT")
    print("=" * 60)

    print("\nConnecting to PostgreSQL...")

    connection = psycopg2.connect(**DB_CONFIG)

    cursor = connection.cursor()

    print("✓ Database connected")

    # --------------------------------------------------------
    # Get FaceNet model
    # --------------------------------------------------------

    model_id = get_face_model_id(cursor)

    print(f"✓ FaceNet model found")
    print(f"  Model ID: {model_id}")

    # --------------------------------------------------------
    # Find .pt files
    # --------------------------------------------------------

    pt_files = [
        file
        for file in os.listdir(EMBEDDINGS_DIR)
        if file.lower().endswith(".pt")
    ]

    pt_files.sort()

    print(f"\nFound {len(pt_files)} embedding files.")

    total_inserted = 0
    total_skipped = 0
    total_failed = 0

    # --------------------------------------------------------
    # Process each person
    # --------------------------------------------------------

    for filename in pt_files:

        path = os.path.join(EMBEDDINGS_DIR, filename)

        print("\n" + "-" * 60)
        print(f"Processing: {filename}")

        try:

            # Load .pt file
            data = torch.load(
                path,
                map_location="cpu",
                weights_only=False
            )

            person_name = data.get("person_name")

            if not person_name:
                person_name = os.path.splitext(filename)[0]

            embeddings = extract_embeddings(data)

            print(f"Person: {person_name}")
            print(f"Embeddings: {len(embeddings)}")

            # ------------------------------------------------
            # Find/create person
            # ------------------------------------------------

            person_id, created = find_or_create_person(
                cursor,
                person_name
            )

            if created:
                print("✓ Person created")
            else:
                print("✓ Person already exists")

            # ------------------------------------------------
            # Insert embeddings
            # ------------------------------------------------

            inserted_for_person = 0

            for index, embedding in enumerate(embeddings):

                source = f"{filename}#{index}"

                # Prevent duplicate import if script is run again.
                cursor.execute("""
                    SELECT 1
                    FROM xerxes.face_embeddings
                    WHERE person_id = %s
                      AND model_id = %s
                      AND source = %s
                    LIMIT 1;
                """, (
                    person_id,
                    model_id,
                    source
                ))

                if cursor.fetchone():
                    total_skipped += 1
                    continue

                # Convert Python list to pgvector format.
                vector_string = "[" + ",".join(
                    str(float(value))
                    for value in embedding
                ) + "]"

                cursor.execute("""
                    INSERT INTO xerxes.face_embeddings (
                        person_id,
                        model_id,
                        embedding,
                        source
                    )
                    VALUES (
                        %s,
                        %s,
                        %s::vector,
                        %s
                    );
                """, (
                    person_id,
                    model_id,
                    vector_string,
                    source
                ))

                inserted_for_person += 1
                total_inserted += 1

            print(f"✓ Inserted: {inserted_for_person}")

        except Exception as error:

            connection.rollback()

            print(f"✗ FAILED: {filename}")
            print(f"  Error: {error}")

            total_failed += 1

            # Reconnect after rollback so processing can continue.
            cursor.close()
            cursor = connection.cursor()

            continue

        # Commit one person at a time.
        connection.commit()

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    cursor.close()
    connection.close()

    print("\n" + "=" * 60)
    print("ENROLLMENT COMPLETE")
    print("=" * 60)

    print(f"Inserted : {total_inserted}")
    print(f"Skipped  : {total_skipped}")
    print(f"Failed   : {total_failed}")

    print("=" * 60)


if __name__ == "__main__":
    main()