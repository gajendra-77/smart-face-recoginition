import numpy as np
from deepface import DeepFace

MODEL_NAME = "Facenet512"


def create_face_embedding(image_rgb):

    image_bgr = image_rgb[:, :, ::-1].copy()

    results = DeepFace.represent(
        img_path=image_bgr,
        model_name=MODEL_NAME,
        detector_backend="opencv",
        enforce_detection=True,
        align=True
    )

    if len(results) != 1:
        raise ValueError("Please upload an image with exactly one face.")

    return results[0]["embedding"]


def cosine_distance(vector_a, vector_b):

    a = np.asarray(vector_a, dtype=np.float32)
    b = np.asarray(vector_b, dtype=np.float32)

    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        raise ValueError("Invalid embedding.")

    similarity = float(np.dot(a, b) / denominator)

    return 1.0 - similarity


def find_matching_person(
    query_embedding,
    registered_people,
    threshold=0.30
):

    best_person = None
    best_distance = float("inf")

    for person in registered_people:

        distance = cosine_distance(
            query_embedding,
            person["embedding"]
        )

        if distance < best_distance:
            best_distance = distance
            best_person = person

    if best_person is not None and best_distance <= threshold:
        return best_person, best_distance

    return None, best_distance