
import numpy as np
from deepface import DeepFace

MODEL_NAME = "Facenet512"

# Conservative starting settings.
# These values must be validated using your own test images.
DEFAULT_THRESHOLD = 0.25
DEFAULT_MIN_MARGIN = 0.05


def create_face_embedding(image_rgb):

    if image_rgb is None or image_rgb.ndim != 3:
        raise ValueError("Invalid image. Please upload a valid face image.")

    image_bgr = image_rgb[:, :, ::-1].copy()

    results = DeepFace.represent(
        img_path=image_bgr,
        model_name=MODEL_NAME,
        detector_backend="opencv",
        enforce_detection=True,
        align=True
    )

    if len(results) != 1:
        raise ValueError(
            "Please upload an image containing exactly one face."
        )

    embedding = results[0]["embedding"]

    if not embedding:
        raise ValueError("Could not generate face embedding.")

    return embedding


def cosine_distance(vector_a, vector_b):

    a = np.asarray(vector_a, dtype=np.float32)
    b = np.asarray(vector_b, dtype=np.float32)

    if a.shape != b.shape:
        raise ValueError("Face embeddings have different dimensions.")

    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        raise ValueError("Invalid face embedding.")

    similarity = float(np.dot(a, b) / denominator)

    # Protect against small floating-point rounding errors.
    similarity = np.clip(similarity, -1.0, 1.0)

    return float(1.0 - similarity)


def find_matching_person(
    query_embedding,
    registered_people,
    threshold=DEFAULT_THRESHOLD,
    min_margin=DEFAULT_MIN_MARGIN
):

    if not registered_people:
        return None, float("inf")

    matches = []

    for person in registered_people:

        try:
            distance = cosine_distance(
                query_embedding,
                person["embedding"]
            )

            if np.isfinite(distance):
                matches.append((distance, person))

        except (ValueError, TypeError, KeyError):
            continue

    if not matches:
        return None, float("inf")

    # Sort from smallest distance to largest distance.
    matches.sort(key=lambda item: item[0])

    best_distance, best_person = matches[0]

    # Reject if the closest match is outside the threshold.
    if best_distance > threshold:
        return None, best_distance

    # If multiple registered people exist, check ambiguity.
    if len(matches) >= 2:

        second_best_distance = matches[1][0]

        margin = second_best_distance - best_distance

        # Reject when the best match is not sufficiently
        # distinguishable from the second-best match.
        if margin < min_margin:
            return None, best_distance

    return best_person, best_distance
