import numpy as np


def normalize(vector):
    length = np.linalg.norm(vector)

    if length < 1e-12:
        return np.zeros_like(vector)

    return vector / length


def calculate_normals(vertices, faces, camera_position):
    normals = []
    view_directions = []
    centers = []

    camera = np.asarray(camera_position, dtype=float)

    for face in faces:
        p1, p2, p3 = vertices[face]

        normal = np.cross(p2 - p1, p3 - p1)

        normal = normalize(normal)

        center = (p1 + p2 + p3) / 3

        view = normalize(camera - center)

        # Нормаль должна смотреть в сторону наблюдателя
        if np.dot(normal, view) < 0:
            normal = -normal

        normals.append(normal)
        view_directions.append(view)
        centers.append(center)

    return (np.asarray(normals), np.asarray(view_directions), np.asarray(centers))
