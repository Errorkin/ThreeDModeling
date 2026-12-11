import numpy as np

from scripts.calculate_lighting import calculate_lighting
from scripts.build_mesh import build_mesh
from scripts.normalisation import calculate_normals, normalize


def prepare_model(
    depth_map,
    dimensions,
    camera_position,
    object_color=(0.3, 0.65, 0.9),
    light_direction=(0.3, 0.5, 1.0),
    model="lambert",
    scale_xy=1.0,
    scale_z=1.0,
):
    # Построение геометрии
    vertices, faces = build_mesh(depth_map, dimensions, scale_xy, scale_z)

    # Расчёт нормалей и направлений наблюдения
    normals, view_directions, _ = calculate_normals(vertices, faces, camera_position)

    light = normalize(np.asarray(light_direction, dtype=float))
    base_color = np.asarray(object_color, dtype=float)

    # Расчёт цвета каждой грани
    colors = np.array(
        [calculate_lighting(model, normals[i], light, view_directions[i], base_color) for i in range(len(faces))]
    )

    return {"vertices": vertices, "faces": faces, "normals": normals, "colors": colors}
