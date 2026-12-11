import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from scripts.prepare_model import prepare_model


def visualize(
    depth_map,
    dimensions,
    camera_position,
    object_color=(0.3, 0.65, 0.9),
    light_direction=(0.3, 0.5, 1.0),
    model="lambert",
    scale_xy=1.0,
    scale_z=1.0,
):
    # Подготавливаем геометрию, нормали и цвета
    model_data = prepare_model(
        depth_map=depth_map,
        dimensions=dimensions,
        camera_position=camera_position,
        object_color=object_color,
        light_direction=light_direction,
        model=model,
        scale_xy=scale_xy,
        scale_z=scale_z,
    )

    vertices = model_data["vertices"]
    faces = model_data["faces"]
    colors = model_data["colors"]

    # Получаем координаты треугольников
    triangles = vertices[faces]

    # Создаём фигуру
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")

    # Добавляем полигональную модель
    mesh = Poly3DCollection(triangles, facecolors=colors, edgecolors="none", antialiased=True)

    ax.add_collection3d(mesh)

    # Устанавливаем границы координатных осей
    min_bounds = vertices.min(axis=0)
    max_bounds = vertices.max(axis=0)

    ax.set_xlim(min_bounds[0], max_bounds[0])
    ax.set_ylim(min_bounds[1], max_bounds[1])
    ax.set_zlim(min_bounds[2], max_bounds[2])

    # Сохраняем пропорции модели
    ranges = max_bounds - min_bounds
    ranges[ranges == 0] = 1e-6

    ax.set_box_aspect(ranges)

    # Определяем ракурс камеры
    camera = np.asarray(camera_position, dtype=float)
    direction = camera - vertices.mean(axis=0)

    distance = np.linalg.norm(direction)

    if distance > 1e-12:
        elevation = np.degrees(np.arcsin(direction[2] / distance))

        azimuth = np.degrees(np.arctan2(direction[1], direction[0]))

        ax.view_init(elev=elevation, azim=azimuth)

    # Подписи осей
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

    plt.tight_layout()
    plt.show()
