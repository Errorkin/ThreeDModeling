import numpy as np


def build_mesh(depth_map: list[tuple[float]], dimensions: tuple[int, int], scale_xy=1.0, scale_z=1.0):
    height, width = dimensions
    depth = np.asarray(depth_map, dtype=float)

    if depth.shape != (height, width):
        raise ValueError("Размер карты глубины не совпадает с dimensions")

    valid = np.isfinite(depth) & (depth != 0)

    vertices = np.zeros((height, width, 3), dtype=float)

    x = (np.arange(width) - (width - 1) / 2) * scale_xy
    y = ((height - 1) / 2 - np.arange(height)) * scale_xy

    xx, yy = np.meshgrid(x, y)

    vertices[:, :, 0] = xx
    vertices[:, :, 1] = yy
    vertices[:, :, 2] = depth * scale_z

    # Индексы существующих вершин
    indices = np.full((height, width), -1, dtype=int)

    indices[valid] = np.arange(np.count_nonzero(valid))

    vertex_array = vertices[valid]

    faces = []

    for row in range(height - 1):
        for col in range(width - 1):
            # Четыре вершины текущей ячейки
            a = indices[row, col]
            b = indices[row, col + 1]
            c = indices[row + 1, col]
            d = indices[row + 1, col + 1]

            # Первый треугольник
            if a >= 0 and c >= 0 and d >= 0:
                faces.append([a, c, d])

            # Второй треугольник
            if a >= 0 and d >= 0 and b >= 0:
                faces.append([a, d, b])

    return vertex_array, np.asarray(faces, dtype=int)
