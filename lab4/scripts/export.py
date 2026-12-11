from pathlib import Path

import numpy as np


def _prepare_mesh(depth_map: np.ndarray, dimensions: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """
    Преобразование 2D карты глубины в 3D mesh с учётом маски фона (глубина == 0).
    Возвращает ДВУСТОРОННИЕ грани с корректной ориентацией (Y направлен вверх).
    """
    height, width = dimensions

    # 1. Маска валидных точек
    valid_mask = (depth_map != 0.0) & ~np.isnan(depth_map)
    flat_mask = valid_mask.flatten()

    # 2. Карта новых индексов вершин
    new_indices = np.full(flat_mask.size, -1, dtype=np.int32)
    new_indices[flat_mask] = np.arange(np.sum(flat_mask))

    # 3. Массив вершин
    y, x = np.mgrid[0:height, 0:width]

    y_inverted = (height - 1) - y

    vertices = np.column_stack(
        (
            x.flatten()[flat_mask],
            y_inverted.flatten()[flat_mask],  # Используем инвертированный Y
            depth_map.flatten()[flat_mask],
        )
    )

    # 4. Индексы квадов (используем оригинальные индексы для корректной топологии)
    i_idx = np.arange(0, (height - 1) * width)
    valid_mask_quads = (i_idx % width) != (width - 1)
    i_idx = i_idx[valid_mask_quads]

    v0 = i_idx
    v1 = i_idx + 1
    v2 = i_idx + width
    v3 = i_idx + width + 1

    idx0 = new_indices[v0]
    idx1 = new_indices[v1]
    idx2 = new_indices[v2]
    idx3 = new_indices[v3]

    # 5. Фильтрация квадов
    valid_quads = (idx0 != -1) & (idx1 != -1) & (idx2 != -1) & (idx3 != -1)
    idx0 = idx0[valid_quads]
    idx1 = idx1[valid_quads]
    idx2 = idx2[valid_quads]
    idx3 = idx3[valid_quads]

    # 6. Собираем "передние" треугольники
    num_quads = len(idx0)
    faces_front = np.empty((num_quads * 2, 3), dtype=np.int32)

    faces_front[0::2, 0] = idx0
    faces_front[0::2, 1] = idx1
    faces_front[0::2, 2] = idx2

    faces_front[1::2, 0] = idx1
    faces_front[1::2, 1] = idx3
    faces_front[1::2, 2] = idx2

    # 7. Двусторонние грани
    faces_back = faces_front[:, ::-1]
    faces = np.vstack([faces_front, faces_back])

    return vertices, faces


def export_to_obj(depth_map: np.ndarray, dimensions: tuple, file_path: Path) -> None:
    """Экспорт карты глубины в формат Wavefront .obj"""
    vertices, faces = _prepare_mesh(depth_map, dimensions)

    with open(file_path, "w") as f:
        f.write("# OBJ file generated from depth map\n")
        np.savetxt(f, vertices, fmt="v %.6f %.6f %.6f")
        np.savetxt(f, faces + 1, fmt="f %d %d %d")


def export_to_ply(depth_map: np.ndarray, dimensions: tuple, file_path: Path) -> None:
    """Экспорт карты глубины в формат Stanford .ply (ASCII)"""
    vertices, faces = _prepare_mesh(depth_map, dimensions)
    num_vertices = len(vertices)
    num_faces = len(faces)

    with open(file_path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {num_vertices}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write(f"element face {num_faces}\n")
        f.write("property list uchar int vertex_indices\n")
        f.write("end_header\n")

        np.savetxt(f, vertices, fmt="%.6f %.6f %.6f")
        face_data = np.column_stack((np.full(num_faces, 3, dtype=np.int32), faces))
        np.savetxt(f, face_data, fmt="%d %d %d %d")


def export_to_vrml(depth_map: np.ndarray, dimensions: tuple, file_path: Path) -> None:
    """Экспорт карты глубины в формат VRML 2.0 (.vrml / .wrl)"""
    vertices, faces = _prepare_mesh(depth_map, dimensions)

    with open(file_path, "w") as f:
        f.write("#VRML V2.0 utf8\n\n")
        f.write("Shape {\n")

        # ⭐ КЛЮЧЕВОЕ ИЗМЕНЕНИЕ: явное описание материала
        # emissiveColor даёт базовую видимость даже без внешнего света,
        # diffuseColor отвечает за реакцию на освещение,
        # ambientIntensity смягчает тени.
        f.write("  appearance Appearance {\n")
        f.write("    material Material {\n")
        f.write("      diffuseColor 0.75 0.75 0.85\n")
        f.write("      ambientIntensity 0.4\n")
        f.write("      emissiveColor 0.1 0.1 0.15\n")
        f.write("      shininess 0.2\n")
        f.write("    }\n")
        f.write("  }\n")

        f.write("  geometry IndexedFaceSet {\n")
        # ⭐ solid FALSE отключает backface culling на уровне VRML-движка
        f.write("    solid FALSE\n")
        # creaseAngle сглаживает нормали между соседними гранями
        f.write("    creaseAngle 0.5\n")
        f.write("    coord Coordinate {\n")
        f.write("      point [\n")

        np.savetxt(f, vertices, fmt="        %.6f %.6f %.6f,")

        f.write("      ]\n")
        f.write("    }\n")
        f.write("    coordIndex [\n")

        faces_with_minus = np.column_stack((faces, np.full(len(faces), -1, dtype=np.int32)))
        np.savetxt(f, faces_with_minus, fmt="      %d, %d, %d, %d")

        f.write("    ]\n")
        f.write("  }\n")
        f.write("}\n")
