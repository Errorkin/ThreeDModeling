from pathlib import Path


def export_to_vrml(out_path: Path, vertices, normals, colors, indices):
    """
    Экспорт трехмерной модели в VRML 2.0.

    vertices - координаты вершин (N, 3)
    normals  - нормали вершин (N, 3)
    colors   - цвета вершин (N, 3)
    indices  - индексы треугольников
    """

    indices = indices.reshape(-1, 3)

    if not (len(vertices) == len(normals) == len(colors)):
        raise ValueError("Размеры массивов вершин, нормалей и цветов не совпадают")

    if indices.size == 0:
        raise ValueError("Нет треугольников для экспорта")

    if indices.min() < 0 or indices.max() >= len(vertices):
        raise ValueError("Обнаружены некорректные индексы вершин")

    with open(out_path, "w", encoding="utf-8") as file:
        # Заголовок VRML
        file.write("#VRML V2.0 utf8\n\n")
        file.write("Shape {\n")

        # Настройка внешнего вида
        file.write("    appearance Appearance {\n")
        file.write("        material Material {\n")
        file.write("            diffuseColor 1.0 1.0 1.0\n")
        file.write("            ambientIntensity 0.3\n")
        file.write("            specularColor 0.3 0.3 0.3\n")
        file.write("            shininess 0.5\n")
        file.write("        }\n")
        file.write("    }\n\n")

        file.write("    geometry IndexedFaceSet {\n")

        # Координаты вершин
        file.write("        coord Coordinate {\n")
        file.write("            point [\n")

        for i, vertex in enumerate(vertices):
            x, y, z = vertex
            comma = "," if i < len(vertices) - 1 else ""
            file.write(f"                {x:.20g} {y:.20g} {z:.20g}{comma}\n")

        file.write("            ]\n")
        file.write("        }\n\n")

        # Индексы треугольников
        file.write("        coordIndex [\n")

        for i, triangle in enumerate(indices):
            a, b, c = triangle
            comma = "," if i < len(indices) - 1 else ""
            file.write(f"            {a}, {b}, {c}, -1{comma}\n")

        file.write("        ]\n\n")

        # Цвета вершин
        file.write("        color Color {\n")
        file.write("            color [\n")

        for i, color in enumerate(colors):
            r, g, b = color
            comma = "," if i < len(colors) - 1 else ""
            file.write(f"                {r:.20g} {g:.20g} {b:.20g}{comma}\n")

        file.write("            ]\n")
        file.write("        }\n\n")

        # Нормали вершин
        file.write("        normal Normal {\n")
        file.write("            vector [\n")

        for i, normal in enumerate(normals):
            nx, ny, nz = normal

            comma = "," if i < len(normals) - 1 else ""

            file.write(f"                {nx:.20g} {ny:.20g} {nz:.20g}{comma}\n")

        file.write("            ]\n")
        file.write("        }\n\n")

        # Параметры поверхности
        file.write("        colorPerVertex TRUE\n")
        file.write("        normalPerVertex TRUE\n")

        # Открытая поверхность: разрешаем просмотр с обеих сторон
        file.write("        solid FALSE\n")

        # Сглаживание освещения
        file.write("        creaseAngle 0.8\n")

        file.write("    }\n")
        file.write("}\n")


if __name__ == "__main__":
    pass
