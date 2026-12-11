import struct
from pathlib import Path

import numpy as np


def read_depth_map(filename: Path | str):
    """
    Чтение бинарной карты глубины.

    Формат файла:
    1. Height (double, 8 байт)
    2. Width  (double, 8 байт)
    3. Массив Height * Width значений double
    """

    with open(filename, "rb") as file:
        # Читаем заголовок
        header = file.read(16)
        height, width = map(int, struct.unpack("<dd", header))

        # Читаем массив глубин
        depth_map = np.fromfile(file, dtype="<f8")

    # Преобразуем в двумерную матрицу
    depth_map = depth_map.reshape((height, width))

    return depth_map, depth_map.shape


if __name__ == "__main__":
    pass
