import numpy as np
import glfw
from OpenGL.GL import (
    glEnable,
    glColorMaterial,
    glShadeModel,
    glClearColor,
    glMaterialf,
    glClear,
    glViewport,
    glMatrixMode,
    glLoadIdentity,
    glTranslatef,
    glRotatef,
    glEnableClientState,
    glDisableClientState,
    glVertexPointer,
    glNormalPointer,
    glColorPointer,
    glDrawElements,
    GL_DEPTH_TEST,
    GL_LIGHTING,
    GL_LIGHT0,
    GL_COLOR_MATERIAL,
    GL_NORMALIZE,
    GL_FRONT_AND_BACK,
    GL_AMBIENT_AND_DIFFUSE,
    GL_SMOOTH,
    glLightfv,
    GL_AMBIENT,
    GL_DIFFUSE,
    glMaterialfv,
    GL_SPECULAR,
    GL_SHININESS,
    GL_COLOR_BUFFER_BIT,
    GL_DEPTH_BUFFER_BIT,
    GL_PROJECTION,
    GL_MODELVIEW,
    GL_POSITION,
    GL_VERTEX_ARRAY,
    GL_NORMAL_ARRAY,
    GL_COLOR_ARRAY,
    GL_FLOAT,
    GL_TRIANGLES,
    GL_UNSIGNED_INT,
)
from OpenGL.GLU import gluPerspective


def create_mesh(depth_map):
    height, width = depth_map.shape

    # Масштаб глубины
    Z_SCALE = 1.0

    # Создаем координатную сетку
    rows, cols = np.indices((height, width))

    # Координаты вершин
    x = cols.astype(np.float32) - (width - 1) / 2
    y = (height - 1) / 2 - rows
    z = depth_map.astype(np.float32) * Z_SCALE

    # Объединяем координаты в массив вершин
    vertices = np.stack((x, y, z), axis=-1)
    vertices = vertices.reshape(-1, 3)

    # Маска существующих точек
    valid = depth_map != 0

    # Индексы всех вершин
    vertex_ids = np.arange(height * width, dtype=np.uint32).reshape(height, width)

    # Четыре вершины каждой ячейки
    a = vertex_ids[:-1, :-1]
    b = vertex_ids[:-1, 1:]
    c = vertex_ids[1:, :-1]
    d = vertex_ids[1:, 1:]

    # Первый треугольник: A, C, B
    mask1 = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:]
    triangles1 = np.stack((a[mask1], c[mask1], b[mask1]), axis=1)

    # Второй треугольник: B, C, D
    mask2 = valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
    triangles2 = np.stack((b[mask2], c[mask2], d[mask2]), axis=1)

    # Объединяем треугольники
    triangles = np.concatenate((triangles1, triangles2), axis=0)

    p0 = vertices[triangles[:, 0]]
    p1 = vertices[triangles[:, 1]]
    p2 = vertices[triangles[:, 2]]

    face_normals = np.cross(p1 - p0, p2 - p0)

    normals = np.zeros_like(vertices)

    # Накапливаем нормали соседних треугольников
    np.add.at(normals, triangles.reshape(-1), np.repeat(face_normals, 3, axis=0))

    # Нормализуем векторы
    lengths = np.linalg.norm(normals, axis=1)

    np.divide(normals, lengths[:, None], out=normals, where=lengths[:, None] > 0)

    # ======================================
    # Цветовая окраска поверхности
    # ======================================

    max_depth = depth_map.max()

    t = np.clip(depth_map.reshape(-1).astype(np.float32) / max_depth, 0, 1)
    colors = np.stack((0.15 + 0.75 * t, 0.25 + 0.55 * (1 - np.abs(2 * t - 1)), 0.85 - 0.70 * t), axis=1).astype(
        np.float32
    )

    return vertices, normals, colors, triangles.reshape(-1)


def init_opengl():
    if not glfw.init():
        raise RuntimeError("Не удалось инициализировать GLFW")

    # Запрашиваем контекст OpenGL 2.1
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 2)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 1)

    window = glfw.create_window(1200, 800, "3D Depth Map Viewer", None, None)

    if not window:
        glfw.terminate()
        raise RuntimeError("Не удалось создать окно OpenGL")

    glfw.make_context_current(window)
    glfw.swap_interval(1)

    glEnable(GL_DEPTH_TEST)
    glEnable(GL_LIGHTING)
    glEnable(GL_LIGHT0)
    glEnable(GL_COLOR_MATERIAL)
    glEnable(GL_NORMALIZE)

    glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)

    glShadeModel(GL_SMOOTH)

    glClearColor(0.08, 0.08, 0.10, 1.0)

    glLightfv(GL_LIGHT0, GL_AMBIENT, (0.3, 0.3, 0.3, 1.0))

    glLightfv(GL_LIGHT0, GL_DIFFUSE, (0.9, 0.9, 0.9, 1.0))

    glMaterialfv(GL_FRONT_AND_BACK, GL_SPECULAR, (0.3, 0.3, 0.3, 1.0))

    glMaterialf(GL_FRONT_AND_BACK, GL_SHININESS, 32.0)

    return window


def render_model(window, vertices, normals, colors, indices, max_depth, shape):
    height, width = shape

    # Начальные параметры камеры
    rotation_x = 25.0
    rotation_y = -35.0

    camera_distance = max(width, height, max_depth * 0.5) * 2.5

    last_time = glfw.get_time()

    while not glfw.window_should_close(window):
        current_time = glfw.get_time()
        delta_time = min(current_time - last_time, 0.1)
        last_time = current_time

        # Управление клавиатурой
        if glfw.get_key(window, glfw.KEY_ESCAPE) == glfw.PRESS:
            break

        if glfw.get_key(window, glfw.KEY_A) == glfw.PRESS:
            rotation_y -= 60 * delta_time

        if glfw.get_key(window, glfw.KEY_D) == glfw.PRESS:
            rotation_y += 60 * delta_time

        if glfw.get_key(window, glfw.KEY_W) == glfw.PRESS:
            rotation_x -= 60 * delta_time

        if glfw.get_key(window, glfw.KEY_S) == glfw.PRESS:
            rotation_x += 60 * delta_time

        if glfw.get_key(window, glfw.KEY_UP) == glfw.PRESS:
            camera_distance *= np.exp(-delta_time)

        if glfw.get_key(window, glfw.KEY_DOWN) == glfw.PRESS:
            camera_distance *= np.exp(delta_time)

        camera_distance = np.clip(camera_distance, 100, 5000)

        # Очищаем экран
        glClear(int(GL_COLOR_BUFFER_BIT) | int(GL_DEPTH_BUFFER_BIT))

        # Настройка проекции
        window_width, window_height = glfw.get_framebuffer_size(window)

        glViewport(0, 0, window_width, window_height)

        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()

        gluPerspective(45.0, window_width / max(window_height, 1), 1.0, 10000.0)

        # Настройка камеры
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()

        glTranslatef(0, 0, -camera_distance)

        glRotatef(rotation_x, 1, 0, 0)
        glRotatef(rotation_y, 0, 1, 0)

        # Центрируем поверхность по глубине
        glTranslatef(0, 0, -max_depth * 0.5)

        # Источник света
        glLightfv(GL_LIGHT0, GL_POSITION, (0.5, 0.8, 1.0, 0.0))

        # Передаем массивы вершин в OpenGL
        glEnableClientState(GL_VERTEX_ARRAY)
        glEnableClientState(GL_NORMAL_ARRAY)
        glEnableClientState(GL_COLOR_ARRAY)

        glVertexPointer(3, GL_FLOAT, 0, vertices)

        glNormalPointer(GL_FLOAT, 0, normals)

        glColorPointer(3, GL_FLOAT, 0, colors)

        # Отображаем треугольники
        glDrawElements(GL_TRIANGLES, len(indices), GL_UNSIGNED_INT, indices)

        glDisableClientState(GL_VERTEX_ARRAY)
        glDisableClientState(GL_NORMAL_ARRAY)
        glDisableClientState(GL_COLOR_ARRAY)

        glfw.swap_buffers(window)
        glfw.poll_events()
