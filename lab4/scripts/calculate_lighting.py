import numpy as np

from scripts.normalisation import normalize


def calculate_lighting(model, normal, light, view, base_color):
    N = normalize(normal)
    L = normalize(light)
    V = normalize(view)

    color = np.asarray(base_color, dtype=float)

    ndotl = max(np.dot(N, L), 0.0)
    ndotv = max(np.dot(N, V), 0.0)

    ambient = 0.18

    # Модель Ламберта
    if model == "lambert":
        intensity = ambient + 0.82 * ndotl

        return np.clip(color * intensity, 0, 1)

    # Модель Фонга-Блинна
    elif model == "blinn_phong":
        H = normalize(L + V)

        diffuse = 0.75 * ndotl

        specular = 0.0

        if ndotl > 0 and ndotv > 0:
            specular = 0.4 * max(np.dot(N, H), 0.0) ** 48

        result = color * (ambient + diffuse) + specular

        return np.clip(result, 0, 1)

    # Модель Торренса-Сперроу
    elif model == "torrance_sparrow":
        if ndotl <= 0 or ndotv <= 0:
            return np.clip(color * ambient, 0, 1)

        H = normalize(L + V)

        ndoth = max(np.dot(N, H), 0.0)
        vdoth = max(np.dot(V, H), 0.0)

        # Параметры материала
        roughness = 0.45
        alpha = roughness**2

        # GGX: распределение микрофасеток
        alpha2 = alpha**2

        denominator = (ndoth**2 * (alpha2 - 1) + 1) ** 2

        D = alpha2 / (np.pi * denominator + 1e-9)

        # Геометрическая функция Smith-Schlick
        k = (roughness + 1) ** 2 / 8

        Gv = ndotv / (ndotv * (1 - k) + k)
        Gl = ndotl / (ndotl * (1 - k) + k)

        G = Gv * Gl

        # Приближение Френеля Шлика
        F0 = 0.04

        F = F0 + (1 - F0) * (1 - vdoth) ** 5

        # Зеркальная составляющая
        specular = D * G * F / (4 * ndotv * ndotl + 1e-9)

        # Диффузная составляющая
        diffuse = color * (1 - F) / np.pi

        result = color * ambient + ndotl * (diffuse + specular)

        return np.clip(result, 0, 1)

    else:
        raise ValueError(f"Неизвестная модель: {model}")
