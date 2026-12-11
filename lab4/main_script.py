from pathlib import Path

import json5

from scripts.read_depth_map import read_depth_map
from scripts.visualisation import visualize


if __name__ == "__main__":
    # Чтение файла конфигурации
    with open("lab4/config.json5", encoding="utf8") as json_file:
        config = json5.load(json_file)

    INPUT_PATH = Path(config["input"]["path"])
    OUTPUT_FORMAT = config["output"]["format"]
    OUTPUT_PATH = Path(config["output"]["path"] + OUTPUT_FORMAT)
    REFLECTION_MODEL = config["reflection_model"]
    LIGHT_YAGAMI = tuple(config["light_direction"].values())
    CAMERA_POSITION = tuple(config["camera_position"].values())
    OBJECT_COLOR = tuple(config["object_color"].values())

    # Чтение карты глубины
    depth_map, shape = read_depth_map(INPUT_PATH)

    # Запуск
    visualize(
        depth_map=depth_map,
        dimensions=shape,
        camera_position=CAMERA_POSITION,
        object_color=OBJECT_COLOR,
        light_direction=LIGHT_YAGAMI,
        model=REFLECTION_MODEL,
    )

    # export
    match OUTPUT_FORMAT:
        case ".vrml":
            from scripts.export import export_to_vrml

            export_to_vrml(depth_map, shape, OUTPUT_PATH)
        case ".obj":
            from scripts.export import export_to_obj

            export_to_obj(depth_map, shape, OUTPUT_PATH)
        case ".ply":
            from scripts.export import export_to_ply

            export_to_ply(depth_map, shape, OUTPUT_PATH)
        case _:
            raise ValueError("Incorrect export format")
