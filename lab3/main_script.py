from pathlib import Path

import glfw

from scripts.read_depth_map import read_depth_map
from scripts.visualisation import create_mesh, init_opengl, render_model
from scripts.export_to_vrlm import export_to_vrml


INPUT_DEEP_MAP_PATH = Path("lab3/data/input/DepthMap_2.dat")
OUTPUT_DEEP_MAP_PATH = Path("lab3/data/output/DepthMap_2.vrml")


if __name__ == "__main__":
    depth_map, shape = read_depth_map(INPUT_DEEP_MAP_PATH)
    vertices, normals, colors, indices = create_mesh(depth_map)
    window = init_opengl()

    try:
        render_model(
            window=window,
            vertices=vertices,
            normals=normals,
            colors=colors,
            indices=indices,
            max_depth=depth_map.max(),
            shape=shape,
        )

        export_to_vrml(
            out_path=OUTPUT_DEEP_MAP_PATH,
            vertices=vertices,
            normals=normals,
            colors=colors,
            indices=indices,
        )
    finally:
        glfw.destroy_window(window)
        glfw.terminate()
