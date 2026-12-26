"""The camera in front of the cell. On a real line this would be a webcam on the AI machine."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

from .engine import SCENE

WIDTH, HEIGHT = 128, 80


class Camera:
    def __init__(self, name: str = "policy", width: int = WIDTH, height: int = HEIGHT,
                 pretty: bool = False):  # fmt: skip
        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        self.data = mujoco.MjData(self.model)
        self.name = name
        self.renderer = mujoco.Renderer(self.model, height, width)
        self.options = mujoco.MjvOption()
        self.shadows = pretty
        if not pretty:  # the simple collision shapes render 30 times faster than the full meshes
            self.options.geomgroup[2] = 0
            self.options.geomgroup[3] = 1

    def shoot(self, qpos: np.ndarray) -> np.ndarray:
        self.data.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)
        self.renderer.update_scene(self.data, self.name, self.options)
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = self.shadows
        return self.renderer.render()
