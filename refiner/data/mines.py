from typing import List, Dict, Any
import logging
from pathlib import Path
import yaml
import glob
import os

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

import numpy as np
import torch
from PIL import Image

from refiner.utils.constants import CHANNELS, CHANNELS_GROUPS
from refiner.utils.named_tensor import NamedTensor
from refiner.data.point_image_dataset import PointImageDataset, Frame, read_camera
from refiner.data.ply import read_ply

class Mines(PointImageDataset):
    def __init__(self, set: str = "", scene: str = "", set_args: Dict[str, Any] = {}, **kwargs):
        self._scene = scene
        self.set = "Mines"

        default_cameras = ["Olympus_image", "Insta_image", "Nikon_image", "Pixel_image"]
        self._cameras = set_args["camera"] if "camera" in set_args else default_cameras
        if not isinstance(self._cameras, list): 
            self._cameras = [self._cameras]
        self._lidar = set_args["lidar"] if "lidar" in set_args else "FARO"
        self._calib = set_args["calib"] if "calib" in set_args else "Calibration_1"

        self._online_normals = False
        self._pc_online_gray = True
    
        self._pc_channels_mapping = {
            CHANNELS.reflectivity_base: "intensity",
            CHANNELS.red_base: "red",
            CHANNELS.green_base: "green",
            CHANNELS.blue_base: "blue",
            CHANNELS.normals_base_x: "nx",
            CHANNELS.normals_base_y: "ny",
            CHANNELS.normals_base_z: "nz"}

        super(Mines, self).__init__(**kwargs)

    def _pc_intensity_custom(self, intensity: torch.Tensor) -> torch.Tensor:
        intensity = torch.maximum(intensity, torch.tensor(85.))
        return intensity

    @property
    def scene(self) -> str:
        return self._scene

    @property
    def name(self) -> str:
        return "Mines"

    def _read_eval(self, frame: Frame) -> torch.Tensor:
        scene_path = self.path / frame.scene
        img_name = Path(frame.img_fn).stem
        cam_path = Path(frame.img_fn).parents[1]
        points_path = scene_path / "FARO" / "targets.txt"
        
        pixels_path = cam_path / "keypoints"
        ksizes = [int(f) for f in os.listdir(pixels_path) if os.path.isdir(pixels_path / f)]
        ksizes.sort()
        pixels_path = pixels_path / str(ksizes[0]) / f'{img_name}.txt'

        matches_path =  cam_path / "matching" / f"{img_name}.txt"

        points = np.loadtxt(points_path).reshape(-1, 3)
        pixels = np.loadtxt(pixels_path).reshape(-1, 2)
        matching = np.loadtxt(matches_path).astype(np.int32)

        points = points[matching[:, 1]]
        pixels = pixels[matching[:, 0]]

        points = torch.tensor(points, dtype = self.dtype, device = self.device)
        for i in [0, 1]:
            pixels[:, i] = pixels[:, i] * frame.size[i]
        pixels = torch.tensor(pixels, dtype = self.dtype, device = self.device)
        eval_pc = torch.concatenate([points, pixels], dim = 1)
        names = CHANNELS_GROUPS.xyz + CHANNELS_GROUPS.img_xy
        eval_pc = NamedTensor(eval_pc, names, 1)

        return eval_pc

    def _read_pc(
        self, scene: str, names: List[str]
    ) -> NamedTensor:
        scene_path = self.path / scene

        # Loading LiDAR point cloud
        pc_path = scene_path / "FARO" / "pc.ply"
        pc = read_ply(pc_path)
        pc = np.stack([pc[f] for f in names], axis=1)

        pc = torch.tensor(pc, device=self._process_device, dtype=self.dtype)
        pc = NamedTensor(pc, names, channel_dim=1)

        logger.info(f"Loaded point cloud {pc_path}")
        return pc
    
    def _load_data(self):
        set_path = self.path

        # Loading Camera data
        (
            self.poses,
            self.intrs,
            self.sizes,
            self.imgs,
            self.dists,
            self.scenes,
            self.groups,
        ) = ([], [], [], [], [], [], [])
        calibs = glob.glob("Calibration_*", root_dir=self.path)
        scenes = [s for s in os.listdir(set_path) if s not in calibs]
        scenes.sort()

        pidx = idx = 0
        for scene in scenes:
            if self.scene != "" and self.scene != scene:
                continue
            scene = str(scene)
            for camera in self._cameras:
                pidx = idx
                camera = str(camera)
                scene_path = set_path / scene / camera
                calib_path = self.path / self._calib / camera / "calibration_DIV.yaml"

                with open(calib_path, "r") as f:
                    intr = yaml.safe_load(f)
                    size = intr["size"]
                    dist = intr["dist"]
                    intr = np.array(intr["intr"])
    
                # Loading cameras
                img_path = scene_path / "images"
                cam_path = scene_path / "registration" / "colmap"
                match_path = scene_path / "matching"
                images = [i for i in os.listdir(img_path) if not os.path.isdir(img_path / i)]
                images.sort()

                for img in images:
                    img_name = img.split(".")[0]

                    # Check for camera and matching: 
                    reg_path = cam_path / f"{img_name}.yaml"
                    mat_path= match_path / f"{img_name}.txt"
                    if not os.path.exists(reg_path) or not os.path.exists(mat_path):
                        continue

                    self.imgs.append(img_path / img)

                    cam = read_camera(cam_path / f"{img_name}.yaml")
                    self.poses.append(np.array(cam["extr"]))
                    self.intrs.append(intr)
                    self.sizes.append(size)
                    self.dists.append([dist[0]])
                    self.scenes.append(scene)
                    idx += 1

                self.groups += [[i] for i in range(pidx, idx)]

        self.poses = torch.tensor(
            np.stack(self.poses, axis=0), device=self._process_device, dtype=self.dtype
        )
        self.intrs = torch.tensor(
            np.stack(self.intrs, axis=0), device=self._process_device, dtype=self.dtype
        )
        self.dists = torch.tensor(
            np.stack(self.dists, axis=0), device=self._process_device, dtype=self.dtype
        )
        self.sizes = np.stack(self.sizes, axis=0)

    def _read_img(self, frame: Frame, names: List[str]) -> NamedTensor:
        names = self.img_raw_loading_channels if not names else names

        img, channels = self._read_img_precomp(frame, names)

        if any([c in names for c in CHANNELS_GROUPS.colors_base]):
            col_img = Image.open(frame.img_fn)
            col_img = np.array(col_img)
            img.append(col_img)
            channels += [c for c in CHANNELS_GROUPS.colors_base]

        img = np.concatenate(img, axis=2)
        img = torch.tensor(img, device=self._process_device, dtype=self.dtype)
        img = NamedTensor(img, channels, 2)
        img = img.subtensor(names)
        logger.info(f"Loaded image {frame.img_fn}")
        return img