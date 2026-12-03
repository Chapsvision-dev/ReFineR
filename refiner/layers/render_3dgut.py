import time
from typing import Dict, List

import torch
import numpy as np
from scipy.spatial.transform import Rotation as R
from omegaconf import OmegaConf

def load_3dgut_plugin(conf):
    from setup_3dgut import setup_3dgut
    return setup_3dgut(conf)

from refiner.camera.camera import Camera
from refiner.layers.gaussian_model import GaussianModel, Renderer

def RGB2SH(rgb):
    C0 = 0.28209479177387814
    return (rgb - 0.5) / C0

class _Autograd(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        tracer_wrapper,
        frame_id,
        n_active_features,
        ray_ori,
        ray_dir,
        mog_pos,
        mog_rot,
        mog_scl,
        mog_dns,
        mog_sph,
        sensor_params,
        poses,
    ):
        particle_density = torch.concat(
            [mog_pos, mog_dns, mog_rot, mog_scl, torch.zeros_like(mog_dns)], dim=1
        ).contiguous()
        particle_radiance = mog_sph.contiguous()

        ray_time = (
            torch.ones(
                (ray_ori.shape[0], ray_ori.shape[1], ray_ori.shape[2], 1), device=ray_ori.device, dtype=torch.long
            )
            * 0
        )
        t = time.time()
        ray_radiance_density, ray_hit_distance, ray_hit_count, mog_visibility = tracer_wrapper.trace(
            frame_id,
            n_active_features,
            particle_density,
            particle_radiance,
            ray_ori.contiguous(),
            ray_dir.contiguous(),
            ray_time.contiguous(),
            sensor_params,
            0,
            1,
            poses[0],
            poses[1],
        )

        ctx.save_for_backward(
            ray_ori,
            ray_dir,
            ray_time,
            ray_radiance_density,
            ray_hit_distance,
            particle_density,
            particle_radiance,
        )

        ctx.frame_id = frame_id
        ctx.n_active_features = n_active_features
        ctx.sensor_params = sensor_params
        ctx.poses = poses
        ctx.tracer_wrapper = tracer_wrapper

        return (
            ray_radiance_density,
            ray_hit_distance,
            ray_hit_count,
            mog_visibility,
        )

    @staticmethod
    def backward(
        ctx,
        ray_radiance_density_grd,
        ray_hit_distance_grd,
        ray_hit_count_grd_UNUSED,
        mog_visibility_grd_UNUSED,
    ):
        (
            ray_ori,
            ray_dir,
            ray_time,
            ray_radiance_density,
            ray_hit_distance,
            particle_density,
            particle_radiance,
        ) = ctx.saved_tensors

        frame_id = ctx.frame_id
        n_active_features = ctx.n_active_features
        sensor_params = ctx.sensor_params
        poses = ctx.poses
        t = time.time()
        particle_density_grd, particle_radiance_grd, ray_ori_grd, ray_dir_grd = ctx.tracer_wrapper.trace_bwd(
            frame_id,
            n_active_features,
            particle_density,
            particle_radiance,
            ray_ori,
            ray_dir,
            ray_time,
            sensor_params,
            0,
            1,
            poses[0],
            poses[1],
            ray_radiance_density,
            ray_radiance_density_grd,
            ray_hit_distance,
            ray_hit_distance_grd,
        )
        mog_pos_grd, mog_dns_grd, mog_rot_grd, mog_scl_grd, _ = torch.split(
            particle_density_grd, [3, 1, 4, 3, 1], dim=1
        )
        mog_sph_grd = particle_radiance_grd

        return (
            None,  # tracer_wrapper
            None,  # frame_id
            None,  # n_active_features
            ray_ori_grd.contiguous(),
            ray_dir_grd.contiguous(),
            mog_pos_grd.contiguous(),
            mog_rot_grd.contiguous(),
            mog_scl_grd.contiguous(),
            mog_dns_grd.contiguous(),
            mog_sph_grd.contiguous(),
            None,  # sensor_params
            None,  # sensor_poses
        )

def format_pose(extr):
    transl = extr[:3, 3]
    rot = extr[:3, :3]

    rot_quat = R.from_matrix(rot).as_quat()
    rot_quat = torch.tensor(rot_quat, dtype = torch.float32)
    transl = torch.tensor(transl, dtype = torch.float32)
    return torch.hstack([transl.cpu(), rot_quat.cpu()])

class Renderer3DGUT(Renderer):
    def __init__(self, conf: Dict, render_channels: List[str] = []):
        super(Renderer3DGUT, self).__init__(render_channels)

        self.conf = conf
        self._3dgut_plugin = load_3dgut_plugin(self.conf)
        self._max_channels = 3
        self._fixed_features_size = True

    def render(
        self,
        gaussians: GaussianModel,
        camera: Camera
    ):
        tracer_wrapper = self._3dgut_plugin.SplatRaster(OmegaConf.to_container(self.conf))
        
        # Params 
        focal = np.array([camera.intrinsics.fx.detach().cpu().numpy(), camera.intrinsics.fy.detach().cpu().numpy()], dtype=np.float32)
        principal = np.array([camera.intrinsics.cx.detach().cpu().numpy(), camera.intrinsics.cy.detach().cpu().numpy()], dtype=np.float32)
        res = np.array([camera.intrinsics.W, camera.intrinsics.H], dtype=np.int64)

        dist = camera.distortion.params.detach().cpu().item()
        sensor = self._3dgut_plugin.fromDivisionPinholeCameraModelParameters(
            resolution=res,
            shutter_type= self._3dgut_plugin.ShutterType.GLOBAL,
            near_far = [camera.intrinsics.near, camera.intrinsics.far], 
            principal_point=principal,
            focal_length=focal,
            division_coeff= dist
        )
        

        poses = format_pose(camera.extrinsics.rescaled_view_matrix.detach().cpu().numpy())

        rays_o, rays_d = camera.rays
        rays_shape = (1, camera.intrinsics.H, camera.intrinsics.W, 3)
        rays_o, rays_d = rays_o.reshape(rays_shape), rays_d.reshape(rays_shape)
        rays_o.to(non_blocking=True)
        rays_d.to(non_blocking=True)

        features = self.prepare_features(gaussians)
        # Render
        (
            pred_rgba,
            pred_dist,
            hits_count,
            _,
        ) = _Autograd.apply(
            tracer_wrapper,
            0,
            0,
            rays_o.contiguous(),
            rays_d.contiguous(),
            gaussians.get_rescaled_xyz.contiguous(), # Maybe use the base scale here as this is done for the MonoGS renderer
            gaussians.get_rotation.contiguous(),
            gaussians.get_scaling.contiguous(),
            gaussians.get_opacity.contiguous(),
            RGB2SH(features).contiguous(),
            sensor,
            [poses, poses],
        )
        pred_rgba = torch.moveaxis(pred_rgba, -1, 0)

        pred_rgb = pred_rgba[:len(self.feat_channels)].contiguous()
        pred_opacity = pred_rgba[[-1]].contiguous() # H x W x 1
        color = torch.zeros_like(pred_opacity)

        pred_rgb = pred_rgb + color * (1.0 - pred_opacity)

        render_pkg = {
            "render": pred_rgb,
            "depth": pred_dist,
            "opacity": pred_opacity[0],
            "n_touched": hits_count,
        }

        return self.post_process(render_pkg, camera)