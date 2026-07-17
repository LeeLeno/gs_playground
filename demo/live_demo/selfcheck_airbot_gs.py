"""airbot GS 渲染单帧自检：验证 DISCOVERSE 的 ply 能正确绑定到转换后的 motrixsim body。
渲染轨迹首帧+中间帧，存 png。复用 replay.py 的渲染逻辑但换 airbot 资产。
"""
import os
from pathlib import Path

import numpy as np
import torch
import mediapy
import motrixsim as mx
from motrixsim import SceneData, forward_kinematic
from gaussian_renderer import BatchSplatConfig, MtxBatchSplatRenderer

# 全部相对本文件定位，换机器/clone 后无需改路径（与 replay_airbot_kiwi.py 同款约定）
DEMO_DIR = Path(__file__).resolve().parent
ROOT = (DEMO_DIR / "assets" / "models" / "robots" / "manipulation" / "airbot_play").as_posix()
XML = f"{ROOT}/xmls/airbot_kiwi.xml"
GS = f"{ROOT}/3dgs"
TRAJ = (DEMO_DIR / "replay_airbot_kiwi" / "dof_traj.npz").as_posix()
OUT_DIR = DEMO_DIR / "shot_airbot_kiwi"


def quat_xyzw_to_matrix(q):
    x, y, z, w = np.asarray(q, dtype=np.float64)
    n = x*x+y*y+z*z+w*w
    if n < 1e-12:
        return np.eye(3, dtype=np.float32)
    s = 2.0/n
    xx, yy, zz = x*x*s, y*y*s, z*z*s
    xy, xz, yz = x*y*s, x*z*s, y*z*s
    wx, wy, wz = w*x*s, w*y*s, w*z*s
    return np.array([[1-yy-zz, xy-wz, xz+wy],
                     [xy+wz, 1-xx-zz, yz-wx],
                     [xz-wy, yz+wx, 1-xx-yy]], dtype=np.float32)


def main():
    scene = mx.msd.from_file(XML)
    model = scene.build()

    # 可动 body -> ply 绑定（机械臂各 link + 物体）
    body_gaussians = {
        "arm_base": f"{GS}/manipulator/airbot_play/arm_base.ply",
        "link1": f"{GS}/manipulator/airbot_play/link1.ply",
        "link2": f"{GS}/manipulator/airbot_play/link2.ply",
        "link3": f"{GS}/manipulator/airbot_play/link3.ply",
        "link4": f"{GS}/manipulator/airbot_play/link4.ply",
        "link5": f"{GS}/manipulator/airbot_play/link5.ply",
        "link6": f"{GS}/manipulator/airbot_play/link6.ply",
        "left": f"{GS}/manipulator/airbot_play/left.ply",
        "right": f"{GS}/manipulator/airbot_play/right.ply",
        "kiwi": f"{GS}/object/kiwi.ply",
        "flower_bowl": f"{GS}/object/flower_bowl.ply",
        "drawer_1": f"{GS}/hinge/drawer_1.ply",
        "drawer_2": f"{GS}/hinge/drawer_2.ply",
    }
    bg = f"{GS}/scene/lab3/point_cloud.ply"

    B = 1
    data = SceneData(model, batch=(B,))
    traj = np.load(TRAJ)
    dof = traj["dof_pos"]
    data.set_dof_pos(dof[0][None, :], model)
    forward_kinematic(model, data)

    gs = MtxBatchSplatRenderer(BatchSplatConfig(body_gaussians=body_gaussians, background_ply=None, minibatch=B), model)
    bgr = MtxBatchSplatRenderer(BatchSplatConfig(body_gaussians={}, background_ply=bg, minibatch=B), model)

    H, W = 480, 640
    cam_id = 0  # eye_side
    device = gs.device

    def render(frame):
        data.set_dof_pos(dof[frame][None, :], model)
        forward_kinematic(model, data)
        lp = model.get_link_poses(data)
        bpos = lp[..., :3]
        bquat = lp[..., 3:7]
        cam = model.cameras[cam_id]
        pose = np.asarray(cam.get_pose(data), dtype=np.float32)
        if pose.ndim == 1:
            pose = pose[None, :]
        cpos = pose[:, :3]
        cquat = pose[:, 3:7]
        cquat = cquat/(np.linalg.norm(cquat, axis=1, keepdims=True)+1e-12)
        cxmat = np.stack([quat_xyzw_to_matrix(q) for q in cquat], axis=0)
        fovy = float(getattr(cam, "fovy", 45.0))
        cpos_t = torch.from_numpy(cpos[:, None, :]).to(device=device, dtype=torch.float32)
        cxmat_t = torch.from_numpy(cxmat[:, None, :, :]).to(device=device, dtype=torch.float32)
        fovy_np = np.full((cpos.shape[0], 1), fovy, dtype=np.float32)
        bg_imgs, _ = bgr.batch_env_render(bgr.batch_update_gaussians(bpos, bquat), cpos_t, cxmat_t, H, W, fovy_np)
        gsb = gs.batch_update_gaussians(bpos, bquat)
        rgb_t, _ = gs.batch_env_render(gsb, cpos_t, cxmat_t, H, W, fovy_np, bg_imgs=bg_imgs)
        rgb = rgb_t.detach().cpu().numpy() if isinstance(rgb_t, torch.Tensor) else np.asarray(rgb_t)
        while rgb.ndim > 3:
            rgb = rgb[0]
        if rgb.shape[0] == 3:
            rgb = np.transpose(rgb, (1, 2, 0))
        return (np.clip(rgb, 0, 1)*255).astype(np.uint8)

    print("首帧 GS 渲染中（首次加载 CUDA 核约 1 分钟）...", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    T = len(dof)
    for name, fi in [("first", 0), ("mid", T//2), ("last", T-1)]:
        img = render(fi)
        out = (OUT_DIR / f"selfcheck_{name}.png").as_posix()
        mediapy.write_image(out, img)
        print(f"存 {out}  shape={img.shape}", flush=True)
    print("SELFCHECK_DONE", flush=True)


if __name__ == "__main__":
    main()
