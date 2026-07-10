"""GS-Playground 直播回放 —— DISCOVERSE airbot_play 抓猕猴桃放花碗 (place_kiwi_fruit)。

忠实移植 gsp 原 replay.py 的 RenderApp 表现形式：
  - 空间网格铺开的多工位（make_grid_offsets）
  - 每个工位悬浮的 GS 高保真画面平面 + 视角锥 frustum（build_frustum_mjcf）
  - 蓝色棋盘地面、第三人称广角
只把机械臂/桌面/物体/轨迹换成本仓库 airbot place_kiwi_fruit；额外加相机缓慢旋转 + 无头截图导出 mp4。

轨迹接口（后续可整体替换）:
  demo/live_demo/replay_airbot_kiwi/dof_traj.npz -> key 'dof_pos' (T,24) float32(motrixsim顺序), 'fps'
  列布局: [0:6]臂 [6:8]夹爪 [8:15]kiwi(xyz+xyzw) [15:22]bowl [22:24]抽屉。
"""
from __future__ import annotations

import argparse
import os
import time
from collections import deque
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch

os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "")

import mediapy
import motrixsim as mx
from motrixsim import SceneData, forward_kinematic
from motrixsim.render import RenderApp, RenderSettings
from gaussian_renderer import BatchSplatConfig, MtxBatchSplatRenderer

DEMO_DIR = Path(__file__).resolve().parent
ROBOT_DIR = DEMO_DIR / "assets" / "models" / "robots" / "manipulation" / "airbot_play"
XML = ROBOT_DIR / "xmls" / "airbot_kiwi_clean.xml"
GS = ROBOT_DIR / "3dgs"
TRAJ = DEMO_DIR / "replay_airbot_kiwi" / "dof_traj.npz"

BODY_GAUSSIANS = {
    "arm_base": GS / "manipulator/airbot_play/arm_base.ply",
    "link1": GS / "manipulator/airbot_play/link1.ply",
    "link2": GS / "manipulator/airbot_play/link2.ply",
    "link3": GS / "manipulator/airbot_play/link3.ply",
    "link4": GS / "manipulator/airbot_play/link4.ply",
    "link5": GS / "manipulator/airbot_play/link5.ply",
    "link6": GS / "manipulator/airbot_play/link6.ply",
    "left": GS / "manipulator/airbot_play/left.ply",
    "right": GS / "manipulator/airbot_play/right.ply",
    "kiwi": GS / "object/kiwi.ply",
    "flower_bowl": GS / "object/flower_bowl.ply",
}
BACKGROUND = GS / "scene/lab3/point_cloud.ply"


def quat_xyzw_to_matrix(q):
    x, y, z, w = np.asarray(q, dtype=np.float64)
    n = x * x + y * y + z * z + w * w
    if n < 1e-12:
        return np.eye(3, dtype=np.float32)
    s = 2.0 / n
    xx, yy, zz = x * x * s, y * y * s, z * z * s
    xy, xz, yz = x * y * s, x * z * s, y * z * s
    wx, wy, wz = w * x * s, w * y * s, w * z * s
    return np.array([[1 - yy - zz, xy - wz, xz + wy],
                     [xy + wz, 1 - xx - zz, yz - wx],
                     [xz - wy, yz + wx, 1 - xx - yy]], dtype=np.float32)


def matrix_to_quat_wxyz(mat):
    m = np.asarray(mat, dtype=np.float64)
    tr = float(np.trace(m))
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w = (m[2, 1] - m[1, 2]) / s; x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s; z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w = (m[0, 2] - m[2, 0]) / s; x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s; z = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w = (m[1, 0] - m[0, 1]) / s; x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s; z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return (q / (np.linalg.norm(q) + 1e-12)).astype(np.float32)


def build_frustum_mjcf(cam_pos, cam_x, cam_y, cam_fwd, fovy_deg, dist, aspect, tex_w, tex_h) -> str:
    """悬浮 GS 画面平面 + 视角锥（frustum 线）。移植自 replay.py。"""
    half_h = dist * np.tan(np.deg2rad(fovy_deg) * 0.5)
    half_w = half_h * aspect
    center = cam_pos + cam_fwd * dist
    c0 = center + (-cam_x * half_w) + (cam_y * half_h)
    c1 = center + (cam_x * half_w) + (cam_y * half_h)
    c2 = center + (cam_x * half_w) + (-cam_y * half_h)
    c3 = center + (-cam_x * half_w) + (-cam_y * half_h)
    q = matrix_to_quat_wxyz(np.column_stack([-cam_x, cam_y, cam_fwd]))
    quat_wxyz = f"{q[0]:.8f} {q[1]:.8f} {q[2]:.8f} {q[3]:.8f}"

    def v3(a):
        return f"{a[0]:.6f} {a[1]:.6f} {a[2]:.6f}"

    er = 0.002
    return f"""<mujoco>
  <asset>
    <texture name="gs_screen_tex" type="2d" builtin="dynamic" width="{tex_w}" height="{tex_h}" _perinstance="true"/>
    <material name="gs_screen_mat" texture="gs_screen_tex" emission="1 1 1 1" castshadow="false"/>
    <material name="frustum_edge_mat" rgba="1 1 1 1" emission="0.6 0.6 0.6 1" castshadow="false"/>
  </asset>
  <worldbody>
    <geom name="gs_screen" type="box" size="{half_w:.6f} {half_h:.6f} 0.005" pos="{v3(center)}" quat="{quat_wxyz}" material="gs_screen_mat" contype="0" conaffinity="0"/>
    <geom type="capsule" size="{er}" fromto="{v3(cam_pos)} {v3(c0)}" material="frustum_edge_mat" contype="0" conaffinity="0"/>
    <geom type="capsule" size="{er}" fromto="{v3(cam_pos)} {v3(c1)}" material="frustum_edge_mat" contype="0" conaffinity="0"/>
    <geom type="capsule" size="{er}" fromto="{v3(cam_pos)} {v3(c2)}" material="frustum_edge_mat" contype="0" conaffinity="0"/>
    <geom type="capsule" size="{er}" fromto="{v3(cam_pos)} {v3(c3)}" material="frustum_edge_mat" contype="0" conaffinity="0"/>
    <geom type="capsule" size="{er}" fromto="{v3(c0)} {v3(c1)}" material="frustum_edge_mat" contype="0" conaffinity="0"/>
    <geom type="capsule" size="{er}" fromto="{v3(c1)} {v3(c2)}" material="frustum_edge_mat" contype="0" conaffinity="0"/>
    <geom type="capsule" size="{er}" fromto="{v3(c2)} {v3(c3)}" material="frustum_edge_mat" contype="0" conaffinity="0"/>
    <geom type="capsule" size="{er}" fromto="{v3(c3)} {v3(c0)}" material="frustum_edge_mat" contype="0" conaffinity="0"/>
  </worldbody>
</mujoco>"""


def add_studio_lights(world, key_lux=2500.0, fill_lux=800.0, rim_lux=1000.0,
                      ambient=650.0, tonemap="aces", shadow=True):
    """向场景注入真实三点方向光(msd API, lux 单位)+ 环境光/SSAO/色调映射。
    根因: 原 MJCF 的 <light> 放在 <visual> 里未被 motrixsim 解析(hierarchy.lights=0),
    场景只剩平铺 ambient -> 灰暗无光泽无阴影。这里补上主/补/轮廓光。"""
    import motrixsim.msd as msd

    def dir_light(name, d, lux, col, cast):
        L = msd.Light(); L.name = name
        dd = msd.DirectionalLightDesc(); dd.illuminance = float(lux)
        L.type_ = msd.LightType.directional(dd)
        L.direction = np.asarray(d, np.float32)
        L.color = [float(c) for c in col]
        L.cast_shadows = bool(cast)
        return L

    h = world.hierarchy
    lights = list(h.lights)
    lights.append(dir_light("key",  (-0.45, -0.35, -0.82), key_lux,  (1.00, 0.97, 0.92), shadow))
    lights.append(dir_light("fill", ( 0.50,  0.32, -0.80), fill_lux, (0.82, 0.86, 1.00), False))
    lights.append(dir_light("rim",  ( 0.05,  0.72, -0.55), rim_lux,  (1.00, 0.98, 0.95), False))
    h.lights = lights
    try:
        world.hierarchy = h
    except Exception:
        pass

    v = world.visual
    al = v.ambient_light
    al.brightness = float(ambient)
    al.color = [0.55, 0.56, 0.60]
    v.ambient_light = al
    try:
        v.ssao = True
    except Exception:
        pass
    if tonemap == "aces":
        try:
            tm = v.tonemapping
            tm.method = msd.ToneMappingMethod.Aces
            v.tonemapping = tm
        except Exception:
            pass
    try:
        world.visual = v
    except Exception:
        pass
    return world


def load_demo_model(gs_cam_id, gs_w, gs_h, frustum_dist, frustum_lift=0.0, frustum_fwd=0.0, lighting=None):
    scene = mx.msd.from_file(XML.as_posix())
    if lighting is not None:
        add_studio_lights(scene, **lighting)
    camera = scene.hierarchy.cameras[int(gs_cam_id)]
    cam_pos = np.asarray(camera.position, dtype=np.float32)
    cam_rot = quat_xyzw_to_matrix(np.asarray(camera.orientation, dtype=np.float32))
    # 视角锥(悬浮画面)整体微调: 竖直抬升 lift + 沿相机前向水平分量前移 fwd
    # -> 浮在机械臂上方并略偏斜下前方, 避免戳进臂/桌(穿模), 兼顾整体协调
    cam_fwd_h = (-cam_rot[:, 2]).astype(np.float32).copy(); cam_fwd_h[2] = 0.0
    nrm = float(np.linalg.norm(cam_fwd_h))
    if nrm > 1e-6:
        cam_fwd_h /= nrm
    cam_pos = cam_pos + np.array([0.0, 0.0, float(frustum_lift)], dtype=np.float32) + cam_fwd_h * float(frustum_fwd)
    frustum = mx.msd.from_str(build_frustum_mjcf(
        cam_pos=cam_pos, cam_x=cam_rot[:, 0], cam_y=cam_rot[:, 1], cam_fwd=-cam_rot[:, 2],
        fovy_deg=float(camera.fovy), dist=float(frustum_dist),
        aspect=float(gs_w) / float(gs_h), tex_w=int(gs_w), tex_h=int(gs_h)))
    scene.attach(frustum)
    return scene.build()


def build_gs_renderer(model, B):
    g = {k: v.as_posix() for k, v in BODY_GAUSSIANS.items()}
    return MtxBatchSplatRenderer(BatchSplatConfig(body_gaussians=g, background_ply=None, minibatch=B), model)


def build_bg_renderer(model, B):
    return MtxBatchSplatRenderer(BatchSplatConfig(body_gaussians={}, background_ply=BACKGROUND.as_posix(), minibatch=B), model)


def get_camera_pose(model, data, cam_id):
    cam = model.cameras[int(cam_id)]
    pose = np.asarray(cam.get_pose(data), dtype=np.float32)
    if pose.ndim == 1:
        pose = pose[None, :]
    if pose.ndim >= 3:
        pose = pose.reshape(pose.shape[0], -1, pose.shape[-1])[:, 0, :]
    pos = pose[:, :3].astype(np.float32)
    quat = pose[:, 3:7].astype(np.float32)
    quat /= np.linalg.norm(quat, axis=1, keepdims=True) + 1e-12
    return pos, quat, float(getattr(cam, "fovy", 45.0))


def render_gs_frame(gs_r, bg_r, bg_imgs, model, data, cam_id, H, W):
    forward_kinematic(model, data)
    lp = model.get_link_poses(data)
    bpos = lp[..., :3]; bquat = lp[..., 3:7]
    cpos, cquat, fovy = get_camera_pose(model, data, cam_id)
    cxmat = np.stack([quat_xyzw_to_matrix(q) for q in cquat], axis=0)
    dev = gs_r.device
    cpos_t = torch.from_numpy(cpos[:, None, :]).to(device=dev, dtype=torch.float32)
    cxmat_t = torch.from_numpy(cxmat[:, None, :, :]).to(device=dev, dtype=torch.float32)
    fovy_np = np.full((cpos.shape[0], 1), fovy, dtype=np.float32)
    if bg_imgs is None:
        bg_gsb = bg_r.batch_update_gaussians(bpos, bquat)
        bg_imgs, _ = bg_r.batch_env_render(bg_gsb, cpos_t, cxmat_t, int(H), int(W), fovy_np)
    gsb = gs_r.batch_update_gaussians(bpos, bquat)
    rgb_t, _ = gs_r.batch_env_render(gsb, cpos_t, cxmat_t, int(H), int(W), fovy_np, bg_imgs=bg_imgs)
    rgb = rgb_t.detach().cpu().numpy() if isinstance(rgb_t, torch.Tensor) else np.asarray(rgb_t)
    if rgb.ndim == 5 and rgb.shape[2] == 3:
        rgb = np.transpose(rgb, (0, 1, 3, 4, 2))
    if rgb.ndim == 5 and rgb.shape[1] == 1:
        rgb = rgb.squeeze(1)
    if rgb.ndim == 4 and rgb.shape[1] == 3:
        rgb = np.transpose(rgb, (0, 2, 3, 1))
    if rgb.ndim == 5:
        rgb = rgb[:, 0]
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8), bg_imgs


def make_grid_offsets(B, spacing=2.0):
    cols = int(np.ceil(np.sqrt(B)))
    rows = int(np.ceil(B / cols))
    sx = 1.25 * float(spacing); sy = float(spacing)
    x0 = 0.5 * (cols - 1) * sx; y0 = 0.5 * (rows - 1) * sy
    return [[(i % cols) * sx - x0, y0 - (i // cols) * sy, 0.0] for i in range(B)]


def orbit_pose(center, radius, height, angle_deg):
    """绕 center 的第三人称环绕相机位姿 (pos + quat_wxyz)。"""
    a = np.deg2rad(angle_deg)
    eye = np.array([center[0] + radius * np.cos(a),
                    center[1] + radius * np.sin(a),
                    center[2] + height], dtype=np.float64)
    fwd = center - eye; fwd /= np.linalg.norm(fwd) + 1e-12
    world_up = np.array([0, 0, 1.0])
    right = np.cross(fwd, world_up); right /= np.linalg.norm(right) + 1e-12
    up = np.cross(right, fwd)
    # 相机坐标: x=right, y=up, z=-fwd
    R = np.column_stack([right, up, -fwd])
    q = matrix_to_quat_wxyz(R)
    return eye.astype(np.float32), q


def resolve_render_settings(args):
    """按 --quality/--fast 组装 motrixsim RenderSettings(开阴影/SSAO/SSGI 提升精致度)。None=用默认。"""
    mode = getattr(args, "quality", "quality")
    if mode == "off":
        return None
    if mode == "quality":
        return RenderSettings.quality()
    # custom: 阴影+SSAO 打底(SSGI 较吃性能可选)
    return RenderSettings(
        simplify_render_mesh=False, enable_shadow=True, enable_ssao=True,
        enable_oit=False, share_lights_between_envs=True, enable_ssgi=False)


def launch_render(render, model, B, offsets, rs):
    """带/不带 render_settings 启动(旧版 motrixsim 传 None 会报错,故分支)。"""
    if rs is not None:
        render.launch(model, batch=B, render_offset=offsets, render_settings=rs)
    else:
        render.launch(model, batch=B, render_offset=offsets)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=64, help="工位数(默认64=8×8);16=4×4")
    ap.add_argument("--seconds", type=float, default=5.5)
    ap.add_argument("--gs_cam_id", type=int, default=0, help="0=eye_side")
    ap.add_argument("--gs_w", type=int, default=320)
    ap.add_argument("--gs_h", type=int, default=240)
    ap.add_argument("--frustum_dist", type=float, default=0.32, help="视角锥/GS平面离相机距离(大=画面平面更大)")
    ap.add_argument("--frustum_lift", type=float, default=0.38, help="视角锥竖直抬升(浮在机械臂上方,避免穿模)")
    ap.add_argument("--frustum_fwd", type=float, default=-0.05, help="视角锥沿相机前向水平位移(负=远离机械臂,避免穿模)")
    ap.add_argument("--spacing", type=float, default=2.0)
    ap.add_argument("--warmup", type=int, default=70, help="正式录制前空跑帧数,让窗口尺寸稳定")
    ap.add_argument("--orbit_deg", type=float, default=30.0, help="全程相机环绕角度(拖动旋转幅度)")
    ap.add_argument("--cam_radius", type=float, default=-1, help="相机到阵列中心水平距离(-1=自动)")
    ap.add_argument("--cam_height", type=float, default=-1, help="相机高度(-1=自动, 越小越平)")
    ap.add_argument("--settle", type=int, default=12, help="每帧截图前额外sync次数,让阴影/SSAO收敛消抖")
    ap.add_argument("--temporal", type=int, default=3, help="导出时时序中值滤波窗口(奇数,1=关闭),消除残余闪烁")
    ap.add_argument("--stagger", dest="stagger", action="store_true", default=True)
    ap.add_argument("--no-stagger", dest="stagger", action="store_false")
    ap.add_argument("--shot_dir", type=str, default=str(DEMO_DIR / "shot_airbot_kiwi"))
    ap.add_argument("--out", type=str, default=str(DEMO_DIR / "airbot_kiwi_grid.mp4"))
    ap.add_argument("--assemble_only", action="store_true",
                    help="跳过渲染，仅把 shot_dir 里的 PNG 组装成 mp4（RenderApp 退出会崩，故分两步）")
    ap.add_argument("--live", action="store_true",
                    help="实时交互 demo：开窗口按 fps 循环播放轨迹，鼠标自由控制视角，自行录屏；不截图不拼接")
    ap.add_argument("--quality", choices=["quality", "custom", "off"], default="quality",
                    help="渲染质量: quality=阴影+SSAO+SSGI(最精致,默认) custom=阴影+SSAO off=关(最快/最平)")
    ap.add_argument("--key_lux", type=float, default=2500.0, help="主光照度(lux),越大越亮越有高光")
    ap.add_argument("--fill_lux", type=float, default=800.0, help="补光照度(lux),压暗部")
    ap.add_argument("--rim_lux", type=float, default=1000.0, help="轮廓光照度(lux),边缘反光")
    ap.add_argument("--ambient", type=float, default=650.0, help="全局环境光亮度(越大越平越亮)")
    ap.add_argument("--tonemap", choices=["none", "aces"], default="aces", help="色调映射: none=线性 aces=电影感(高光柔和对比强)")
    ap.add_argument("--no-shadow", dest="key_shadow", action="store_false", default=True, help="关主光阴影")
    ap.add_argument("--loop", dest="loop", action="store_true", default=True, help="[--live] 循环播放轨迹")
    ap.add_argument("--no-loop", dest="loop", action="store_false")
    ap.add_argument("--speed", type=float, default=1.0, help="[--live] 播放速度倍率(1=原速)")
    args = ap.parse_args()
    rsettings = resolve_render_settings(args)

    # 仅组装（独立进程，避开 RenderApp 退出崩溃）
    if args.assemble_only:
        from PIL import Image as _Img
        from collections import Counter
        shot_dir = Path(args.shot_dir)
        files = sorted(shot_dir.glob("frame_*.png"))
        traj = np.load(TRAJ.as_posix())
        fps = int(traj["fps"])
        # 统一尺寸：RenderApp 窗口尺寸会逐帧横跳(闪帧主因)，全部 resize 到众数尺寸
        sizes = Counter(_Img.open(f).size for f in files)  # (w,h)
        target_wh = sizes.most_common(1)[0][0]
        print(f"帧尺寸分布={dict(sizes)} -> 统一到 {target_wh}", flush=True)
        frames = []
        for f in files:
            im = _Img.open(f).convert("RGB")
            if im.size != target_wh:
                im = im.resize(target_wh, _Img.LANCZOS)
            frames.append(np.ascontiguousarray(np.asarray(im)))
        # 时序中值滤波：消除残余帧间闪烁，机械臂连续运动因平滑而保留
        w = max(1, int(args.temporal))
        if w >= 3 and w % 2 == 1 and len(frames) >= w:
            arr = np.stack(frames).astype(np.uint8)
            half = w // 2
            out = np.empty_like(arr)
            for i in range(len(arr)):
                lo = max(0, i - half); hi = min(len(arr), i + half + 1)
                out[i] = np.median(arr[lo:hi], axis=0).astype(np.uint8)
            frames = [out[i] for i in range(len(out))]
            print(f"已应用时序中值滤波(窗口={w})消闪", flush=True)
        mediapy.write_video(args.out, frames, fps=fps)
        print(f"完成! mp4 -> {args.out}  ({len(frames)} 帧, {len(frames)/fps:.2f}s)", flush=True)
        return

    B, H, W = args.batch, args.gs_h, args.gs_w
    traj = np.load(TRAJ.as_posix())
    dof = traj["dof_pos"].astype(np.float32)
    T = len(dof); fps = int(traj["fps"])
    # 时长上限=轨迹长度：不外推，避免循环绕回造成的跳变(闪帧根因)
    n_frames = min(int(round(args.seconds * fps)), T)
    phase = np.asarray([(i * T) // B for i in range(B)] if (args.stagger and B > 1) else [0] * B, dtype=np.int64)

    lighting = dict(key_lux=args.key_lux, fill_lux=args.fill_lux, rim_lux=args.rim_lux,
                    ambient=args.ambient, tonemap=args.tonemap, shadow=args.key_shadow)
    model = load_demo_model(args.gs_cam_id, args.gs_w, args.gs_h, args.frustum_dist, args.frustum_lift, args.frustum_fwd, lighting=lighting)
    # 干净场景 dof=22(无抽屉)，轨迹是 24 维 -> 切到模型 dof 数
    ndof = model.num_dof_pos
    if dof.shape[1] > ndof:
        dof = dof[:, :ndof]
    data = SceneData(model, batch=(B,))
    data.set_dof_pos(dof[phase % T], model)
    forward_kinematic(model, data)

    gs_r = build_gs_renderer(model, B)
    bg_r = build_bg_renderer(model, B)
    bg_imgs = None

    offsets = make_grid_offsets(B, spacing=float(args.spacing))

    # ── 实时交互 demo：开窗口按 fps 循环播放轨迹，鼠标自由控制视角，自行录屏（不截图/不拼接）──
    if args.live:
        print(f"[实时] 批量={B} fps={fps} 轨迹={T}帧 网格={len(offsets)} 速度x{args.speed} 循环={args.loop} "
              f"视锥(dist={args.frustum_dist} lift={args.frustum_lift} fwd={args.frustum_fwd})", flush=True)
        print("首帧渲染中（首次编译 CUDA 核约1-2分钟）...", flush=True)
        with RenderApp() as render:
            launch_render(render, model, B, offsets, rsettings)
            render.sync(data)
            gs_tex = render.get_texture_image("gs_screen_tex")
            gs_u8, bg_imgs = render_gs_frame(gs_r, bg_r, bg_imgs, model, data, args.gs_cam_id, H, W)
            gs_tex.pixels = np.ascontiguousarray(gs_u8[0] if B == 1 else gs_u8)
            render.sync(data)
            print("=" * 62, flush=True)
            print("★ 实时 demo 运行中：鼠标拖动=旋转视角  滚轮=缩放  (按键以窗口实际为准)", flush=True)
            print("★ 用你的录屏软件录制这个窗口即可；关闭窗口退出。", flush=True)
            print("=" * 62, flush=True)
            frame_dt = 1.0 / max(1e-6, fps * max(0.01, args.speed))
            frame_id = 0
            next_at = time.perf_counter() + frame_dt
            while not render.is_closed:
                now = time.perf_counter()
                if now >= next_at:
                    idx = (frame_id + phase) % T          # 各工位相位错开,循环绕回
                    data.set_dof_pos(dof[idx], model)
                    gs_u8, bg_imgs = render_gs_frame(gs_r, bg_r, bg_imgs, model, data, args.gs_cam_id, H, W)
                    gs_tex.pixels = np.ascontiguousarray(gs_u8[0] if B == 1 else gs_u8)
                    frame_id = (frame_id + 1) if (frame_id + 1 < T) else (0 if args.loop else T - 1)
                    next_at = now + frame_dt
                render.sync(data)                          # 每轮同步,保持窗口交互流畅
        print("实时 demo 已退出。", flush=True)
        return

    xs = [o[0] for o in offsets]; ys = [o[1] for o in offsets]
    grid_center = np.array([float(np.mean(xs)), float(np.mean(ys)), 0.78], dtype=np.float64)  # 桌面高度
    span = max(1.0, (np.ptp(xs) + np.ptp(ys)))
    # 低角度第三人称：靠近 + 很低，像示例那样往远处延伸（近处机械臂大、远处递退）
    radius = args.cam_radius if args.cam_radius > 0 else span * 0.62 + 3.0
    height = args.cam_height if args.cam_height > 0 else 1.4

    shot_dir = Path(args.shot_dir); shot_dir.mkdir(parents=True, exist_ok=True)
    for old in shot_dir.glob("frame_*.png"):
        old.unlink()

    print(f"批量={B} 时长={args.seconds}s fps={fps} 帧数={n_frames} 网格={len(offsets)} 环绕={args.orbit_deg}deg", flush=True)
    print("首帧渲染中（首次编译 CUDA 核约1-2分钟）...", flush=True)

    capture_tasks = deque()
    saved = 0

    with RenderApp() as render:
        # render_settings 由 --quality 决定(quality=阴影+SSAO+SSGI); 帧间时序抖动在导出时用时序滤波消除(见 assemble)。
        launch_render(render, model, B, offsets, rsettings)
        render.sync(data)
        rcam = render.get_camera(0)
        gs_tex = render.get_texture_image("gs_screen_tex")
        # 首帧 GS
        gs_u8, bg_imgs = render_gs_frame(gs_r, bg_r, bg_imgs, model, data, args.gs_cam_id, H, W)
        gs_tex.pixels = np.ascontiguousarray(gs_u8[0] if B == 1 else gs_u8)
        render.sync(data)

        # 窗口预热：开头窗口会从初始尺寸 resize 到最终尺寸(前~50帧尺寸不稳)。
        # 先空跑若干帧 + 丢弃截图，等窗口尺寸稳定后再正式录制，避免尺寸横跳/丢开头轨迹。
        warm_wh = None
        for _ in range(int(args.warmup)):
            render.sync(data)
            if rcam is not None:
                tk = rcam.capture()
                for _ in range(240):
                    if tk.state != "pending":
                        break
                    render.sync(data)
                im = tk.take_image()
                if im is not None:
                    warm_wh = getattr(im, "size", None) or getattr(im, "shape", None)
        print(f"窗口预热完成，稳定尺寸={warm_wh}", flush=True)

        def capture_sync(idx):
            """同步截图：先多 sync 让 shadow/SSAO 等时序效果收敛(消抖)，再等截图完成保存。"""
            nonlocal saved
            if rcam is None:
                return
            for _ in range(max(0, args.settle)):
                render.sync(data)      # 让屏幕空间时序效果收敛到稳定态
            task = rcam.capture()
            for _ in range(240):
                if task.state != "pending":
                    break
                render.sync(data)
            img = task.take_image()
            if img is not None:
                img.save_to_disk(str(shot_dir / f"frame_{idx:06d}.png"))
                saved += 1

        for t in range(n_frames):
            # 相机环绕（拖动旋转效果）
            ang = -90.0 + (args.orbit_deg * (t / max(1, n_frames - 1)) - args.orbit_deg * 0.5)
            eye, q = orbit_pose(grid_center, radius, height, ang)
            try:
                render.system_camera.pose = np.concatenate([eye, q]).astype(np.float32)
            except Exception:
                pass

            # clamp 而非 wrap：相位错开但绝不绕回(绕回=轨迹末瞬跳回首=闪帧)
            idx = np.clip(t + phase, 0, T - 1)
            data.set_dof_pos(dof[idx], model)
            gs_u8, bg_imgs = render_gs_frame(gs_r, bg_r, bg_imgs, model, data, args.gs_cam_id, H, W)
            gs_tex.pixels = np.ascontiguousarray(gs_u8[0] if B == 1 else gs_u8)
            render.sync(data)          # 把该帧状态推给渲染器
            render.sync(data)          # 再同步一次确保纹理/位姿已生效
            capture_sync(t)            # 同步截图这一帧
            if t == 0:
                print(f"首帧完成", flush=True)
            elif t % 20 == 0:
                print(f"  已渲染 {t}/{n_frames}", flush=True)

    print(f"截图完成: {saved} 帧 -> {shot_dir}", flush=True)
    print("提示: RenderApp 退出可能崩溃(无害)，请用 --assemble_only 组装 mp4", flush=True)


if __name__ == "__main__":
    main()
