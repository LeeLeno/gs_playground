# AirBot Play · 抓猕猴桃放花碗 —— GS-Playground 实时演示

把 gs_playground 原 `replay.py`(Franka Panda)移植为 DISCOVERSE 的 **airbot_play** 机械臂执行
**place_kiwi_fruit**(猕猴桃 → 花碗)任务,忠实保留 gsp 的表现形式:空间网格铺开的多工位、
每工位悬浮的 3DGS 高保真画面 + 视角锥 frustum、瓷砖地面 + 三点布光的第三人称展示。

## 运行(实时交互 · 自行录屏)

```bash
cd /home/lee3/gs_playground
env -u WAYLAND_DISPLAY WINIT_UNIX_BACKEND=x11 DISPLAY=:1 MUJOCO_GL=glfw \
  PATH=/home/lee3/gs_playground/.venv/bin:$PATH \
  .venv/bin/python -u demo/live_demo/replay_airbot_kiwi.py --live --batch 64
```

- 起窗后 **鼠标拖动旋转视角、滚轮缩放**,自己找角度后用录屏软件录制该窗口;关闭窗口退出。
- 首次启动会编译 gsplat CUDA 核,约 1–2 分钟。
- 依赖:gsp `.venv` 里需有 `ninja`(在 `.venv/bin`,故 PATH 要包含它)+ `huggingface_hub`。

> ⚠️ **DISPLAY 号会变**:用 `DISPLAY=:N xdpyinfo` 探测哪个可用(常见 `:0` / `:1`)。
> 报 `XOpenDisplayFailed` 就换另一个号。

## 常用参数(均有默认,直接跑即上图效果)

| 参数 | 默认 | 说明 |
|---|---|---|
| `--batch` | 64 | 工位数(8×8)。`16`=4×4,`9`/`4` 更少 |
| `--speed` | 1.0 | 播放速度倍率。`0.7` 放慢好录 |
| `--quality` | quality | `quality`=阴影+SSAO+SSGI(最精致) / `off`=最快最平 |
| `--tonemap` | aces | `aces`=电影感(高光柔和对比强) / `none`=线性 |
| `--key_lux` `--ambient` | 2500 / 650 | 主光照度、环境光亮度(调明暗) |
| `--frustum_dist/lift/fwd` | 0.32/0.38/-0.05 | 悬浮视角锥的大小/抬升/前后(+fwd 朝臂会穿模) |
| `--no-shadow` | — | 关主光阴影 |

## 离线导出 mp4(可选,非默认交付方式)

`--live` 是实时录屏路径。若想离线导出 mp4(相机不可交互控制,为系统自由相机):
```bash
# 1) 渲染逐帧 PNG
... replay_airbot_kiwi.py --batch 16 --seconds 6 --shot_dir <dir> --out <out.mp4>
# 2) 组装(RenderApp 退出会崩,故分两步)
... replay_airbot_kiwi.py --assemble_only --shot_dir <dir> --out <out.mp4>
```

## 轨迹替换 / 重新生成

- 轨迹文件:`replay_airbot_kiwi/dof_traj.npz`,key `dof_pos` 形状 `(T,24)` float32(motrixsim 顺序)+ `fps`。
  列布局:`[0:6]`臂 `[6:8]`夹爪 `[8:15]`kiwi(xyz+xyzw) `[15:22]`bowl `[22:24]`抽屉。
  **只要列布局不变**,换掉这个 npz + 重跑即可播放新动作。
- 当前是"占位"轨迹(走了动作但未真抓起猕猴桃)。要换成一段成功抓取:
  在 DISCOVERSE 仓库运行 `examples/tasks_airbot_play/repro_kiwi_traj.py` 生成
  `data/repro_kiwi/qpos_traj.npz`,对 `8:15` 与 `15:22` 两段四元数做 **wxyz→xyzw** 重排后
  存为本目录的 `dof_traj.npz`。

## 资产

`assets/models/robots/manipulation/airbot_play/` 为自包含场景:
- `xmls/airbot_kiwi_clean.xml` —— 合并清洗后的 motrixsim 场景(含地砖材质 + 三点布光注入点)
- `meshes/**` —— 机械臂/物体网格 + 贴图,`meshes/scene/floor_tile.png` 为无缝瓷砖地面
- `3dgs/**` —— 各连杆/物体/场景的 3DGS ply(悬浮画面用)
