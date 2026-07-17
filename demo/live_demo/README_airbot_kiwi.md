# AirBot Play · 抓猕猴桃放花碗 —— GS-Playground 实时演示

DISCOVERSE 的 **airbot_play** 机械臂执行 **place_kiwi_fruit**(猕猴桃 → 花碗)任务的 3DGS 实时演示:
空间网格铺开的多工位、每工位悬浮的高保真画面 + 视角锥 frustum、瓷砖地面 + 三点布光的第三人称展示。

> 本 demo **自包含**:场景 XML、网格与贴图、3DGS `.ply`、回放轨迹 `.npz` 全部随仓库入库(~32MB),
> 代码内路径全部相对定位。`git clone` 到任意机器即可运行,不依赖仓库外文件或绝对路径。

## 环境配置

前置:**NVIDIA GPU + CUDA Toolkit(含 `nvcc`)** + [`uv`](https://astral.sh/uv) + X11 显示(`--live` 开窗需要)。

```bash
git clone <你的远端地址> gs_playground && cd gs_playground
git checkout airbot_lxf
uv sync                          # 按 uv.lock 精确装依赖(自动建 .venv,含 ninja)
uv pip list | grep -i motrix     # 应只有 motrixsim-core 0.7.1.dev97295;若多出独立的 motrixsim 包需卸载
```

## 启动 demo

从**仓库根目录**执行(`uv run` 会自动把 `.venv/bin` 的 `ninja` 加入 PATH):

```bash
# DISPLAY 号因机而异,先探测一个可用的(常见 :0 / :1):
for d in :0 :1 :2; do DISPLAY=$d xdpyinfo >/dev/null 2>&1 && { echo "用 DISPLAY=$d"; break; }; done

# 把 DISPLAY=:1 换成上一步探测到的号:
env -u WAYLAND_DISPLAY WINIT_UNIX_BACKEND=x11 DISPLAY=:1 MUJOCO_GL=glfw \
  uv run python -u demo/live_demo/replay_airbot_kiwi.py --live --batch 49 --speed 2.5
```

- 起窗后 **鼠标拖动旋转视角、滚轮缩放**,自己找角度后用录屏软件录制该窗口;关闭窗口退出。
- 首次启动会编译 gsplat CUDA 核,约 1–2 分钟(一次性)。
- 报 `XOpenDisplayFailed` / 黑屏 → 换一个 DISPLAY 号重试。

## 常用参数(均有默认,直接跑即上图效果)

| 参数 | 默认 | 说明 |
|---|---|---|
| `--batch` | 64 | 工位数(8×8)。`49`=7×7,`16`=4×4 |
| `--speed` | 1.0 | 播放速度倍率。`2.5` 快放、`0.7` 放慢好录 |
| `--quality` | quality | `quality`=阴影+SSAO+SSGI(最精致) / `off`=最快最平 |
| `--tonemap` | aces | `aces`=电影感 / `none`=线性 |
| `--key_lux` `--ambient` | 2500 / 650 | 主光照度、环境光亮度(调明暗) |
| `--frustum_dist/lift/fwd` | 0.32/0.38/-0.05 | 悬浮视角锥的大小/抬升/前后 |

## 轨迹(供后续开发)

轨迹文件:`replay_airbot_kiwi/dof_traj.npz`,key `dof_pos` 形状 `(T,24)` float32(motrixsim 顺序)+ `fps`。
列布局:`[0:6]`臂 `[6:8]`夹爪 `[8:15]`kiwi(xyz+xyzw) `[15:22]`bowl `[22:24]`抽屉。
**只要列布局不变**,换掉这个 npz 重跑即可播放新动作。