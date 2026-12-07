# dashcam-plates

从行车记录仪视频里离线识别**车牌**和**GPS 位置**（读取画面左下角叠加的时间/坐标文字），记录每次"相遇"，并统计哪些车辆在哪里、哪几天遇到过。

全部在本地运行：车牌检测和识别用 ONNX 小模型（有 NVIDIA GPU 就用 GPU），GPS 文字用 Tesseract，不调用任何云端 AI 服务。

```
视频 ─► ffmpeg 解码（NVDEC 硬解 H.265，失败自动回退 CPU），按 5 fps 抽帧
          ├─► 左下角 GPS 叠加文字 OCR（每秒 1 次）→ 轨迹（去异常点、插值）
          └─► 车牌检测 YOLOv9 → 车牌 OCR → 多帧跟踪 → 逐字符加权投票
                                      ▼
                 SQLite（plates.db，增量处理）→ CSV 报告 + 车牌截图
```

## 安装（Ubuntu / Debian）

```bash
sudo apt install ffmpeg tesseract-ocr python3-venv
git clone https://github.com/ren78min/dashcam-plates.git
cd dashcam-plates
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
```

### 启用 GPU（RTX 5060 等）

```bash
pip uninstall -y onnxruntime
pip install "onnxruntime-gpu[cuda,cudnn]"     # CUDA/cuDNN 运行库通过 pip 安装，无需系统 CUDA
dashcam-plates doctor                          # 检查 ffmpeg / tesseract / CUDA，并实测一帧推理耗时
```

RTX 50 系（Blackwell）需要较新的驱动（≥ 570）和较新的 onnxruntime-gpu。如果 `doctor` 显示没有 CUDA provider，程序仍然能用 CPU 跑，只是慢一些。
视频硬解需要 ffmpeg 支持 `cuda` hwaccel，`doctor` 会列出可用项。

## 使用

```bash
# 分析一个或多个目录（递归查找 .mp4 等），结果默认写到 ~/dashcam_out
dashcam-plates scan ~/dashcam/videos

# 扫描结束会自动生成网页报告，用浏览器打开：
xdg-open ~/dashcam_out/encounters.html

# 只根据数据库重新生成 CSV + 网页（比如改了合并参数之后）
dashcam-plates report -c my.toml
```

**不会重复扫描：** 已经分析过的视频会按"文件名 + 文件大小"识别并跳过，所以文件移动、换目录、复制到别的硬盘，都不会触发重扫。新录的视频直接放进同一个文件夹，再运行 `scan` 就只处理新文件。要重扫，加 `--force`。
所有结果都存在输出目录的 `plates.db` 里，**每次运行请使用同一个输出目录**（默认 `~/dashcam_out`，用 `-o` 可以改）。

常用参数：`--no-shots`（不为旧记录补截图）、`--fps 3`（更快）/ `--fps 8`（漏掉的车更少）、`--device cpu`、`--hwaccel none`、`--limit 10`、`-v`（控制台显示调试信息）。
其他参数写在 TOML 配置文件里，见 [`config.example.toml`](config.example.toml)。

中途按 Ctrl-C 可以安全停止：已处理完的视频都已保存，再次运行会接着处理剩下的。

## 输出

| 文件 | 内容 |
|---|---|
| **`encounters.html`** | **网页报告**：重复遇到的车辆按"不同日子 + 不同地点"优先排序，每次相遇一张视频截图（自动挑车牌最清楚的一帧，框出车牌并在右上角放大），附时间、地图链接、视频文件和时间点；底部是可搜索的全部相遇列表 |
| `shots/<视频名>/*.jpg` | 网页用的相遇截图 |
| `encounters.csv` | 每次相遇一行：车牌、时间、经纬度、地点编号、车速、视频文件和秒数、置信度、OCR 读数变体、**疑似同一车牌**（OCR 易混字符）、截图路径、Google 地图链接 |
| `vehicles.csv` | 每个车牌一行：相遇次数、不同天数、不同地点数、首次/最近一次遇到、完整历史 |
| `repeat_vehicles.csv` | 只列出遇到 ≥ 2 次的车辆（重点看这个） |
| `places.csv` | 地点聚类（默认半径 150 m）：坐标、相遇次数、车牌数 |
| `crops/<视频名>/*.jpg` | 每次识别时最清楚的那张车牌截图，用来人工核对 |
| `logs/run_*.log` | 完整的处理日志（包括被拒绝的轨迹，方便调参） |
| `plates.db` | SQLite 原始数据（sightings、gps、videos 三张表） |

CSV 带 UTF-8 BOM，Excel 可以直接打开。

**名词说明：** *sighting* 指一段连续看到同一块车牌的过程；同一车牌 10 分钟内的多个 sighting 合并成一次 *encounter*（相遇），这样堵车时反复进出画面不会被重复计数。

## 识别效果（样片 `DASH_20261124_081832.mp4`，2 分钟，蒙特利尔）

- GPS 叠加文字：125/125 秒全部读对
- 共识别 13 辆车（16 次 sighting），与截图对比：12 个完全正确，1 个错一位（`J52HZG` 读成 `152HZG`，仅有 1 帧读数）
- 1080p 画面上，车牌宽度大于约 40 像素（大约 15 米以内）才读得准；对向来车和夜间的识别率会明显下降

### 从 0.1 版升级

直接 `git pull && pip install -e .`，然后照常运行 `scan`。旧数据库会自动升级，已经分析过的视频不会重扫。0.1 版扫描的记录当时没有保存截图，第一次运行时会补上：程序只重新读取每次相遇前后那几秒视频（不是整段重扫），速度取决于记录数量，中途可以 Ctrl-C，下次会接着补。如果旧数据库不在 `~/dashcam_out`，用 `-o` 指定原来的目录。

## 已知限制 / 以后可以做

- 低置信度车牌送本地或云端视觉大模型复核（目前没有实现，`encounters.csv` 里有截图可以人工复核）
- 离线反查地名（例如自建 Nominatim），目前只输出坐标、地点编号和地图链接
- GPS 叠加区域的位置按 DashCam app 的格式默认设置，换别的记录仪需要修改 `overlay_*` 配置

## 隐私

车牌和位置组合在一起属于个人信息。数据只保存在本地，请不要公开或分享这些结果。
