# AGENTS.md

Quick reference for OpenCode sessions in this repo. The project is a Rockchip
MPP / RGA / V4L2 / DmaHeap / GPU Python binding (import name `wdnav`, distribution name
`wdnav`); 

## 仓库地址与同步策略（2026-11-10）

| 角色 | 地址 | 允许的操作 |
|---|---|---|
| **局域网主仓库** | http://10.10.10.10:8080/wardner | **pull + push** —— 唯一权威源，所有更新的第一站 |
| **GitHub** | https://github.com/rockchip-wardner | **只允许 push** —— 发布镜像，不从它 pull |
| **Gitee 国内镜像** | https://gitee.com/rockchip-wardner | **不允许任何 git 操作** —— 公开只读镜像，内容由上游自动同步 |

远端命名：`origin` = `git@10.10.10.10:wardner/wdnav.git`（局域网），
`github` = `git@github.com:rockchip-wardner/wdnav.git`（只 push）。

**提交顺序不可颠倒：先 `git push origin master`（局域网主仓库），再
`git push github master`（GitHub）。Gitee 一概不碰。** `master` 的跟踪分支指向
`origin`，裸 `git pull` / `git push` 即为对主仓库操作。拉取最新代码只走局域网
主仓库 —— 从 GitHub 拉的是「已发布出去的历史」，会让本地与主仓库分叉。

🚦 **推服务器前必须先征得用户同意（2026-11-12）。**

本地 `git commit` 不用问；**`git push` 一律先问**，用户明确点头再推：

> 「要把 wdnav 的这 N 个提交推到局域网主仓库（10.10.10.10）和 GitHub 吗？」

**不要顺手就推。** 理由：

* 推送是**对外**动作 —— GitHub 是公开镜像，推上去国际可见，撤不回来；
* 用户本地可能还有正在做的改动，先推会把半成品推成「最新」；
* 一次授权只覆盖当次问过的那个仓和那些提交，别顺手推广到别的仓。

顺序本身不变（先局域网、后 GitHub），只是**多了「先问」这一步**。

## 提交信息规范（2026-11-11）

**commit message 必须用英文。**

- 格式：Conventional Commits —— `type(scope): subject`，正文（若有）也用英文。
  例：`fix(encoder): align the c shim sps/pps with the python path`
- 原因：本仓发布到公开的 GitHub 镜像（发布镜像 = 国际可见），提交历史是给国际读者
  看的 —— 中文提交信息让公开历史没法读。
- **只约束提交信息**：代码注释、docstring、仓内文档（AGENTS.md / README）仍按各仓
  现有的写法（中文没问题）。README 是中英双语，AGENTS.md 允许中文。


## Repo map (one-line each)

- `src/wdnav/__init__.py` — public API surface; conditional `VideoCapture` /
  `VideoWriter` / `MediaDevice` / `SurfaceComposer` / `DmaHeap` import so
  `import wdnav` never hard-fails on a dev box missing native libs.
- `src/wdnav/_version.py` — single source of truth for `__version__`.
- `src/wdnav/video.py` — `VideoCapture` (MPP decoder + RGA colour-conversion,
  `read()` / `read0()` zero-copy DMA-BUF handle).
- `src/wdnav/mpp.py` — ctypes bindings to `librockchip_mpp`; `MppEncoder`,
  `MppDecoder`, `EncodedPacket`, `DecodedFrame` (and the format /
  helper maps they share).
- `src/wdnav/rga.py` — ctypes bindings to `librga`; colour-conversion
  + resize helpers used by `DecodedFrame.numpy`.
- `src/wdnav/encoder.py` — `VideoWriter` (MPP hardware H.264 + PyAV
  mp4v / mjpeg muxing; no cv2, no libx264 fallback). Also hosts the
  `wdnav+ws://` WebSocket sink (JPEG + H.264 via MPP).
- `src/wdnav/composer.py` — `SurfaceComposer` / `Surface` / `Typer`
  (EGL + Mali GLES compositor for displaying decoded frames;
  `Typer` extends `Surface` with freetype text rasterisation via
  `wdnav.MaliText` and fontconfig `fc-match` font resolution).
- `src/wdnav/cshim_mali.c` — C shim compiled to `libshim_mali.so`;
  thin wrapper over `libmali.so` (EGL/GLES PBuffer path + DMA-BUF
  FBO) and `libfreetype.so.6` (text rasterisation). Linked at build
  time by `_build_wdnav.py` (`-lmali -lfreetype -I/usr/include/freetype2`).
- `src/wdnav/mali.py` — Python ctypes wrapper over `libshim_mali.so`
  (no direct `libmali` calls).
- `src/wdnav/media.py` — `media-ctl` topology parser used by the
  camera-capture sample.
- `src/wdnav/v4l2.py` — V4L2 capture helpers (the upstream
  `python-v4l2` shim, loaded lazily only when `/dev/video*` is opened).
- `src/wdnav/dmaheap.py` — `DmaHeap` / `WdnavDmaBuf` DMA-BUF allocators
  (`/dev/dma_heap/*` and Rockchip GEM ioctl respectively).
- `src/wdnav/wdnav.pyi` + `py.typed` — type stubs (PEP 561).
- `samples/` — runnable examples, no `test_` prefix on filenames.
- `tests/` — `test_smoke.py` only, import-only, never requires `.so`.


## 接口设计

### 设计原则

- 兼容cv2,但不重复调用cv2，wdnav不对cv2做任何依赖
- 使用pyav做握手和demux，不使用pyav和libx264做任何编解码操作，编解码由mpp来完成
- 不做任何软解和软拷贝的fallback操作，不做任何兜底操作，如果mpp、rga、mali库都完不成的操作就直接报错，不要用pyav来做jpeg、264、265等软件编解码
- 在封装和调试mpp和rga库时候，仅参考他们的sample和test源码以及公共头文件部分，不要去阅读任何mpp和rga实现的源码
  mpp只允许阅读他的test、utils、inc目录，其他目录禁止阅读
- 除非要给cv2使用，否则不建议用read接口或者保存numpy数组，这样会造成下次硬件使用时候只能从虚拟地址获取内容，效率很低，建议用read0接口
- 除非要给cv2使用，否则不是用BGR格式保存，硬件编解码对NV12更加友好
- 编码除jpeg用FIXQP模式外，其余都用CBR

### 修改守则

改动某个功能的时候，不影响其它功能；如果需要改动到公共功能，需要自动
跑真实测试每个关联的功能项是否都正常。

- 改动只触及目标功能及其直接依赖，不顺手 refactor 无关代码。
- 公共功能改动（`mpp.py` / `rga.py` / `encoder.py` 等被多个调用方
  共享的模块、native `.so` 的 ctypes 绑定）必须跑所有关联功能的真实
  测试（`samples/` 里用该模块的样例、`tests/test_smoke.py`、调用方
  集成路径），不允许"测试跳过"或"代码改对了就行"。
- 失败 → 修到全通过再交。

### 视频解码

```python
import wdnav
cap = wdnav.VideoCapture(path)  # path 可以是本地文件、网络流或V4l2设备
ret, frame = cap.read(w, h, fmt)  # 这是cv2接口的扩展，使用 RGA 进行指定分辨率/像素格式的转换，如果参数都不给，默认与cv2一样fmt=BGR
ret, frame0 = cap.read0(w, h, fmt) # 这是0拷贝接口，获取到的是dmabuffer的fd等内容，可以对接传递给
# cap.read0(...).numpy()得到的结果就是cap.read(...) #
```

### 视频编码

```python
import wdnav
out = wdnav.VideoWriter(path, fourcc, fps, (width, height), gop, ...)  # path 可以是本地文件、网络流、websocket等
out.write(frame)  # 兼容cv2的numpy格式frame，一般来说格式是BGR
out.write(frame0)  # 0拷贝接口，传入dmabuffer结构体
```

## 重要提示

- 用中文回答
- 除非我要求，否则不要自动提交git commit
- 由于视频编码出现python调用mpp和c调用mpp得到的sps pps不一致问题，所以我们封装一层高级的c shim接口给python调用

## V4L2 采集：G_FMT 兜底与"撒谎的四cc"

`src/wdnav/v4l2.py` 的 `_negotiate_format()` 带 **G_FMT 兜底**：

1. 先按调用方请求的格式 S_FMT；
2. 失败（EINVAL）就 `VIDIOC_G_FMT`（ioctl 号 `0xC0D05604`，上游 `v4l2`
   包没导出，这里写死）问驱动"当前是什么格式"；
3. 用驱动报的格式再 S_FMT 一次，成功就用它。

**为什么必须有**：有些驱动只认自己那一种格式。本机 rk_hdmirx（RK3588
HDMI-RX）只接受 `type=V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE + 'NV24'`，
bgr3 / nv12 / rgb3 / yuyv / uyvy 一律
`OSError: [Errno 22] Invalid argument` —— 没有兜底就永远打不开设备。

**配套：驱动报的四cc可能是撒谎的。** rk_hdmirx 报 'NV24'（V4L2 规范里
是 12bit YUV420SP），实际写进缓冲区的是 **8bit YUV444**（Y 平面 W*H +
**全宽**交错 CbCr 平面 2*W*H，合计正好 sizeimage=3*W*H，没有空洞）。
按 fourcc 猜布局 → 满屏竖条纹。

> 早先这里记的是「8bit YUV422SP + 尾部 W*H 空洞」，那是**误判**：
> 把缓冲区按 (H,W,2) 拆成交错 Cb/Cr 与地面真相逐像素算相关性得
> 0.988 / 0.998，按 4:2:2 读只有 0.07，Y 平面与真值亮度相关性 0.997。
> 驱动自己的 `v4l2-ctl --list-formats-ext` 也把 NV24 写成
> "'NV24' (Y/UV 4:4:4)"。

所以对外暴露了 :func:`frame_layout` / :attr:`V4L2Capture.frame_layout`：
把"驱动报了什么"翻译成"数据实际长什么样"（payload: bgr24 / yuv444sp /
yuv422sp / yuv420sp + 每像素字节数 + 有效字节数）。已知会撒谎的驱动登记在
`_DRIVER_PAYLOAD_OVERRIDES` 里。

**调用方约定**：`V4L2Capture.pixel_format` 报的是**协商结果**，不是请求值
（G_FMT 兜底后两者可能不同）；`V4L2BufferInfo.pixel_format` 同理。

## 编译策略 — `libshim_video.so` (v0.3.1 unconditional rebuild)

`src/wdnav/_build_wdnav.py::build_py.run()` 在每次 `pip install` /
`pip install -e` 时**无条件** `os.unlink(_OUTPUT_SO)` 然后 `compile_shim()`,
不再走 mtime 比较的 fast path。代价是两段 `.c` 的 gcc 编译 ~5s。

**为什么改**:旧的 mtime 检查 (`os.path.getmtime(_OUTPUT_SO) < src_mtime`)
只比 C 源 (`cshim_video_encoder.c` / `cshim_video_decoder.c`),
但 `import wdnav` 时 `mpp.py` 等会在 module 顶部执行
`_lib.rkv_xxx.argtypes = [...]`(module-level ctypes 绑定)。
如果新 commit 在 `mpp.py` / `rga.py` / `video.py` / `encoder.py`
里加了一个 `_lib.rkv_new_feature.argtypes = [...]` 的绑定而
`cshim_video_*.c` 没改,mtime 不动、hook 跳过 rebuild,`import wdnav`
会立刻抛 `AttributeError: .../libshim_video.so: undefined symbol: rkv_new_feature`
—— 跟 wdndds 0.6.1 修掉的 `wdndds_topic_writer_create` 是同一个 trap
(只是入口不同:wdndds 是 `Hub()`,wdnav 是 `import wdnav`)。

**显式跳过**(不删、不重编):
- CLI: `--skip-wdnav-video-build`
- Env: `SKIP_WDNAV_VIDEO_BUILD=1`
适用于 CI 预编 `libshim_video.so` 的生产镜像;本机 dev box 不应跳过。

**未变**:
- `_C_SOURCES` 仍是那两个 `.c` 文件
- 输出路径仍是 `src/wdnav/lib/libshim_video.so`
- `compile_shim()` 本身的 cmake-style 注释 / 输出格式 / cross-build env vars (`WDNAV_MPP_INC` / `WDNAV_MPP_LIB`) 全部保留

## ⚠️ `avcc_to_annexb`：判据必须是「严格解析能不能吃干净」（2026-11-27 修）

MP4 里的 H.264 样本是 **AVCC**（每个 NAL 前缀 4 字节长度），MPP 的
``split_parse`` 只认 ``00 00 00 01`` 起始码 ⇒ 必须先转换。

⚠️ **旧实现用「开头像不像起始码」当判据**：

```python
if data[:4] == b"\x00\x00\x00\x01": return data   # 已经是 Annex-B
if data[:3] == b"\x00\x00\x01":     return data
```

**而 MP4 的 AVCC 长度前缀恰好就是 `00 00 01 xx`**（长度 = ``0x000001xx``
= 256~511 字节，**非常常见**）⇒ 那个启发式会把**还没转换**的 AVCC 当成
Annex-B 原样返回 ⇒ NAL 边界错位 ⇒ MPP 只解出前几帧就卡死。

**实测（2026-11-26，RK3588 + 本 SDK，73 帧的 MP4）**：

| 实现 | 解出帧数 |
|---|---|
| 旧实现（起始码启发式） | **5** |
| 严格解析（现在） | **73** |

⇒ **现在的顺序**：

1. **先按 AVCC 严格解析** —— 长度前缀一路走到底、**必须正好吃干净**；
2. 吃不完 ⇒ 当它是 Annex-B（真起始码）⇒ 原样用；
3. 认不出 ⇒ 尽力转换（保留旧行为）。

⚠️ 另外加了一道保险：**4 字节起始码**被读成长度时是「1」⇒ 1 字节的 NAL
不承载任何画面 ⇒ 这种情况**判成 Annex-B**，不去转换。

⇒ 回归：`tests/test_mpp_annexb.py`（纯 Python，开发机也能跑）。

⚠️ **下游卡片（`wdnapps_audio_chat` 的 qwen3-asr）自带一份同样的实现** ——
插件要兼容**已发布的旧版 wdnav wheel** ⇒ 不能只依赖 SDK。
