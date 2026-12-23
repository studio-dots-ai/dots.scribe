# dots.scribe 使用指南

[English](USAGE.md) | **简体中文** · [返回 README](../README_zh.md)

- [安装方案](#安装方案)
- [Docker 部署](#docker-部署)
- [音频时长](#音频时长)
- [转写示例](#转写示例)
- [小时级长音频处理](#小时级长音频处理)
- [输出格式参考](#输出格式参考)
- [`dots.scribe` 命令行](#dotsscribe-命令行)
- [`dots.scribe-serve` 启动器](#dotsscribe-serve-启动器)
- [手动运行 `vllm serve`](#手动运行-vllm-serve)
- [TM2S 一致性条件](#tm2s-一致性条件)
- [Python API](#python-api)
- [评测](#评测)
- [一致性校验与测试](#一致性校验与测试)
- [常见问题](#常见问题)
- [局限性](#局限性)

## 安装方案

| 方案 | 命令 | GPU |
|---|---|---|
| vLLM 服务 | 见 [README → 快速开始](../README_zh.md#快速开始) | 需要 |
| 客户端 / CLI | `pip install -e ".[audio]"` | 不需要 |
| 小时级长音频 | `pip install -e ".[long-audio]"` | 可选（CPU / GPU 均可） |
| Transformers | `pip install -e ".[hf]" -c constraints/recommended.txt` | 推荐 |
| 开发 | `pip install -e ".[dev]"` | 不需要 |

BF16 和 FP8 均使用 **vLLM 0.32.0** 和 `dots.scribe-serve` 的默认配置。服务地址为 `http://127.0.0.1:8000`，模型名为 `dots-scribe`。默认单卡（TP 1），上下文 40,960 个 token，显存使用比例 90%，最多 16 条并发序列，保留编译和 CUDA Graph。两种权重的 `--dtype` 均保留 `bfloat16`，vLLM 从权重配置读取 FP8 量化信息。

安装工具包时会通过 `vllm.general_plugins` 注册 `dots_scribe_tm2s`。启动器启用 2 秒时间标记，并关闭多模态处理器缓存和前缀缓存，以避免时间戳漂移。

模型权重发布在 [dots.scribe Hugging Face 模型合集](https://huggingface.co/collections/dots-studio/dotsscribe)：

| 权重 | 下载大小 | 本地目录 |
|---|---:|---|
| [BF16](https://huggingface.co/dots-studio/dots.scribe) | 63.5 GB | `./dots.scribe-bf16` |
| [FP8](https://huggingface.co/dots-studio/dots.scribe-fp8) | 34.5 GB | `./dots.scribe-fp8` |

## Docker 部署

Docker 示例使用对应版本的 vLLM 镜像，挂载本地工具包和已下载的 BF16 权重。如用 FP8，只需把宿主机权重目录改成 `$PWD/dots.scribe-fp8`。

```bash
docker run --gpus all --ipc=host -p 127.0.0.1:8000:8000 \
  -v "$PWD/dots.scribe-bf16:/models/dots-scribe:ro" \
  -v "$PWD:/workspace/dots-scribe:ro" \
  --entrypoint bash vllm/vllm-openai:v0.32.0-cu129 -lc '
    set -e
    build_dir=$(mktemp -d)
    cd /workspace/dots-scribe
    cp -R pyproject.toml README.md LICENSE src "$build_dir/"
    python -m pip install --no-deps "$build_dir"
    python -m pip install soundfile librosa
    dots.scribe-serve --model-name-or-path /models/dots-scribe --host 0.0.0.0
  '
```

服务在容器内监听 `0.0.0.0`，而 `-p 127.0.0.1:8000:8000` 只会将端口发布到宿主机本地回环地址。除非服务前已有自己的鉴权层，否则请保留该绑定方式。

## 音频时长

**默认单次最多 20 分钟。** `dots.scribe-serve` 为 BF16 和 FP8 设置 `VLLM_MAX_AUDIO_DECODE_DURATION_S=1200` 和 `VLLM_MAX_AUDIO_CLIP_FILESIZE_MB=50`，已设置的环境变量优先。客户端默认发送 16 kHz 单声道 PCM16 WAV，文件大小以转换后的音频为准。直接使用 [vLLM 0.32.0](https://docs.vllm.ai/en/v0.32.0/configuration/env_vars/) 时，默认上限为 600 秒和 25 MiB。单独调大 `--max-model-len` 不会改变这两项限制。

BF16 和 FP8 的上下文上限均为 65,536 个 token（64K）。音频每秒约占 13 个 token，此外还要计入默认提示词、每两秒插入的 TM2S 时间标记和生成的 JSON。按客户端自动分配的输出预算上限 22,000 个 token 估算，**仅考虑上下文**时可容纳的音频时长如下。

| 上下文长度 | 理论音频时长 | 估算输入 token + 预留输出 token |
|---|---:|---:|
| 40,960（启动器默认值） | 约 21 分钟 | 18,900 + 22,000 |
| 65,536（模型上限） | 约 48 分钟 | 43,200 + 22,000 |

以上估算未考虑音频解码限制和显存。频繁换人、多人叠讲可能提前耗尽输出预算。遇到截断时，可尝试 [`--long-audio`](#小时级长音频处理) 并指定 `--chunk-duration-s 300 --chunk-overlap-s 30`。跨块说话人对齐的讨论见 [Issue #1](https://github.com/studio-dots-ai/dots.scribe/issues/1)。

### FP8 单次转写 20 分钟

我们在 vLLM 0.32.0 上用 FP8 单次转写了一段 20 分钟的录音，使用启动器默认的音频限制和 `--max-model-len 40960`。

```bash
dots.scribe-serve --model-name-or-path ./dots.scribe-fp8
```

20 分钟的 16 kHz 单声道 PCM16 WAV 约占 36.6 MiB。本次实测输入占 18,022 个 token，含默认提示词和 TM2S 时间标记。再预留 22,000 个输出 token，合计预算为 40,022 个 token。增加音频时长时请留意显存占用。如果转写提前结束或 `finish_reason` 为 `length`，请缩短分块。

## 转写示例

```bash
# 导出 NIST RTTM 用于 DER 评测
dots.scribe --server http://127.0.0.1:8000 --audio sample.wav --format rttm -o sample.rttm

# 重复 2 次贪心解码，校验逐字节确定性
dots.scribe --server http://127.0.0.1:8000 --audio sample.wav --repeat 2

# 不起服务：本地 Hugging Face Transformers 后端（需安装 Transformers 方案）
dots.scribe --backend hf --model-name-or-path ./dots.scribe-bf16 --audio sample.wav --format text
```

```python
from dots_scribe import DotsScribeClient
from dots_scribe.hf_runtime import DotsScribeHF

client = DotsScribeClient(base_url="http://127.0.0.1:8000", model="dots-scribe")
results = client.transcribe_batch(["clip_1.wav", "clip_2.wav"], max_workers=4)

runtime = DotsScribeHF("./dots.scribe-bf16", device_map="auto", dtype="bfloat16")
print(runtime.transcribe("sample.wav").to_json(compact=True))
```

完整可运行示例见 [scripts/example_client.py](../scripts/example_client.py)。

## 小时级长音频处理

dots.scribe 共同第一作者 [@PigeonDan1](https://github.com/PigeonDan1) 在 [PR #2](https://github.com/studio-dots-ai/dots.scribe/pull/2) 中提供了 AHC + PLDA-VBx 跨块说话人拼接的原始 recipe、实现和调参结果。dots.scribe 维护者随后改进了重叠发言、分块边界和凭据的处理，并补充了回归测试。

> [!NOTE]
> 长音频拼接是一项实验性功能。跨块说话人对齐偶尔可能引入人数偏差，尤其是在短发言或重叠发言场景下。对于上下文窗口能够覆盖的录音，建议优先使用单次推理。

跨块拼接的处理步骤如下。

1. **停顿感知分块**。默认对不超过 1,200 秒的录音做单次推理。更长的录音在目标切分点附近 15 秒内寻找低能量停顿。计入重叠区和尾段后，每块仍不超过 1,200 秒。直接使用 vLLM 的默认限制时，请指定 `--chunk-duration-s 600`。超过 1,200 秒的目标需要同步检查[服务端限制和上下文预算](#音频时长)。
2. **分块端到端转写与日志**：每块仍由 `dots.scribe` 完成端到端转写、重叠语音保留与局部说话人区分（连接 vLLM 服务时可通过 `--chunk-workers` 并发请求多块）。
3. **非重叠纯净声纹提取**：自动剔除块内多人叠讲时段，使用纯 PyTorch 实现的 **WeSpeaker ResNet34-LM**（`pyannote/wespeaker-voxceleb-resnet34-LM`，256 维）按 5 秒子窗（步长 `2.5 s`）提取说话人声纹向量，无需安装 `pyannote.audio` 或 `torchaudio`。
4. **两阶段 AHC + PLDA-VBx 全局聚类**：声纹经 `pyannote/speaker-diarization-community-1` 预训练 PLDA 投影后，先通过质心法欧氏距离 AHC（`ahc_threshold=0.65`）获得初始簇，再用 VBx 变分贝叶斯聚类（`vbx_fa=0.22, vbx_fb=0.8, vbx_max_iters=20`）自动收敛出全局说话人数与全局说话人身份（按首次发声顺序统一编号为 `speaker_0, speaker_1, ...`）。

> **预训练聚类权重说明**：`pyannote/wespeaker-voxceleb-resnet34-LM` 为开放下载（CC-BY-4.0）；`pyannote/speaker-diarization-community-1` 的 PLDA 参数（`plda/xvec_transform.npz` 与 `plda/plda.npz`）为 Hugging Face 授权协议模型（CC-BY-4.0），需在 HF 页面同意条款后设置 `HF_TOKEN`，或通过 `--plda-model /path/to/plda` 指向本地目录离线加载。

**身份对齐与隐私**

- 只用标为单人发言的区间提取声纹。默认独立发言不足 0.5 秒时跳过声纹提取，保留未匹配的局部 ID，人数可能偏高。显式限定为一人时统一使用一个 ID。无法安全满足人数约束时会报错。仅作为上下文、最终被丢弃的局部 ID 不占输出人数名额。
- 多块拼接会发出 `UserWarning`。同一块中同时发言的两个局部 ID 若聚到同一人，警告会提示复核，保留聚类结果。时间重叠本身不会触发拆分。
- 分块重叠默认关闭。开启后，跨越同一切点、文本一致且时间交并比至少为 80% 的片段会一对一配对。优先匹配同一全局 ID。若有一侧缺少声纹，配对仅用于选择保留哪条记录，不跨块合并身份。不同措辞、分段差异和多人同时说同一句话仍可能导致遗漏或重复。
- 使用已获授权的录音。分块会写入临时目录，正常退出或抛出异常时自动清理。vLLM 客户端会把音频发送到指定服务，请确认服务访问权限及日志留存策略。声纹只在本地做跨块对齐。请通过安全的凭据管理工具注入 `HF_TOKEN`，避免在命令或日志中暴露令牌。
- 离线聚类可同时指定 `--embedding-model /path/to/model.safetensors` 与 `--plda-model /path/to/plda`。完全离线运行还需使用本地 ASR 模型及后端。

```bash
# 安装可选长音频聚类依赖（纯 PyTorch + SciPy + huggingface-hub）
pip install -e ".[long-audio]"

# 连接 vLLM 服务转写 2 小时会议录音（4 并发分块推理）
dots.scribe --server http://127.0.0.1:8000 \
  --audio two_hour_meeting.wav \
  --long-audio \
  --chunk-workers 4 \
  --format text -o transcript.txt
```

```python
from dots_scribe import DotsScribeClient, LongAudioConfig

client = DotsScribeClient(base_url="http://127.0.0.1:8000", model="dots-scribe")
cfg = LongAudioConfig(
    chunk_duration_s=1200.0,
    max_workers=4,
    ahc_threshold=0.65,
    vbx_fa=0.22,
    vbx_fb=0.8,
)
result = client.transcribe_long("two_hour_meeting.wav", long_audio_config=cfg)
print(result.speaker_count, len(result.segments))
```

### 原始拼接实验

[@PigeonDan1](https://github.com/PigeonDan1) 使用 100 场录音（71.2 小时）调参，包含标为 Test 的数据。下列结果来自修复前的实现，仅供了解调参过程。更新后的代码尚待独立留出集验证。

**会议整场结果**。AMI、AliMeeting 和 AISHELL-4 使用约 10 分钟的 dots.scribe 分块输出。

| 评测集（整场拼接评测） | 未拼接直接串联（`DER@0.25s↓`） | 社区默认参数（`0.60 / 0.07 / 0.80`） | **原始调优参数（`0.65 / 0.22 / 0.80`）** | 理想拼接上限（Oracle） |
|---|---:|---:|---:|---:|
| **AMI Test**（EN，16 场，12.5–47.8 分钟） | 55.06% | 9.07%（cpWER 12.35%） | **9.07%**（cpWER 12.31%，tcp@5s 12.93%，MAE 0.31） | 8.98%（cpWER 12.13%） |
| **AliMeeting Test**（ZH，20 场，29.4–34.8 分钟） | 63.05% | 19.36%（cpCER 40.56%） | **5.47%**（cpCER 16.67%，tcp@5s 16.91%，MAE 0.05） | 4.57%（cpCER 15.07%） |
| **AISHELL-4 Test**（ZH，20 场，36.3–39.6 分钟） | 46.80% | 25.95%（cpCER 49.73%） | **5.73%**（cpCER 15.52%，tcp@5s 16.04%，MAE 0.40） | 4.34%（cpCER 13.37%） |

**Earnings21 仅评估拼接误差（stitching DER）**。最长通话 95.6 分钟。下表未衡量端到端说话人分离误差。≥60 分钟的 16 场已包含在全量 44 场内。

| 评测集（整场拼接评测） | 未拼接直接串联（`Stitching DER@0.25s↓`） | 社区默认参数（`0.60 / 0.07 / 0.80`） | **原始调优参数（`0.65 / 0.22 / 0.80`）** | 理想拼接上限（Oracle） |
|---|---:|---:|---:|---:|
| **Earnings21 全量**（EN，44 场，18.3–95.6 分钟，2–20 人） | 55.23% | 8.30%（MAE 3.11） | **2.32%**（人数准确率 63.6%，MAE 0.41） | 0.00% |
| **Earnings21 ≥ 60 分钟**（EN，16 场，60.0–95.6 分钟） | — | 8.91%（MAE 5.31） | **1.92%**（人数准确率 62.5%，MAE 0.50） | 0.00% |

## 输出格式参考

<div align="center">
  <img src="../assets/task_overview.png" alt="dots.scribe 任务概览" width="680" height="599">
</div>

| 字段 | 类型 | 说明 |
|---|---|---|
| `speaker_count` | `int` | 不同说话人的数量 |
| `segments[].speaker` | `str` | 按首次发声顺序编号的 `speaker_0`、`speaker_1` … |
| `segments[].start_s` / `end_s` | `float` | 片段起止时间（秒） |
| `segments[].text` | `str` | 按原语种逐字转写的文本 |

| `--format` | 输出内容 | 典型用途 |
|---|---|---|
| `compact-json` *（默认）* | 标准 `{speaker_count, segments[]}` | 下游数据处理 |
| `json` | 额外包含 `strict_json_ok`、`raw_text`、`duration_s`、`elapsed_s`、`finish_reason`、`model` | 调试与审计 |
| `rttm` | NIST RTTM 说话人轮次 | DER 评测 |
| `srt` / `vtt` | 带 `[speaker_N]` / `<v speaker_N>` 标签的字幕 | 视频 / 网页播放器 |
| `text` | `[start - end] speaker: text` 逐行文本 | 快速阅读 |

```text
# --format rttm
SPEAKER sample 1 0.420 2.760 <NA> <NA> speaker_0 <NA> <NA>
SPEAKER sample 1 2.850 2.610 <NA> <NA> speaker_1 <NA> <NA>

# --format srt
1
00:00:00,420 --> 00:00:03,180
[speaker_0] 大家早上好，我们先过一下今天的发布检查项。

# --format vtt
WEBVTT

00:00:00.420 --> 00:00:03.180
<v speaker_0>大家早上好，我们先过一下今天的发布检查项。

# --format text
[0000.42 - 0003.18] speaker_0: 大家早上好，我们先过一下今天的发布检查项。
[0002.85 - 0005.46] speaker_1: 好的，单元测试已经全部通过了。
```

默认提示词见 [prompts/system_prompt.txt](../prompts/system_prompt.txt) 与 [prompts/user_prompt.txt](../prompts/user_prompt.txt)，可通过 `--system-prompt-file` / `--user-prompt-file` 覆盖。

## `dots.scribe` 命令行

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--audio` | *（必填）* | 输入音频（`wav`、`flac`、`mp3`、`m4a`、`ogg`） |
| `--backend` | `vllm` | `vllm`（服务）或 `hf`（本地 Transformers） |
| `--server` | `http://127.0.0.1:8000` | 服务地址（`vllm` 后端） |
| `--model` | `dots-scribe` | 服务端模型名（`vllm` 后端） |
| `--api-key` | `$DOTS_SCRIBE_API_KEY` | 可选 Bearer Token（建议用环境变量） |
| `--allow-insecure-http` | 关闭 | 允许向非本机明文 HTTP 发送 Bearer Token |
| `--model-name-or-path` | — | 权重路径或 HF 仓库 ID（`--backend hf` 时必填） |
| `--trust-remote-code` | 关闭 | 显式允许加载自定义模型代码（`hf` 后端） |
| `--dtype` / `--device-map` | `bfloat16` / `auto` | `hf` 后端参数 |
| `--format` | `compact-json` | `compact-json`、`json`、`rttm`、`srt`、`vtt`、`text` |
| `--output`, `-o` | 标准输出 | 输出文件 |
| `--temperature` / `--top-p` | `0.0` / `1.0` | 采样参数（默认贪心） |
| `--max-tokens` | 自动 | `min(22000, max(4096, int(duration_s * 18) + 2048))` |
| `--timeout` | `600.0` | HTTP 超时（秒） |
| `--repeat` | `1` | 重复 N 次贪心解码并比对哈希 |
| `--system-prompt[-file]` / `--user-prompt[-file]` | 内置 | 覆盖提示词 |
| `--long-audio` | 关闭 | 开启小时级停顿分块与 AHC + PLDA-VBx 全局说话人拼接 |
| `--chunk-duration-s` / `--chunk-overlap-s` | `1200.0` / `0.0` | 目标分块时长与可选边界重叠（`--long-audio`） |
| `--chunk-workers` | `1` | `--backend vllm --long-audio` 的分块并发请求数 |
| `--ahc-threshold` / `--vbx-fa` / `--vbx-fb` / `--vbx-max-iters` | `0.65` / `0.22` / `0.8` / `20` | 两阶段 AHC + PLDA-VBx 聚类参数 |
| `--num-speakers` / `--min-speakers` / `--max-speakers` | 自动 | 可选全局说话人数约束（`--long-audio`） |
| `--embedding-model` / `--plda-model` / `--embedding-device` | HF 默认 / `auto` | WeSpeaker ResNet34-LM 与 PLDA 路径或 HF 仓库 ID |

正常结束返回 `0`。输出不符合严格 JSON 契约或长音频分块未完成时返回 `2`。`--repeat` 结果不一致时返回 `3`。

## `dots.scribe-serve` 启动器

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--model-name-or-path` | *（必填）* | 权重目录或 HF 仓库 ID |
| `--served-model-name` | `dots-scribe` | API 暴露的模型 ID |
| `--host` / `--port` | `127.0.0.1` / `8000` | 监听地址 |
| `--dtype` | `bfloat16` | 模型精度 |
| `--tensor-parallel-size` | `1` | 张量并行数 |
| `--max-model-len` | `40960` | 最大上下文长度 |
| `--gpu-memory-utilization` | `0.90` | 显存使用比例 |
| `--max-num-seqs` | `16` | 最大并发序列数 |
| `--allowed-local-media-path` | — | 透传给 vLLM |
| `--time-marker-interval-s` / `--time-marker-format` | `2.0` / `seconds` | 请保持训练默认值 |
| `--trust-remote-code` | 关闭 | 显式透传 `--trust-remote-code` |
| `--dry-run` | 关闭 | 仅打印环境变量与命令 |
| `-- <args>` | — | 其余参数透传给 `vllm serve` |

启动器始终设置 `VLLM_PLUGINS=dots_scribe_tm2s`（追加到已有列表）及 TM2S 环境变量，并追加 `--mm-processor-cache-gb 0 --no-enable-prefix-caching`、`--limit-mm-per-prompt '{"audio": 1}'` 与 `--compilation-config '{"pass_config": {"fuse_allreduce_rms": false}}'`。`scripts/serve_vllm.sh` 为等价的 Shell 启动脚本，通过 `MODEL_PATH`、`PORT`、`TP_SIZE` 等环境变量配置。

## 手动运行 `vllm serve`

先在 vLLM 所在的同一 Python 环境中安装 `dots.scribe`（完成插件注册），然后：

```bash
export VLLM_MAX_AUDIO_DECODE_DURATION_S="${VLLM_MAX_AUDIO_DECODE_DURATION_S:-1200}"
export VLLM_MAX_AUDIO_CLIP_FILESIZE_MB="${VLLM_MAX_AUDIO_CLIP_FILESIZE_MB:-50}"
export VLLM_PLUGINS="dots_scribe_tm2s"
export DOTS_AUDIO_TIME_MARKER_INTERVAL_S="2.0"
export DOTS_AUDIO_TIME_MARKER_FORMAT="seconds"
export DOTS_AUDIO_PAD_HOP="0"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

vllm serve ./dots.scribe-bf16 \
  --served-model-name dots-scribe \
  --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 \
  --tensor-parallel-size 1 \
  --max-model-len 40960 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 16 \
  --mm-processor-cache-gb 0 \
  --no-enable-prefix-caching \
  --limit-mm-per-prompt '{"audio": 1}' \
  --compilation-config '{"pass_config": {"fuse_allreduce_rms": false}}'
```

> **⚠️ 注意：** **切勿省略 `--mm-processor-cache-gb 0 --no-enable-prefix-caching`。** 多模态缓存或前缀缓存复用会导致时间戳漂移。

| 变量 | 取值 | 作用 |
|---|---|---|
| `VLLM_MAX_AUDIO_DECODE_DURATION_S` | `1200` | 单段解码时长上限（秒） |
| `VLLM_MAX_AUDIO_CLIP_FILESIZE_MB` | `50` | 单段文件大小上限（MiB） |
| `VLLM_PLUGINS` | `dots_scribe_tm2s` | 加载 dots.scribe vLLM 插件 |
| `DOTS_AUDIO_TIME_MARKER_INTERVAL_S` | `2.0` | TM2S 锚点间隔；未设置时与原版 vLLM 行为一致 |
| `DOTS_AUDIO_TIME_MARKER_FORMAT` | `seconds` | 锚点文本格式 |
| `DOTS_AUDIO_PAD_HOP` | `0` | 保留原始 `len(waveform) // hop_length` 梅尔帧数 |

## TM2S 一致性条件

音频编码器特征**仅**回填到 `<|audio_pad|>` 位置，交错插入的时间锚点则作为普通文本 embedding 参与计算。要在 vLLM 推理侧与训练保持严格一致，需要满足以下 4 项运行时条件，`dots_scribe_tm2s` 插件与 `dots.scribe-serve` 会全部自动处理：

1. **`DOTS_AUDIO_PAD_HOP=0`**：保留原始 `len(waveform) // hop_length` 梅尔帧数，不将波形补零到 hop 长度的整数倍。
2. **TM2S 交错插入与 `placeholder.is_embed` 掩码**：锚点插入 `<|audio_pad|>` 内部，音频特征只写入 `<|audio_pad|>` 槽位。
3. **mRoPE 跨度计数**：在 `<|audio_end|>` 之前同时计入 pad 与锚点 token，使位置编码保持连续，并与 Hugging Face `get_rope_index` 完全一致。
4. **关闭缓存**：**`--mm-processor-cache-gb 0 --no-enable-prefix-caching`**，确保每条音频都按自身波形计算精确的 TM2S 位置。

## Python API

| 对象 | 主要成员 |
|---|---|
| `DotsScribeClient(base_url, model, *, api_key, system_prompt, user_prompt, timeout_s, allow_insecure_http)` | `transcribe()`、`transcribe_batch(paths, max_workers=...)`、`transcribe_long(path, long_audio_config=...)`、`verify_determinism()` |
| `DotsScribeHF(model_name_or_path, *, device_map, dtype, attn_implementation, trust_remote_code, ...)` | `transcribe()`、`transcribe_long(path, long_audio_config=...)` |
| `LongAudioConfig`、`LongAudioTranscriber`、`stitch_chunk_results`、`plan_audio_chunks` | 小时级分块规划、自定义后端封装与离线跨块拼接 |
| `TranscriptionResult` | `speaker_count`、`segments`、`strict_json_ok` 等；`to_json()`、`to_rttm()`、`to_srt()`、`to_vtt()`、`to_text()` |

## 评测

| 指标 | 工具 | 输入 |
|---|---|---|
| `DER` | `pyannote.metrics` | `--format rttm` 文件 |
| `cpWER` / `tcpWER` / `ORC-WER` | [MeetEval](https://github.com/fgnt/meeteval) | 将 `segments[]` 映射为 SegLST（`speaker`、`start_time`、`end_time`、`words`、`session_id`） |

## 一致性校验与测试

```bash
# 纯 CPU：校验插件加载、token 排布、embedding 掩码与 mRoPE 是否与 Hugging Face 一致
python scripts/verify_tm2s_parity.py --model-name-or-path ./dots.scribe-bf16

pytest -v
```

## 常见问题

**提示 "vLLM plugin 'dots_scribe_tm2s' is not registered"** — 请在 vLLM 所在环境中安装 `dots.scribe`（`pip install --no-deps -e .`），仅设置 `PYTHONPATH` 不够。

**时间戳漂移** — 确认服务带有 `--mm-processor-cache-gb 0 --no-enable-prefix-caching` 及 TM2S 环境变量。可用 `dots.scribe-serve --model-name-or-path ./dots.scribe-bf16 --dry-run` 查看实际命令。

**FlashInfer 采样器 JIT 报错** — 启动前执行 `export VLLM_USE_FLASHINFER_SAMPLER=0`。

**退出码 2** — 单次推理可用 `--format json` 检查 `raw_text` 和 `finish_reason`；若为 `length`，请缩短音频，或在上下文仍有余量时调大 `--max-tokens`。多块拼接不会保留分块原文，聚合结果的 `raw_text` 为空；请查看标准错误中的分块序号（从 0 开始）、时间范围和原因。

- 长音频分块被截断、异常结束或无法从非严格 JSON 中恢复任何片段时，SDK 抛出 `IncompleteChunkError`，CLI 不写入或覆盖结果文件。若提示 `length`，请在上下文预算内增大 `--max-tokens` 或缩短 `--chunk-duration-s`。
- 非严格 JSON 中仍有可用片段时，SDK 发出警告并返回 `strict_json_ok=False`。CLI 保留可恢复的输出并返回 `2`。正常结束且格式合法的静音分块允许为空。

**`--repeat` 退出码 3** — 多次贪心输出不一致，请确认服务使用启动器默认参数。

**单条音频最长多长** — 启动器默认上限为 20 分钟、50 MiB，实际可转写时长还取决于[上下文预算](#音频时长)。更长的录音请参考[实验性长音频方案与跨块拼接风险](#小时级长音频处理)。

**`--backend hf` 报错 "requires optional HF dependencies"** — 请安装 Transformers 方案：`pip install -e ".[hf]" -c constraints/recommended.txt`。

## 局限性

- **单次音频时长**：单次请求上限与分块建议请参照[音频时长](#音频时长)。
- **跨块拼接**可能把同一个人拆成多人，也可能将同时发言的不同人合并。发言很短或混响很强时，尤其需要人工复核。
- **极端声学场景**：强背景噪声、严重削波，或多位音色相近的说话人同时抢话时，仍可能出现说话人混淆或极短插话漏检。
- **隐私与授权**：转写包含个人信息的录音前，请确保已获得合法授权及相关人员同意。
