<div align="center">

<img src="assets/logo.png" alt="dots.scribe" width="300" height="65">

<p><a href="https://studio.dots.ai/"><img src="assets/dots_studio.png" alt="by dots studio" width="137" height="28"></a></p>

<h3>直面鸡尾酒会难题：多说话人语音转写与日志</h3>

<p><b>dots.scribe-mini</b> · <a href="#mini-speech-cpp">speech.cpp 单次最长 <b>20 分钟</b></a> · <a href="#mini-40min">离线 vLLM 单次最长 <b>40 分钟</b></a></p>

<p><a href="https://huggingface.co/dots-studio/dots.scribe-mini"><img src="https://img.shields.io/badge/dots.scribe--mini-BF16-624AFF.svg" alt="dots.scribe-mini BF16"></a> <a href="https://huggingface.co/dots-studio/dots.scribe"><img src="https://img.shields.io/badge/dots.scribe-30B_BF16-007868.svg" alt="dots.scribe 30B BF16"></a> <a href="https://huggingface.co/dots-studio/dots.scribe-fp8"><img src="https://img.shields.io/badge/dots.scribe--fp8-30B_FP8-0072B2.svg" alt="dots.scribe-fp8 30B FP8"></a></p>

<p><a href="https://huggingface.co/collections/dots-studio/dotsscribe"><img src="https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-dots.scribe_Collection-FFD21E.svg" alt="Hugging Face 模型合集"></a> <a href="https://modelscope.cn/models/dots-studio/dots.scribe-mini"><img src="https://img.shields.io/badge/ModelScope-Mini_BF16_%28earlier%29-624AFF.svg" alt="ModelScope Mini BF16（早期版本）"></a> <a href="https://modelscope.ai/models/dots-studio/dots.scribe"><img src="https://img.shields.io/badge/ModelScope-30B_BF16-624AFF.svg" alt="ModelScope BF16"></a> <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-green.svg" alt="License: Apache-2.0"></a></p>

<p><img src="https://img.shields.io/badge/Python-3.10--3.14-3776AB.svg" alt="Python 3.10-3.14"> <img src="https://img.shields.io/badge/vLLM_Mini-0.35.0-624AFF.svg" alt="vLLM Mini 0.35.0"> <img src="https://img.shields.io/badge/vLLM_30B-0.32.0-orange.svg" alt="vLLM 30B 0.32.0"> <img src="https://img.shields.io/badge/Output-JSON_%7C_RTTM_%7C_SRT_%7C_VTT-brightgreen.svg" alt="Output: JSON, RTTM, SRT, VTT"></p>

<p><a href="https://huggingface.co/spaces/dots-studio/dots-scribe"><img src="https://img.shields.io/badge/%F0%9F%A4%97_HF_Space-Try_FP8-FFD21E.svg" alt="在 Hugging Face Space 体验 FP8"></a> <a href="https://studio-dots-ai.github.io/dots.scribe/"><img src="https://img.shields.io/badge/Demo-9_Examples-6D48C7.svg" alt="交互演示"></a> <a href="https://arxiv.org/pdf/2612.37240"><img src="https://img.shields.io/badge/arXiv-2612.37240-B31B1B.svg" alt="arXiv:2612.37240"></a></p>

**[评测表现](#评测表现)** · **[快速开始](#快速开始)** · **[输出格式](#输出格式)** · **[TM2S 原理](#tm2s-工作原理)** · **[使用文档](docs/USAGE_zh.md)** · **[技术报告](https://arxiv.org/pdf/2612.37240)**

<p><a href="README.md">English</a> | <b>简体中文</b></p>

</div>

> **CHiME-8 NOTSOFAR-1 盲测** · Mini 的持续叠讲召回率为 **93.02%**。30B 的持续叠讲召回率为 **91.90%**，DER 为 **5.43%**。[评测总览](#评测表现) · [Mini 对比结果](#mini-benchmarks)

## 最新动态

> [!IMPORTANT]
> **建议将长录音按 20 分钟切分。** [speech.cpp](#mini-speech-cpp) 单次最长支持 20 分钟。[离线 vLLM](#mini-40min) 无需额外参数即可处理最长 40 分钟的音频，但 40 分钟场景的评测仍不完整。

- **2026-12-24** · **dots.scribe-mini 已支持通过 [speech.cpp 集成分支](https://github.com/nemoramo/speech.cpp/tree/dots-scribe-mini-tm2s) 在 Metal 或 CPU 上本地运行。** 单次最长 **20 分钟**，输出包含说话人标签和分段时间戳。[快速开始](#mini-speech-cpp)
- **2026-12-23** · **[dots.scribe-mini（BF16）](https://huggingface.co/dots-studio/dots.scribe-mini) 已开放下载。** Mini 基于 [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B)，以 [dots.scribe 30B](https://huggingface.co/dots-studio/dots.scribe) 为教师模型进行知识蒸馏，随后沿用 30B 模型的强化学习方法进行训练。六组会议宏平均 cpWER/cpCER 为 **14.88%**，DER 为 **6.26%**。[与 30B、MOSS 和 Nemotron 3.5 对比](#mini-benchmarks)
- **2026-12-22** · 正式发布 [dots.scribe 技术报告](https://arxiv.org/pdf/2612.37240)（`arXiv:2612.37240`），完整介绍 2 秒交错十进制时间锚点（TM2S）、双轨多人合成数据管线、64K 上下文 SFT 与 GSPO-token 后训练方案，以及双语长短会议集、CHiME-8 NOTSOFAR-1、开放域 OOD 对话与单人 ASR 回归全量评测结果。
- **2026-12-21** · 实验性的[长音频拼接方案](docs/USAGE_zh.md#小时级长音频处理)新增分块完整性检查，改进了重叠切块边界处的短发言去重，并按最终转写结果校验说话人数。

## 评测表现

![端到端评测总览，含 dots.scribe 30B 和 Mini 在六组中英文会议及 NOTSOFAR-1 上的成绩](assets/benchmark_overview.png)

| 评测集 | 模型 | tcp@5s ↓ | DER@0.25s ↓ | SOR@0.6s ↑ |
| --- | --- | ---: | ---: | ---: |
| 中英文会议六组宏平均 | dots.scribe 30B | **14.62%** | 6.28% | **84.57%** |
| 中英文会议六组宏平均 | dots.scribe-mini | 15.23% | **6.26%** | 81.42% |
| NOTSOFAR-1 | dots.scribe 30B | **23.25%** | **5.43%** | 91.90% |
| NOTSOFAR-1 | dots.scribe-mini | 25.56% | 6.26% | **93.02%** |

Mini 均使用 **vLLM BF16 + XGrammar + AntiRep**。六组成绩取 AMI、AliMeeting 和 AISHELL-4 长短会议的宏平均，共 2,359 条音频。NOTSOFAR-1 包含 160 场单通道盲测会议。`tcp@5s` 采用 5 秒时间约束，英文按词、中文按字计错。持续叠讲召回率（SOR）统计持续至少 600 ms 的叠讲事件中，时间覆盖率达到 50% 的比例。

**DER 评测口径**　六组会议使用 `final600` 参考标注，仅对单人发言内的停顿按 600 ms 阈值做规范化。NOTSOFAR-1 使用未经修改的官方标注。两项评测均计入叠讲，参考标注边界前后各 250 ms 不计分。

## 简介

**dots.scribe** 为同时发言的说话人保留独立、时间重叠的片段，直接输出包含说话人、起止时间和文本的 JSON。**Mini** 基于 Qwen3-ASR-1.7B，适合轻量本地推理。**30B** 基于 Qwen3-Omni MoE Thinker，在上面的会议评测中转写错误率更低。

<div align="center">
  <img src="assets/demo_zh.gif" alt="dots.scribe：谁在说、何时说、说了什么" width="420" height="420">
</div>

> 🤗 **[在 Hugging Face Space 体验 FP8](https://huggingface.co/spaces/dots-studio/dots-scribe)** · 点击试听 5 段中英文会议样本，转写同步高亮。只有转写自己上传或录制的音频（最长 3 分钟）才消耗 ZeroGPU 额度。
>
> 🎧 **[浏览全部 9 个示例](https://studio-dots-ai.github.io/dots.scribe/)** · 试听 8 段会议录音和《乌鸦与麻雀》片段。点击任意一句转写，即可听到对应音频，查看哪些人在同时说话。

- 🎙️ **30B 重叠语音检出**：面对真实会议中的插话与叠讲，为同时发言的说话人输出独立且时间重叠的片段（**CHiME-8 NOTSOFAR-1** 持续重叠召回率 **91.90%**；6 个会议集 **84.57%**），单次推理覆盖中、英、粤语与语码转换。
- ⏱️ **TM2S 时间锚定**：在音频 token 序列内交错插入整秒文本锚点，为长音频提供密集时间参照。
- 🧾 **严格 JSON，多格式导出**：经校验的 `{speaker_count, segments[]}` 契约，内置 `RTTM`、`SRT`、`VTT` 导出。
- 🚀 **30B 推理服务**　BF16 和 FP8 共用 vLLM `0.32.0` 启动器和 TM2S 插件，也支持可选的 Transformers 本地推理。

## 快速开始

<a id="mini"></a>

### dots.scribe-mini

复现 Mini 评测结果或转换 GGUF 时，请使用 [Hugging Face 上的当前 BF16 权重](https://huggingface.co/dots-studio/dots.scribe-mini)。[ModelScope 提供早期版本](https://modelscope.cn/models/dots-studio/dots.scribe-mini)。

<a id="mini-speech-cpp"></a>

#### speech.cpp · Metal / CPU

首次使用请先[编译 speech.cpp 并将 Mini 转换为 GGUF](docs/MINI.md#speech-cpp)。在 speech.cpp 目录下运行以下命令，输入最长 **20 分钟**的 WAV 音频。macOS 默认构建使用 Metal，如需 CPU 推理可加 `--device cpu`。

```bash
./build/speech asr ./dots.scribe-mini-Q8_0.gguf --speakers --timestamps --format json meeting.wav
```

C++ 推理默认启用 `json-antirep`。每次调用都会重新计时并分配说话人编号。

#### Transformers

Mini 的 Transformers 和离线 vLLM 入口均默认启用 **XGrammar**（约束 JSON 结构）和 **AntiRep**（抑制复读），无需额外开关。

用独立的 Python 3.12 环境，在本仓库根目录执行以下命令。首次运行会下载 4.70 GB 权重，音频在本地处理。

```bash
python3.12 -m venv .venv-mini
source .venv-mini/bin/activate
python -m pip install -e '.[mini]'
dots.scribe-mini meeting.wav --device cpu --output transcript.json
```

支持 BF16 的 NVIDIA GPU 可将参数改为 `--device cuda`。Mini 直接使用 Transformers，输入和输出共享 81,920 个 token。[推理说明](docs/MINI.md)

<a id="mini-40min"></a>

#### Mini 的 vLLM 离线推理

另建 Python 3.12 环境，安装 Mini 专用的 vLLM 依赖。该入口使用 BF16、TM2S、XGrammar 和 AntiRep。

```bash
python3.12 -m venv .venv-mini-vllm
source .venv-mini-vllm/bin/activate
python -m pip install -e '.[mini-vllm]'
VLLM_WORKER_MULTIPROC_METHOD=spawn python -m dots_scribe.mini_vllm meeting.wav --output transcript.json
```

**单次支持最长 40 分钟，推荐使用 20 分钟分段。** 音频不超过 20 分钟时默认预留 22,000 个输出 token，也是目前最推荐的分段长度（40 分钟场景的评测仍在完善中）。超过 20 分钟时，上述离线 vLLM 命令会自动扩大音频缓存并将默认输出预算提高到 44,000 个 token；发言密集或含长静默时仍可能达到上限或影响稳定性，建议按需拆分为 20 分钟分段处理。

### dots.scribe 30B · BF16 / FP8

> [!IMPORTANT]
> **默认单次最多 20 分钟。** `dots.scribe-serve` 为 BF16 和 FP8 设置每段 1,200 秒、50 MiB 的上限。[FP8 已实测单次转写 20 分钟](docs/USAGE_zh.md#fp8-单次转写-20-分钟)。更长录音可使用实验性的 [`--long-audio`](docs/USAGE_zh.md#小时级长音频处理) 分块并对齐说话人，详见 [Issue #1](https://github.com/studio-dots-ai/dots.scribe/issues/1)。
>
> BF16 和 FP8 的 **64K（65,536 个 token）上下文**由提示词、音频、时间标记和转写结果共用。按 64K 预留 22,000 个输出 token，[仅从上下文估算](docs/USAGE_zh.md#音频时长)约可容纳 48 分钟音频。启动器默认使用 40,960 个 token。

**1. 安装**

CUDA 12.9 服务示例使用 Python 3.12 和具备兼容 GPU 的 Linux 环境。客户端支持 Python 3.10–3.14。

```bash
git clone https://github.com/studio-dots-ai/dots.scribe.git dots-scribe
cd dots-scribe
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints/recommended.txt \
  --extra-index-url https://wheels.vllm.ai/0.32.0/cu129 \
  --extra-index-url https://download.pytorch.org/whl/cu129 \
  "vllm==0.32.0+cu129" "torch==2.13.0+cu129" ".[vllm]"
```

仅客户端、Transformers、Docker 与开发环境的安装方式见 [docs/USAGE_zh.md](docs/USAGE_zh.md#安装方案)。

**2. 启动服务**

BF16 和 FP8 均使用 **vLLM 0.32.0** 和 `dots.scribe-serve` 的默认配置。服务地址为 `http://127.0.0.1:8000`，模型名为 `dots-scribe`。默认单卡（TP 1），上下文 40,960 个 token，显存使用比例 90%，最多 16 条并发序列，保留编译和 CUDA Graph。两种权重的 `--dtype` 均保留 `bfloat16`，vLLM 从权重配置读取 FP8 量化信息。

在 [dots.scribe 模型合集](https://huggingface.co/collections/dots-studio/dotsscribe) 中选择权重。使用 `hf download` 时，请填写下表中的 Hugging Face 仓库名。

<div align="center">

| 精度 | 模型仓库 | 权重包大小 | 本地目录 | 使用说明 |
|:---:|:---:|:---:|:---:|:---:|
| FP8 | [dots-studio/dots.scribe-fp8](https://huggingface.co/dots-studio/dots.scribe-fp8) | 34.5 GB | `./dots.scribe-fp8` | 需要支持分块 FP8 计算的 GPU |
| BF16 | [dots-studio/dots.scribe](https://huggingface.co/dots-studio/dots.scribe)<br>[ModelScope](https://modelscope.ai/models/dots-studio/dots.scribe) | 63.5 GB | `./dots.scribe-bf16` | 原始微调精度 |

</div>

**FP8**

```bash
hf download dots-studio/dots.scribe-fp8 --local-dir ./dots.scribe-fp8
dots.scribe-serve --model-name-or-path ./dots.scribe-fp8
```

**BF16**

```bash
hf download dots-studio/dots.scribe --local-dir ./dots.scribe-bf16
dots.scribe-serve --model-name-or-path ./dots.scribe-bf16
```

> **⚠️ 重要：** **若直接调用 `vllm serve`，务必传入 `--mm-processor-cache-gb 0 --no-enable-prefix-caching`**，否则时间戳可能漂移。`dots.scribe-serve` 会自动带上这两个参数。详见 [手动运行 `vllm serve`](docs/USAGE_zh.md#手动运行-vllm-serve)。

**3. 转写音频：**

在第二个终端激活同一环境，将 `sample.wav` 替换为你的音频文件。客户端默认使用训练原版提示词和贪心解码。

仅向获准处理该录音的服务发送音频。

```bash
dots.scribe --server http://127.0.0.1:8000 --audio sample.wav                          # 严格 JSON
dots.scribe --server http://127.0.0.1:8000 --audio sample.wav --format srt -o out.srt  # 字幕
```

```python
from dots_scribe import DotsScribeClient

client = DotsScribeClient(base_url="http://127.0.0.1:8000", model="dots-scribe")
result = client.transcribe("sample.wav")
print(result.to_text())  # 另有 to_json()、to_rttm()、to_srt()、to_vtt()
```

dots.scribe 共同第一作者 Jing Peng（[@PigeonDan1](https://github.com/PigeonDan1)）在 [PR #2](https://github.com/studio-dots-ai/dots.scribe/pull/2) 中提供了可选的[长音频跨块说话人拼接方案](docs/USAGE_zh.md#小时级长音频处理)（recipe）。

> [!NOTE]
> 长音频拼接是一项实验性功能。跨块说话人对齐偶尔可能引入人数偏差，尤其是在短发言或重叠发言场景下。对于上下文窗口能够覆盖的录音，建议优先使用单次推理。

不想起 GPU 服务？可用 Hugging Face Transformers 本地推理（`python -m pip install ".[hf]" -c constraints/recommended.txt`）：

```bash
dots.scribe --backend hf --model-name-or-path ./dots.scribe-bf16 --audio sample.wav --format text
```

## 输出格式

```json
{
  "speaker_count": 2,
  "segments": [
    {
      "speaker": "speaker_0",
      "start_s": 0.42,
      "end_s": 3.18,
      "text": "大家早上好，我们先过一下今天的发布检查项。"
    },
    {
      "speaker": "speaker_1",
      "start_s": 2.85,
      "end_s": 5.46,
      "text": "好的，单元测试已经全部通过了。"
    }
  ]
}
```

> **💡 提示：** 两个片段在 `2.85 s – 3.18 s` 重叠，因为此时两人同时说话；dots.scribe 会如实保留两个片段，不会为了消除重叠而修改时间戳。

通过 `--format compact-json | json | rttm | srt | vtt | text` 切换输出格式。字段说明与示例见 [docs/USAGE_zh.md](docs/USAGE_zh.md#输出格式参考)。

<a id="mini-benchmarks"></a>

## Mini、30B、MOSS 与 Nemotron 3.5 Transcribe

![dots.scribe-mini, dots.scribe 30B, MOSS-Transcribe-Diarize, Nemotron 3.5 Transcribe](assets/benchmark_mini.png)

上图转写指标采用不带时间约束的 cpWER/cpCER。在 160 场 NOTSOFAR-1 单通道盲测中，Mini 的持续叠讲召回率最高（93.02%），30B 的转写错误率和说话人分离错误率最低（cpWER 22.50%，DER 5.43%）。

Mini 使用 **vLLM BF16 + XGrammar + AntiRep**。在六组会议上，Mini 和 MOSS-Transcribe-Diarize 的宏平均 DER 分别为 **6.26%** 和 **9.44%**。Nemotron 的 cpWER/cpCER 取自不含时间戳的转写，分离与叠讲指标来自内置 Sortformer。[完整数据与评测口径](docs/MINI.md#results)

## TM2S 工作原理

dots.scribe 在训练中使用 **TM2S**（2 秒交错时间锚点）：在 `<|audio_pad|>` 占位符序列中按精确帧偏移交错插入整秒文本锚点（`"0"`、`"2"`、`"4"` …），把音频 token 锚定到真实时间轴上。音频特征只写入 `<|audio_pad|>` 位置，锚点则是普通文本 token。

<div align="center">
  <img src="assets/tm2s_architecture.png" alt="TM2S：2 秒交错时间锚点" width="860" height="484">
</div>

推理侧与训练严格一致所需的 4 项运行时条件见 [docs/USAGE_zh.md](docs/USAGE_zh.md#tm2s-一致性条件)。

## 引用

```bibtex
@misc{ma2026dotsscribetechnicalreport,
  title         = {dots.scribe Technical Report},
  author        = {Yufeng Ma and Jing Peng and Junfeng Tian and Da Zheng and Bohan Li and Hankun Wang and Shi Lian and Changtao Li and Chiyang Zeng and Yun Xing and Yun Tian and La Mi and Hongye Luan and Colin Zhang and Shuai Wang and Kai Yu},
  year          = {2026},
  eprint        = {2612.37240},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SD},
  url           = {https://arxiv.org/pdf/2612.37240}
}
```

## 开源协议

源代码基于 [Apache License 2.0](LICENSE) 开源；模型权重单独发布，遵循对应模型页公布的协议条款。可选长音频聚类模块涉及的第三方开源声明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。dots.scribe 基于 [Qwen3-Omni](https://github.com/QwenLM/Qwen3-Omni) 架构、Hugging Face [Transformers](https://github.com/huggingface/transformers) 与 [vLLM](https://github.com/vllm-project/vllm) 构建，为独立研发项目，与 Qwen 团队及 vLLM 项目无隶属或背书关系。转写包含个人信息的录音前，请确保已获得相关人员同意。
