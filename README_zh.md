<div align="center">

<a href="#minicpm-o-55"><img src="./assets/minicpmo5dot5/minicpm-o-5_5_zh.png" alt="MiniCPM-o 5.5 · 原生全双工全模态智能体模型，35B-A3B MoE" width="100%"></a>

**MiniCPM-o 5.5 · 边听边看边说，边思考边行动。**

<p>
  <strong><a href="#minicpm-o-55">MiniCPM-o 5.5</a></strong>&nbsp;35B-A3B
  &emsp;
  <strong><a href="./docs/minicpm_v4dot7_zh.md">MiniCPM-V 4.7</a></strong>&nbsp;<a href="https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B" title="MiniCPM-V 4.7 35B-A3B on Hugging Face">🤗</a>&nbsp;35B-A3B&nbsp;<a href="https://huggingface.co/openbmb/MiniCPM-V-4.7-1B" title="MiniCPM-V 4.7 1B on Hugging Face">🤗</a>&nbsp;1B&nbsp;<a href="https://huggingface.co/spaces/openbmb/MiniCPM-V-4.7-Demo" title="MiniCPM-V 4.7 Demo">🤖</a>
</p>

<p>
  <sub><a href="https://platform.modelbest.cn/playground/duplex">官方体验平台</a> &nbsp;·&nbsp; <a href="https://platform.modelbest.cn/console/docs/api/realtime-o5">API 指南</a> &nbsp;|&nbsp; 中文 · <a href="./README_en.md">English</a></sub>
</p>

</div>

## 最新动态

- **2026-12-23** 🔥🔥🔥 我们正式发布 **MiniCPM-o 5.5 API**。MiniCPM-o 5.5 是全球首个原生全双工全模态智能体模型，能够边听边看边说，边思考边行动。欢迎前往[**官方体验平台**](https://platform.modelbest.cn/playground/duplex)试用，或参考 [**API 指南**](https://platform.modelbest.cn/console/docs/api/realtime-o5) 将模型接入你的应用。
- 2026-10-28 · 我们开源了 [MiniCPM-OCR 套件](https://github.com/OpenBMB/MiniCPM-OCR)，包含两个模型，兼顾**快速准确解析与质量把关**：**MiniCPM-OCR 1.0**（基于 **MiniCPM-V 4.6**，Real5-OmniDocBench 与 OCRBench v2 SOTA）和用于结果正确性检查的 **MiniCPM-OCR Jev**。
- **2026-10-15** · 我们发布了 MiniCPM-V 4.7 的 **DSpark 投机采样头**，两个尺寸均提供 **BF16 和 GGUF 版本**：**1B**（[**DSpark-BF16**](https://huggingface.co/openbmb/MiniCPM-V-4.7-1B-DSpark)、[**DSpark-GGUF**](https://huggingface.co/openbmb/MiniCPM-V-4.7-1B-DSpark-gguf)）和 **35B-A3B**（[**DSpark-BF16**](https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B-DSpark)、[**DSpark-GGUF**](https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B-DSpark-gguf)）。
- **2026-10-12 · MiniCPM-V 4.7 发布** — 首个端侧无损流畅运行的开源 MoE 模型，刷新多模态性能—效率帕累托前沿。[查看这一代的新变化](./docs/minicpm_v4dot7_zh.md)。

## MiniCPM-o 5.5

MiniCPM-o 5.5 是全球首个**原生全双工全模态智能体模型**，采用 35B-A3B MoE 架构，支持移动端本地流畅的全双工全模态交互。模型能够在连续的语音和视频交互中自主调用工具，做到**边听边看边说，边思考边行动**。

- **🛠️ 全双工原生工具调用。** 我们将 Omni-Flow 扩展为 **OmniAgent-Flow**，保留时分复用机制，支持变长的思考与工具调用，无需中断对话。
- **🏆 开源领先的全双工全模态能力。** 在全双工视听评测 **Omni-StreamingEval** 与全双工语音评测 **FDB v1.5** 上刷新开源 SOTA，**领先 Doubao-Seed-Realtime-1.0 和 GPT-Live-1**。模型在扩展音频与全模态能力的同时，图文理解与语言推理相比 MiniCPM-V 4.7 35B-A3B 不退化，全模态与音频理解达到 100B 以下最强水平。
- **⚡ 移动端本地实时交互。** **LES 2.0** 将 MoE 专家预读从解码阶段扩展至预填充阶段。经过端侧优化，内存占用从 42.4 GiB 降至 7.58 GiB，减少 **82%**，整帧判定的 P95 延迟从 2.28 秒降至 **0.88 秒**。
- **🧩 高度可定制的全双工交互。** 通过 **[DuFlex](./docs/DuFlex.md)**，开发者可以指定模型关注摄像头或屏幕画面中的哪些变化、何时调用工具，还可以选择语音播报，或仅通过高亮标注和动态卡片展示结果。

### CPM-o Desktop

**[CPM-o Desktop](https://github.com/OpenBMB/CPM-o-Desktop)** 是专为 MiniCPM-o 5.5 优化的全双工全模态桌面智能体框架。你可以在桌面端与 MiniCPM-o 5.5 进行实时语音和视频对话。接入 **Codex、Claude Code 等 Agent Harness** 后，你可以一边与模型交谈，一边让它们在后台处理复杂任务。框架统一管理任务并发、状态和结果回传，让开发者可以沿用熟悉的工具调用方式。

### 开源进展

<p align="center">
  <a href="./docs/minicpm_o5dot5_zh.md#模型权重"><img src="./assets/minicpmo5dot5/coming-soon.svg" alt="MiniCPM-o 5.5 模型权重、推理代码和部署指南即将发布。" width="100%"></a>
</p>

### 性能评估

我们从全双工交互能力和各模态基础能力两个维度对 MiniCPM-o 5.5 进行系统评估。

#### 全双工全模态交互与智能体评测

[![MiniCPM-o 5.5 · 全双工评测雷达图](./assets/minicpmo5dot5/duplex_radar_zh.png)](./assets/minicpmo5dot5/duplex_radar_zh.png)

[![MiniCPM-o 5.5 · 全双工视听、语音与智能体评测对比](./assets/minicpmo5dot5/duplex_table_zh.png)](./assets/minicpmo5dot5/duplex_table_zh.png)

在现有的全模态双工、音频双工及全双工语音智能体评测的基础上，我们进一步引入了 [**OmniLiveAct**](./docs/OmniLiveAct_zh.md)，将评测范围拓展至全双工全模态智能体场景。该基准系统评估模型能否在持续接收音视频输入的过程中，准确识别**视觉事件、音频事件和音画联合事件**，并在恰当时机调用相应工具，以完成用户指定的任务。

#### 基础能力评测

[![MiniCPM-o 5.5 · 单工评测雷达图](./assets/minicpmo5dot5/simplex_radar.png)](./assets/minicpmo5dot5/simplex_radar.png)

**图文理解**

[![MiniCPM-o 5.5 · 单工评测表 1](./assets/minicpmo5dot5/simplex_table_1.png)](./assets/minicpmo5dot5/simplex_table_1.png)

**文本能力**

[![MiniCPM-o 5.5 · 单工评测表 2](./assets/minicpmo5dot5/simplex_table_2.png)](./assets/minicpmo5dot5/simplex_table_2.png)

**全模态理解**

[![MiniCPM-o 5.5 · 单工评测表 3](./assets/minicpmo5dot5/simplex_table_3.png)](./assets/minicpmo5dot5/simplex_table_3.png)

**音频理解与语音生成**

[![MiniCPM-o 5.5 · 音频理解与语音生成评测表](./assets/minicpmo5dot5/simplex_table_4.png)](./assets/minicpmo5dot5/simplex_table_4.png)

## MiniCPM-V 4.7

MiniCPM-V 4.7 是 MiniCPM-V 系列的最新模型，提供 **35B-A3B 和 1B 两种规格**，其中 35B-A3B 是 MiniCPM-V 系列首个 MoE 模型。主要特点包括：

- **🚀 性能与效率的新帕累托前沿。** MiniCPM-V 4.7 以 35B-A3B 与 1B 分别刷新了多模态大模型的性能—效率的帕累托前沿。在 Instruct 模式下，35B-A3B **以更短的推理时间取得比 Qwen3.6 35B-A3B 更高的综合得分**；1B 版本相比 MiniCPM-V 4.6 持续提升基础能力，并在**综合得分和推理效率上均显著领先 Qwen3.5 0.8B**。
- **📱 首个端侧无损流畅的开源 MoE**。基于最新的 [LES（前瞻专家调度）](https://github.com/OpenBMB/llama.cpp-omni/blob/main/docs/les/lookahead-expert-scheduling.zh.md) 推理加速技术，MiniCPM-V 4.7 35B-A3B 成为首个支持端侧无损流畅运行的开源 MoE 模型，在 iPhone 17 Pro Max 上以**仅 3GB 内存**达到 **13+ token/s 的解码速度**。我们也适配了 **DSpark 投机采样**，并提供 **1B**（[**DSpark-BF16**](https://huggingface.co/openbmb/MiniCPM-V-4.7-1B-DSpark)、[**DSpark-GGUF**](https://huggingface.co/openbmb/MiniCPM-V-4.7-1B-DSpark-gguf)）和 **35B-A3B**（[**DSpark-BF16**](https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B-DSpark)、[**DSpark-GGUF**](https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B-DSpark-gguf)）的投机采样头。
- **🛠️ 多平台支持，开发者友好。** MiniCPM-V 4.7 同时支持 iOS、安卓和鸿蒙，并适配Intel、AMD、Arm、瑞芯微、后摩等芯片平台，覆盖更多移动设备与本地计算场景。同步开源 [Self-Replay Fine-Tuning (SRFT)](https://openbmb.cn/blog/self-replay-fine-tuning) 微调方案，帮助开发者低成本扩展模型能力和减少遗忘，方便二次开发。

### 刷新性能与推理效率的帕累托前沿

<p align="center">
  <a href="./assets/minicpmv4.7/performance_efficiency_frontier_zh.png"><img src="./assets/minicpmv4.7/performance_efficiency_frontier_zh.png" alt="MiniCPM-V 4.7 35B-A3B 和 1B 的平均评测得分与推理时间对比；星形和圆形为非思考模式，菱形为思考模式。" width="760"></a>
</p>

<a name="无损且流畅的-moe-端侧推理"></a>

<p align="center">
  <a href="./assets/minicpmv4.7/moe_speed_comparison_zh.gif"><img src="./assets/minicpmv4.7/moe_speed_comparison_zh.gif" alt="MiniCPM-V 4.7 35B-A3B 端侧推理效率对比：左侧为优化后，右侧为优化前。" width="420"></a>
</p>

<a name="模型权重"></a>
[模型指南](./docs/minicpm_v4dot7_zh.md) · [模型权重与 DSpark 采样头](./docs/minicpm_v4dot7_zh.md#模型权重) · [性能评估](./docs/minicpm_v4dot7_zh.md#性能评估) · [端侧推理](./docs/minicpm_v4dot7_zh.md#端侧能力与效率) · [典型示例](./docs/minicpm_v4dot7_zh.md#典型示例) · [使用说明](./docs/minicpm_v4dot7_zh.md#使用说明)

## MiniCPM-o 4.5

MiniCPM-o 4.5 是 MiniCPM-o 系列的最新模型，是一个 **9B 端到端全模态模型**。它可以在生成语音和文字的同时持续接收视频与音频输入，实现边看、边听、边说的实时交互。

**模型亮点：**

- **🔥 接近 Gemini 2.5 Flash 的视觉能力。** 在 OpenCompass 的 8 项主流基准上取得 77.6 的平均分。**仅 9B 参数，视觉理解超过 GPT-4o 和 Gemini 2.0 Pro**，并在同一模型中支持指令模式与思考模式。
- **🎙 强大的语音能力。** 支持音色可配置的中英双语实时语音对话，对话**更加自然、富有表现力且稳定**。也可通过简单的参考音频进行**声音克隆和角色扮演**，声音克隆表现超越 CosyVoice2 等优秀 TTS 工具。
- **🎬 全双工、可主动的实时交互。** 以端到端的方式同时处理实时连续的视频和音频输入流，并同步生成文本和语音输出流，且互不阻塞。这**使得 MiniCPM-o 4.5 能够同时“看、听、说”**，提供流畅的实时全模态对话体验。除了被动响应，模型还能进行主动交互，例如基于对场景的实时持续理解，主动发起提醒或评论。

### 最新动态

- **2026-05-17** · 发布 MiniCPM-o 4.5 的 [API 服务](./docs/api.md)。

<p align="center">
  <a href="https://www.youtube.com/watch?v=6UzC-O1Q-1U"><img src="./assets/minicpmo4_5/video_play.png" alt="观看 MiniCPM-o 4.5 全双工多模态实时交互演示，点击前往 YouTube。" width="420"></a>
</p>

<!-- [在线体验](https://minicpmo45.modelbest.cn) · [本地 Demo 部署](./docs/minicpm_o4dot5_zh.md#本地-demo-部署) · [典型示例](./docs/minicpm_o4dot5_zh.md#典型示例) · [模型局限性](./docs/minicpm_o4dot5_zh.md#模型局限性) · [评测结果](./docs/minicpm_o4dot5_zh.md#性能评估) -->

<a name="模型库"></a>
<a name="选择模型"></a>

## 模型概览

<table>
  <thead>
    <tr>
      <th align="left" width="140" nowrap="nowrap"></th>
      <th align="left"><b>MiniCPM-V 4.7</b></th>
      <th align="left"><b>MiniCPM-o 4.5</b></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td nowrap="nowrap"><b>模型规格</b></td>
      <td>35B-A3B MoE · 1B</td>
      <td>9B 端到端全模态模型</td>
    </tr>
    <tr>
      <td nowrap="nowrap"><b>核心能力</b></td>
      <td>单图、多图、文档与视频理解</td>
      <td>视觉理解、语音理解与生成</td>
    </tr>
    <tr>
      <td nowrap="nowrap"><b>技术特性</b></td>
      <td>4 倍/16 倍混合视觉 token 压缩；35B-A3B 端侧无损流畅推理</td>
      <td>全双工多模态实时交互，生成语音与文字时持续接收音视频输入</td>
    </tr>
    <tr>
      <td nowrap="nowrap"><b>模型指南</b></td>
      <td><a href="./docs/minicpm_v4dot7_zh.md">MiniCPM-V 4.7 模型指南</a></td>
      <td><a href="./docs/minicpm_o4dot5_zh.md">MiniCPM-o 4.5 模型指南</a></td>
    </tr>
    <tr>
      <td nowrap="nowrap"><b>效果示例</b></td>
      <td><a href="./docs/minicpm_v4dot7_zh.md#典型示例">典型示例</a></td>
      <td><a href="./docs/minicpm_o4dot5_zh.md#典型示例">典型示例</a></td>
    </tr>
    <tr>
      <td nowrap="nowrap"><b>评测结果</b></td>
      <td><a href="./docs/minicpm_v4dot7_zh.md#性能评估">性能评估</a></td>
      <td><a href="./docs/minicpm_o4dot5_zh.md#性能评估">性能评估</a></td>
    </tr>
  </tbody>
</table>

## 开始使用

<table>
  <thead>
    <tr>
      <th align="center"><b>MiniCPM-V 4.7</b></th>
      <th align="center"><b>MiniCPM-o 4.5</b></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><a href="./docs/minicpm_v4dot7_zh.md#模型权重">模型权重</a></td>
      <td align="center"><a href="./docs/minicpm_o4dot5_zh.md#模型权重">模型权重</a></td>
    </tr>
    <tr>
      <td><a href="./docs/minicpm_v4dot7_zh.md#基于-transformers-推理">HF</a> · <a href="https://github.com/OpenSQZ/MiniCPM-V-CookBook/blob/main/deployment/vllm/minicpm-v4_7_vllm_zh.md">vLLM</a> · <a href="https://github.com/OpenSQZ/MiniCPM-V-CookBook/blob/main/deployment/sglang/minicpm-v4_7_sglang_zh.md">SGLang</a> · <a href="https://github.com/OpenSQZ/MiniCPM-V-CookBook/blob/main/deployment/ollama/minicpm-v4_7_ollama_zh.md">Ollama</a> · <a href="https://github.com/OpenSQZ/MiniCPM-V-CookBook/blob/main/deployment/llama.cpp/minicpm-v4_7_llamacpp_zh.md">llama.cpp</a></td>
      <td><a href="./docs/minicpm_o4dot5_zh.md#基于-transformers-推理">HF</a> · <a href="https://github.com/OpenSQZ/MiniCPM-V-CookBook/blob/main/deployment/vllm/minicpm-o4_5_vllm_zh.md">vLLM</a> · <a href="https://github.com/OpenSQZ/MiniCPM-V-CookBook/blob/main/deployment/sglang/minicpm-o4_5_sglang_zh.md">SGLang</a> · <a href="https://github.com/OpenSQZ/MiniCPM-V-CookBook/blob/main/deployment/ollama/minicpm-o4_5_ollama_zh.md">Ollama</a> · <a href="https://github.com/OpenSQZ/MiniCPM-V-CookBook/blob/main/deployment/llama.cpp/minicpm-o4_5_llamacpp_zh.md">llama.cpp</a></td>
    </tr>
    <tr>
      <td align="center"><a href="./docs/deployment_zh.md#训练llama-factoryswift">微调</a></td>
      <td align="center"><a href="./docs/minicpm_o4dot5_zh.md#在其他训练推理框架中使用-minicpm-o-45">微调</a></td>
    </tr>
    <tr>
      <td align="center"><a href="https://huggingface.co/spaces/openbmb/MiniCPM-V-4.7-Demo">在线体验</a></td>
      <td align="center"><a href="https://minicpmo45.modelbest.cn">在线体验</a></td>
    </tr>
    <tr>
      <td align="center"><a href="./docs/minicpm_v4dot7_zh.md#端侧部署">本地部署</a></td>
      <td align="center"><a href="./docs/minicpm_o4dot5_zh.md#本地-demo-部署">本地部署</a></td>
    </tr>
    <tr>
      <td colspan="2" align="center"><a href="./docs/api.md">API</a></td>
    </tr>
    <tr>
      <td colspan="2" align="center"><a href="https://github.com/OpenSQZ/MiniCPM-V-CookBook">Cookbook</a></td>
    </tr>
  </tbody>
</table>

## 历史更新

- **2026-06-25** · MiniCPM-V 4.6 加入 [Ollama 官方模型库](https://ollama.com/library/minicpm-v4.6)。
- **2026-05-17** · 发布 MiniCPM-V 4.6 的 [API 服务](./docs/api.md)。
- **2026-05-11** · 发布 [MiniCPM-V 4.6](./docs/minicpm_v4dot6_zh.md)，支持 4 倍/16 倍混合视觉 token 压缩与移动端部署。

### 社区里程碑

- **2025-01-19** · MiniCPM-o 登顶 GitHub Trending，并位列 Hugging Face Trending 第二。
- **2024-05-23** · MiniCPM-V 登顶 GitHub Trending 和 Hugging Face Trending。

## 用 MiniCPM 做些什么

| 社区项目 | 可以探索的用法 |
|:---|:---|
| [OpenAvatarChat](https://github.com/HumanAIGC-Engineering/OpenAvatarChat) | 在单台 PC 上实现交互式数字人对话 |
| [Ollama-OCR](https://github.com/imanoop7/Ollama-OCR) | 通过本地视觉语言模型提取图像和 PDF 中的文字 |
| [comfyui_LLM_party](https://github.com/heshengtao/comfyui_LLM_party) | 把语言与视觉模型接入 ComfyUI 工作流 |

社区项目支持的模型代际可能不同，请查看各自的模型列表。[更多社区作品](./docs/project_zh.md#基于-minicpm-v--o-的更多项目)

<a name="文档与研究"></a>

## 项目资源

| 类别 | 链接 |
|:---|:---|
| **模型文档** | [MiniCPM-V 4.7](./docs/minicpm_v4dot7_zh.md) · [MiniCPM-o 4.5](./docs/minicpm_o4dot5_zh.md) |
| **部署与开发** | [部署与训练](./docs/deployment_zh.md) · [Cookbook](https://github.com/OpenSQZ/MiniCPM-V-CookBook) · [文档网站](https://minicpm-o.readthedocs.io/en/latest/index.html) |
| **论文资料** | [技术报告与相关论文](./docs/project_zh.md#技术报告和支撑技术论文) |
| **版本与更新** | [历史模型](./docs/project_zh.md#历史版本模型) · [完整更新记录](./docs/changelog_zh.md) |
| **社区交流** | [Discord](https://discord.gg/pBZuTA3hj) · [微信](./docs/wechat.md) · [飞书 / Lark](./assets/feishu_qrcode.png) · [MiniCPM 知识库](https://openbmb.cn/docs/) |
| **协议与声明** | [Apache-2.0](./LICENSE) · [模型协议](./docs/project_zh.md#模型协议) · [使用声明](./docs/project_zh.md#声明) |

本项目由 [清华大学自然语言处理实验室](https://nlp.csai.tsinghua.edu.cn/)和[面壁智能](https://modelbest.cn/)共同开发，代码与模型权重采用 Apache-2.0 协议。

## 引用

如果您觉得我们模型/代码/论文有帮助，请给我们 ⭐ 和 引用 📝，感谢！

```bibtex
@misc{cui2026minicpmo45realtimefullduplex,
      title={MiniCPM-o 4.5: Towards Real-Time Full-Duplex Omni-Modal Interaction},
      author={Junbo Cui and Bokai Xu and Chongyi Wang and Tianyu Yu and Weiyue Sun and Yingjing Xu and Tianran Wang and Zhihui He and Wenshuo Ma and Tianchi Cai and others},
      year={2026},
      url={https://arxiv.org/abs/2604.27393},
}

@proceedings{yu2025minicpmv45cookingefficient,
      title={MiniCPM-V 4.5: Cooking Efficient MLLMs via Architecture, Data, and Training Recipe},
      author={Tianyu Yu and Zefan Wang and Chongyi Wang and Fuwei Huang and Wenshuo Ma and Zhihui He and Tianchi Cai and Weize Chen and Yuxiang Huang and Yuanqian Zhao and others},
      year={2025},
      url={https://arxiv.org/abs/2509.18154},
}

@article{yao2024minicpm,
  title={MiniCPM-V: A GPT-4V Level MLLM on Your Phone},
  author={Yao, Yuan and Yu, Tianyu and Zhang, Ao and Wang, Chongyi and Cui, Junbo and Zhu, Hongji and Cai, Tianchi and Li, Haoyu and Zhao, Weilin and He, Zhihui and others},
  journal={arXiv preprint arXiv:2408.01800},
  year={2024}
}
```
