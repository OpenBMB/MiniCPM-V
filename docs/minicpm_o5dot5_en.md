[← Home](../README.md) · [中文](./minicpm_o5dot5_zh.md)

# MiniCPM-o 5.5

[Highlights](#model-highlights) · [On-device prototype](#on-device-prototype) · [Evaluation](#evaluation) · [Examples](#examples) · [Weights](#model-weights) · [Inference](#inference) · [Fine-tuning](#fine-tuning) · [Demo and deployment](#demo-and-deployment)

## Overview

MiniCPM-o 5.5 is **the world’s first native full-duplex omnimodal agent model**. It uses a **35B-A3B MoE** architecture and supports smooth, full-duplex omnimodal interaction on mobile devices. It can call tools autonomously during continuous audio and video conversations, **listening, watching and speaking while it reasons and acts**.

MiniCPM-o 2.6 introduced real-time omnimodal streaming on local devices. MiniCPM-o 4.5 brought end-to-end full-duplex conversations, watching and listening while speaking. MiniCPM-o 5.5 takes the next step from conversation to autonomous action.

[Check availability of weights, inference and fine-tuning](../README.md#get-started)

## Model highlights

- **🛠️ Native tool calling in full-duplex omnimodal conversations.** MiniCPM-o 5.5 uses OmniAgent-Flow to natively unify audiovisual input, speech output, reasoning and tool calls on one timeline. Full-duplex tool-use data is introduced early in training, so interaction and tool calling are natively integrated. **It hears new instructions while speaking and keeps the conversation going while tools run.** DuFlex lets developers customize the interaction pattern for each scenario.
- **🏆 State-of-the-art open-source full-duplex omnimodal performance.** MiniCPM-o 5.5 refreshes the open-source state of the art for full-duplex omnimodal models and is the strongest omnimodal model under 100B parameters. Detailed results are provided in the benchmark tables and radar charts below.
- **⚡ Real-time interaction on mobile devices.** Our Lookahead Expert Scheduling (LES) 2.0 extends MoE expert prefetching from generation to input processing. Combined with expert pruning, inter-layer parallelism, mixed-precision quantization and coordinated NPU/GPU execution, it enables **local, full-duplex omnimodal interaction on an iPad**.
- **🧩 Highly customizable full-duplex interaction.** With DuFlex, developers can configure camera or screen input, tracked changes, available tools and invocation rules. Applications can choose whether results are spoken, highlighted on screen or shown in dynamic cards.

## Technical highlights

MiniCPM-o 5.5’s three core technologies are **OmniAgent-Flow**, a native omnimodal agent streaming framework, **DuFlex**, a customizable full-duplex interaction mechanism, and **LES 2.0** for on-device inference. They address tool use during conversation, developer-defined interaction behavior and real-time on-device execution.

### OmniAgent-Flow

**🛠️ Acting during a full-duplex omnimodal conversation.** During training, the model aligns continuous video, user speech and external events on one timeline. It learns what to say alongside reasoning and tool requests. At inference time, time-division multiplexing gives speech priority in each time slice. The model uses the remaining generation budget for reasoning and tool calls. Longer requests can span multiple slices, and tool results return as new external events.

For example, while you show the camera an object and ask about it, the model can start answering, search for information, consult a map or display a card. It can respond to interruptions and changes of plan throughout.

### DuFlex

**🧩 A highly customizable native full-duplex interaction pattern.** MiniCPM-o 5.5 opens flexible interaction-logic customization for a native full-duplex omnimodal model. Developers can define how the model receives camera or screen input, when it observes or stays quiet, which changes it tracks, when it speaks or acts silently, which tools it calls and how results are presented. Results can be spoken, highlighted on screen, shown in dynamic UI cards or used to operate the interface directly.

### LES 2.0

**⚡ Accelerating full-duplex omnimodal inference on device.** The model processes new audio and video while generating a response. LES 2.0 extends MoE expert prefetching from decoding to prefill so the device can start loading expert weights while processing new input. Combined with layer-wise expert pruning, inter-layer parallelism, mixed-precision quantization and coordinated NPU/GPU execution, LES 2.0 reduces memory usage by **82%**, from 42.4 GiB to 7.58 GiB. Token2Wav and Talker achieve **5.2× and 3.3× speedups**, respectively. P95 frame-level decision latency drops from 2.28 s to **0.88 s**, enabling real-time, full-duplex interaction entirely on an iPad.

### CPM-o Desktop

**🖥️ A full-duplex omnimodal desktop agent framework.** CPM-o Desktop is optimized for MiniCPM-o 5.5. Its lightweight **AgentBus** coordinates foreground and background agents. The foreground continuously processes audiovisual input, text and external events, calls high-frequency tools during conversation and schedules background tasks as the user’s intent changes. Background tasks can run complex workflows or connect to agent harnesses such as Codex and Claude Code. The framework manages task concurrency, state and result return, with shared and cross-session memory, dynamic tool registration, plugin extensions, permission controls and end-to-end observability.

CPM-o Desktop can store and retrieve memories across sessions in a selected memory space. Independent tasks can use separate memory spaces.

## On-device prototype

By combining layer-wise expert pruning, inter-layer parallelism, mixed-precision quantization and coordinated NPU/GPU execution, the team achieved a local, real-time, full-duplex omnimodal MiniCPM-o 5.5 prototype on an iPad.

## Evaluation

**Full-duplex omnimodal interaction and agent benchmarks**

On OmniDuplexBench, MiniCPM-o 5.5 scores **75.1**, compared with **61.5** for Doubao-Seed-Realtime-1.0 and **48.9** for Gemini 4 Live. On FDB v1.5, it averages **88.3**, compared with **80.1** for GPT-Live-1. On the full-duplex tool-use benchmark FDB v3, its Pass@1 is **60%**, compared with **59%** for Gemini 4 Live and **45%** for GPT-Live-1. On τ-Voice, MiniCPM-o 5.5 and GPT-Live-1 score **87.7** and **81.7**, respectively.

[![MiniCPM-o 5.5 · Full-duplex benchmark radar chart](../assets/minicpmo5dot5/duplex_radar.png)](../assets/minicpmo5dot5/duplex_radar.png)

[![MiniCPM-o 5.5 · Full-duplex audiovisual, speech and agent benchmark results](../assets/minicpmo5dot5/duplex_table.png)](../assets/minicpmo5dot5/duplex_table.png)

**Simplex benchmarks**

Across 74 simplex benchmarks, MiniCPM-o 5.5 averages **70.8** in visual understanding and **79.4** in language. Compared with MiniCPM-V 4.7, visual understanding improves by **0.3** points and language differs by **0.1** points. It averages **56.5** in omnimodal understanding and scores **88.6** on VoiceBench. On Seed-TTS-Eval, its Chinese character error rate and English word error rate are **1.0%** and **2.2%**, respectively.

[![MiniCPM-o 5.5 · Simplex benchmark radar chart](../assets/minicpmo5dot5/simplex_radar.png)](../assets/minicpmo5dot5/simplex_radar.png)

[![MiniCPM-o 5.5 · Vision-language understanding](../assets/minicpmo5dot5/simplex_table_1.png)](../assets/minicpmo5dot5/simplex_table_1.png)

[![MiniCPM-o 5.5 · Language and reasoning](../assets/minicpmo5dot5/simplex_table_2.png)](../assets/minicpmo5dot5/simplex_table_2.png)

[![MiniCPM-o 5.5 · Omnimodal understanding](../assets/minicpmo5dot5/simplex_table_3.png)](../assets/minicpmo5dot5/simplex_table_3.png)

[![MiniCPM-o 5.5 · Audio understanding and speech generation](../assets/minicpmo5dot5/simplex_table_4.png)](../assets/minicpmo5dot5/simplex_table_4.png)

## Examples

### English lesson

The student remembers the gesture but forgets the word. As the student raises both arms, MiniCPM-o 5.5 says “stretch” and fills in the last space on the board. Tap a word to bring up a definition and an example.

### Pair programming

Two people are building a Pomodoro app. While background agents work on the timer, the stats page, and an AI assistant, the pair discuss a new look. MiniCPM-o 5.5 passes the design change to the right agent and walks them through the updated page when it's ready.

### Ditan Bookstore

A visitor points the camera at a reading list in a Beijing bookstore. MiniCPM-o 5.5 reads the first title, 《我与地坛》, and looks it up. While the search is underway, the visitor adds another book, 《人间草木》. Later, the model uses the discounts mentioned earlier to work out the total and opens a map showing the way to Ditan Park.

## Model weights

**Coming soon.** MiniCPM-o 5.5 weights are not yet available on Hugging Face or ModelScope.

## Inference

**In preparation.** Transformers inference code is pending. Support for vLLM, SGLang, llama.cpp and Ollama is still unconfirmed.

## Fine-tuning

**In preparation.** MiniCPM-o 5.5 fine-tuning scripts and instructions are pending.

## Demo and deployment

This guide does not yet include the official playground link, local deployment instructions or API examples for MiniCPM-o 5.5.

## Current limitations

Hardware requirements and weight license terms are still pending. The inference examples, fine-tuning scripts and API documentation for earlier releases apply only to the versions they name.

## Citation

Citation details for MiniCPM-o 5.5 are pending. [See citations for previous releases](./project_en.md#citation).
