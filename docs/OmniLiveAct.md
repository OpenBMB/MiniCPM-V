# OmniLiveAct: A Benchmark for Real-Time Action in Omni-Modal Full-Duplex Agents

## Benchmark Overview

Omni-modal full-duplex agents are moving beyond perception and interaction toward **accomplishing real-world tasks in real time across modalities**. However, there is a notable lack of benchmarks dedicated to evaluating this capability. Traditional video understanding benchmarks primarily focus on offline question answering after video playback, mainstream tool-use benchmarks rely on static text or single-image inputs, and existing full-duplex benchmarks focus on speech-driven interactions. While some benchmarks explore proactive visual interaction, most focus on event-driven verbal responses. End-to-end task execution triggered by real-time audiovisual events remains largely unexplored.

To address this gap, we introduce **OmniLiveAct**, an omni-modal full-duplex benchmark for evaluating real-time action capabilities in intelligent agents. OmniLiveAct challenges models to fulfill user requests in real time by continuously processing audio and video streams. Models must recognize auditory, visual, and joint audiovisual cues to determine when to act, which tools to invoke, and what arguments to supply, while dynamically adapting to changes in user intent.

## Data Sources

OmniLiveAct draws its video content from multiple real-world datasets, including Omni-StreamingEval, OmniPro, OmniInteract, Live Slides, and EgoExo4D. We design event-driven tool-use tasks based on the original audiovisual content and annotate each task with user instructions, target events, expected trigger timestamps, target tools, and corresponding arguments.

Following quality filtering and event verification, the final benchmark comprises **100 streaming audiovisual tasks covering 135 candidate tools**.

Based on the modalities required to identify the triggering events, we categorize the tasks into three groups:

| **Trigger Modality** | **Task Description** | **Number of Tasks** |
| :--- | :---: | :---: |
| Visual | Trigger tool calls based on target events observed in the video stream. | 52 |
| Audio | Trigger tool calls based on speech content or environmental sounds. | 26 |
| Audio-Visual | Integrate visual and auditory cues to determine whether the trigger conditions are met. | 22 |
| **Total** |  | **100** |

## Task Definition

| **Task Type** | **Task Description** | **Number of Tasks** |
| :--- | :---: | :---: |
| Single Call | Perform a single tool call when the target event occurs. | 33 |
| Multiple Calls | Perform the corresponding tool call each time the target event occurs under the same user instruction. | 40 |
| Multiple Condition | Identify multiple trigger conditions within a single user instruction and execute the corresponding actions as each condition is met. | 17 |
| Multi-Turn Intent Revision | Update or override previous task requirements based on subsequent user instructions and execute tool calls according to the latest intent. | 10 |
| **Total** |  | **100** |

These tasks jointly evaluate a model's capabilities in **streaming multimodal perception, continuous state tracking, event timing, tool selection, cross-modal argument extraction, and dynamic user intent management**.

## Evaluation Metrics

OmniLiveAct adopts **Task Pass@1** as its primary evaluation metric to measure a model's ability to complete end-to-end tasks in continuous audiovisual environments. We further introduce **Action Pass@1** as a complementary metric to assess performance at the individual tool-call level.

- **Task Pass@1 (Primary Metric)** measures the proportion of tasks successfully completed in a single run. A task is considered successful only if all expected actions within that task are successfully completed.
- **Action Pass@1 (Secondary Metric)** measures the proportion of expected actions successfully completed in a single run across all tasks.

An individual action is considered successful only when all three of the following conditions are satisfied:

1. **Trigger Timing:** The tool call occurs within **±2 seconds** of the target event timestamp.
2. **Tool Selection:** The name of the invoked tool exactly matches the expected tool name.
3. **Argument Semantics:** The tool-call arguments accurately capture the task requirements and receive a semantic score of **at least 4 out of 5**.

## Evaluation Results

### 5.1 Evaluation Settings

All models receive real-time video and audio streams at **1 FPS and 16 kHz**, respectively, and perform streaming inference and tool calling in continuous audiovisual environments. Each model is evaluated independently three times, with results aggregated across the three runs. All metrics are reported as percentages (%), with higher values indicating better performance.

### 5.2 Results

| **Model** | **Task Pass@1 (Primary)** | **Action Pass@1** | **Trigger Timing Accuracy** | **Tool Name Accuracy** | **Argument Semantic Pass Rate** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Qwen3.8-Omni-Flash-Realtime | 2.3 | 13.9 | 19.2 | 22.9 | 70.7 |
| Doubao-Seed-Realtime-1.0 | 3.7 | 13.7 | 19.6 | 25.8 | 72.7 |
| Gemini 4 Live | 6.3 | 13.2 | 22.0 | 26.8 | 60.9 |
| **MiniCPM-o 5.5** | **37.0** | **42.8** | **53.6** | **54.6** | **80.2** |

*Note: Qwen3.8-Omni-Flash-Realtime is evaluated with semantic voice activity detection (`semantic_vad`) enabled.*
