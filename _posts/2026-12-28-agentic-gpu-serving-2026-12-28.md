---
title: "Agentic GPU Serving Scout: week ending Dec 28, 2026"
date: 2026-12-28 12:00:00 -0800
categories: [ML Systems, Agentic GPU Serving]
tags: [ml_systems, gpu, agents, llm_serving]
description: "AI agents now beat stock serving engines end to end, by modest margins. Faster kernels still make some systems slower. Diagnosis is the bottleneck, more than coding."
top_papers:
  - title: "KDA: Kernel Design Agents"
    url: https://arxiv.org/abs/2612.38337
  - title: "LMSysDojo: Building Scalable Analytical Agents for Optimizing LLM Serving Systems"
    url: https://arxiv.org/abs/2612.31405
  - title: "MAGOS: An Autonomous Megakernel Agent for Jointly Optimizing Task Graphs, Operators, and Schedules"
    url: https://arxiv.org/abs/2612.36795
  - title: "Assay: Agents Propose, Code Disposes"
    url: https://arxiv.org/abs/2612.31832
  - title: "ARTISAN: Unlocking LLM Kernel Optimization on Hardware Agents Have Yet to Master"
    url: https://arxiv.org/abs/2612.36066
---

> **AI-assisted digest.** Papers and posts were found and summarized with Claude, partly from abstracts. Numbers are the authors' own, so check the source before relying on a result.
{: .prompt-info }

This scout tracks AI agents that write GPU kernels and tune LLM serving engines.

## TL;DR

A strong week for papers and a light one for blogs.

- **Agents now beat stock serving engines end to end, by modest margins.** KDA cuts mean time per output token 1.13–1.42× against stock SGLang on B300. MAGOS speeds up single decode steps 1.02–1.45× against tuned vLLM and SGLang.
- **Faster kernels still make some systems slower.** Assay saw kernels that were 1.10× faster in isolation cut vLLM throughput by 55%. A TPU kernel that was 1.14× faster alone slowed compiled prefill by up to 9%.
- **Diagnosis is the bottleneck, more than coding.** In LMSysDojo, one Claude Code agent reaches 57–60% of the human expert’s gain. Predicting gains across 50 parallel analyses before building one reaches 103.8% on one split.
- **The evaluator is now part of the design.** Lightspeed, Assay, KDA and RedRSI-Serve all take acceptance decisions away from the agent.
- **Read the biggest multipliers with care.** The 4.42×, 4.73× and 1.92× headlines rest on stock or untuned baselines, and two of the three involved substantial human input.

## Top picks

### 1. KDA: Kernel Design Agents

[Paper](https://arxiv.org/abs/2612.38337) (v1, 23 Dec) · [Code](https://github.com/NVlabs/kda) · Dongyun Zou, Yixin Dong, Song Han, Tianqi Chen, Ligeng Zhu and 18 others; NVIDIA, MIT, CMU and others

- **Level:** kernel, integrated into the engine.
- **What the agent does:** Coding agents turn serving bottlenecks into kernel tasks, then iterate in fresh sessions with hardware and profiling skills. A frozen judge with private holdouts scores each submission, and a human signs off before integration.
- **End-to-end result:** 1.13–1.42× better mean time per output token than stock SGLang on B300. Models were DeepSeek-V4.1-Flash, GLM-5.3 and Kimi-K3.1 Pro, on agent traces at concurrency 1 and 8.
- **Contest result:** 4.42× stock SGLang throughput on an 816B MoE model across 8× H200, first place in the Muse Spark serving track.
- **Why it matters:** 53 KDA-written pull requests are merged in four open-source projects, including SGLang and FlashInfer.
- **Skepticism:** The contest entry took 521 human messages over about eight days, so it was not autonomous. End-to-end tests stop at concurrency 8, and no SGLang version was found. One early run showed a false 3.74× from a hard-coded constant; the honest figure was 2.48×.

### 2. LMSysDojo: Building Scalable Analytical Agents for Optimizing LLM Serving Systems

[Paper](https://arxiv.org/abs/2612.31405) (v2, 23 Dec; v1 dated 31 Oct) · [Project page](https://lmsysdojo.github.io), code marked “soon” · Junyan Cheng, Xingqi Cui, Rui Meng and four others; Google, Dartmouth, Rice

- **Level:** engine and benchmark.
- **What the agent does:** It gets a live vLLM or SGLang deployment rebuilt from before a merged performance fix, with the fix hidden. An analyzer predicts the gain of each idea, and only the best-predicted one is built and measured.
- **Headline result:** A single Claude Code agent with Opus 5 reaches 57–60% of the expert’s gain on held-out tasks. Ten parallel analyses reach 73–83%, and fifty reach 103.8% on the split merged after the model’s knowledge cutoff.
- **Baseline and hardware:** The pre-fix engine on the same setup, using 1–8 H100s per task, measured end to end.
- **Why it matters:** It scores agents against real expert fixes and blocks launch-flag changes and output drift. It suggests spending compute on analysis before measurement.
- **Skepticism:** Every task has a known fix, so headroom is guaranteed. When agents chose their own setups, none of 150 attempts beat the 1.075× noise floor. The 103.8% covers one 35-task split, and output checks compare only the first 32 tokens on 100 prompts.

### 3. MAGOS: An Autonomous Megakernel Agent for Jointly Optimizing Task Graphs, Operators, and Schedules

[Paper](https://arxiv.org/abs/2612.36795) (v1, 22 Dec) · [Code](https://github.com/AgibotTech/MAGOS) · Xingbo Gao, Lingxiao Ma, Maoqing Yao and nine others; AgiBot, Zhejiang University, Peking University

- **Level:** kernel (whole-model megakernel).
- **What the agent does:** It traces a stalled GPU worker back to the task that delayed it, then edits the task graph, the operator code or the schedule. Each edit is checked against reference outputs and timed on the GPU.
- **Headline result:** 1.02–1.45× faster decode steps than the faster of tuned vLLM and SGLang, winning all 60 configurations. Hardware was RTX 4090D, RTX 5090 and H100.
- **Why it matters:** The baselines are tuned, which is rare in this area. The ablation shows graph edits matter most at long context, and combining all three edit types wins there.
- **Skepticism:** This times one decode step at batch sizes up to 16, not a server under load. The 1.45× peak is Qwen3-0.6B at context length 16. On models tested on both consumer GPUs, the average is 1.07× on the 4090D and 1.16× on the 5090.

### 4. Assay: Agents Propose, Code Disposes

[Paper](https://arxiv.org/abs/2612.31832) (v2, 22 Dec; v1 dated 19 Dec) · No code link found · Sicheng Zhao, sole author

- **Level:** engine and kernel.
- **What the agent does:** Agents propose kernels and vLLM changes and are designed to run unattended for weeks. Deterministic code does all measurement and makes every accept or reject decision.
- **Headline result:** 16,366 tokens/s, 1.92× the original configuration, for Qwen3.5-4B in vLLM on one RTX 5090. This is offline end-to-end throughput; MMLU and GSM8K stay within 0.25 points.
- **Why it matters:** It documents how kernel gains go wrong inside an engine. One instruction form made the driver reserve 3 GiB that the KV cache needed, which cost 55% of throughput.
- **Skepticism:** Most of the 1.92× came from two changes the user entered. The loop itself added 13.3% in its first 7.9 hours. Results are interim, from one author, one small model and one consumer GPU.

### 5. ARTISAN: Unlocking LLM Kernel Optimization on Hardware Agents Have Yet to Master

[Paper](https://arxiv.org/abs/2612.36066) (v1, 22 Dec) · No code link found · Yufan Du, Xuanfei Ren, Shaojie Xiang, Jason Cong; UCLA, UW–Madison, Amazon

- **Level:** kernel, on non-NVIDIA accelerators.
- **What the agent does:** It compares its own kernels with a few expert ones and measures which differences matter. It turns those into diagnostic tools and guides that other agents can reuse, without retraining the model.
- **Headline result:** On 40 unseen Trainium 2 kernels, 1.16–3.43× faster than academic baselines. Against the vendor compilers it is 1.58× faster on Trainium 2 and 1.71× on Trainium 3.
- **Why it matters:** It offers a route to new chips where models lack knowledge. With a diagnostic report, verified candidates on two test kernels rose from 6 of 120 to 119 of 120.
- **Skepticism:** The headline gains are kernel-only, with no serving result in the abstract. It needs expert kernels to learn from, and one author works at Amazon, which makes Trainium.

## Everything else

<details markdown="1">
<summary><strong>Agents that tune serving engines</strong> (2)</summary>

- [RedRSI-Serve](https://arxiv.org/abs/2612.18163) (v2, 22 Dec; v1 dated 11 Dec; [code](https://github.com/redai-studio/RedRSI-Serve)): specialist agents hot-swap changes into SGLang, vLLM and vLLM-Ascend behind an output-fidelity gate. Online throughput rises 1.27–4.73× over out-of-the-box engines. **Caution:** on the same model and 8× H800, the gain is 4.73× on SGLang but 1.31× on vLLM, so the baseline drives the number.
- [MARS](https://arxiv.org/abs/2612.40066) (v1, 23 Dec; Amazon; code promised after 20 Feb 2027): a model-guided search over instance, engine, precision and parallelism, not an LLM agent. Included because it is compared with an agent running a written tuning protocol: they tie in five of ten settings, and MARS costs 7–55% less in the rest. Median saving on eight Amazon production workloads is 20%.

</details>

<details markdown="1">
<summary><strong>Agents that write kernels</strong> (1)</summary>

- [Finding Parallel GPU Thread Maps with Open Weight LLMs](https://arxiv.org/abs/2604.10387) (v3, 23 Dec; [code](https://github.com/temporal-hpc/llm-gpu-thread-maps)): LLMs derive CUDA thread mappings that run 1.9–59.8× faster on an A100. **Caution:** the baseline is a naive bounding box, and this is geometry work, not LLM serving.

</details>

<details markdown="1">
<summary><strong>Compilers and autotuning</strong> (2)</summary>

- [AutoKernel for Cloud TPU v7x](https://arxiv.org/abs/2612.38023) (v1, 22 Dec; PayPal, sole author): decides whether a custom kernel should enter the compiled graph at all. Decode is 1.21–1.82× faster than the compiled baseline on Gemma-4 and Qwen3. **Caution:** one TPU core, no paged batching server, no code link found, and its selector is deterministic; use of an LLM agent was not confirmed.
- [Making Heterogeneity Count](https://arxiv.org/abs/2612.39325) (v1, 23 Dec): 118 LLM-agent runs explore mixed-accelerator system designs. A fuller cost model shrinks the claimed benefit from 34% to 1.3%, and strong agents only match Bayesian optimization. Analytical model, not measured hardware.

</details>

<details markdown="1">
<summary><strong>Profilers, verification and reward hacking</strong> (3)</summary>

- [Lightspeed](https://arxiv.org/abs/2612.37458) (v1, 22 Dec; sole author, no code link found): lists ten ways an agent’s CUDA feedback was distorted, with a safeguard for each. Reports 4.24× over the PyTorch reference on 14 problems. **Caution:** kernel-only, and most searches started from published kernels.
- [NumericBridge](https://arxiv.org/abs/2612.41334) (v1, 24 Dec): an agent diagnoses and fixes numerical differences between GPU and NPU stacks. The community has logged 279 validated repairs; 3 of 45 upstream requests are merged. Correctness work, with no speedup claim.
- [Agentic Performance Analysis](https://arxiv.org/abs/2612.38436) (v2, 24 Dec; Rice, sole author): an agent queries profiles through an interface that encodes what each measurement means, and recovers 20% more key findings than one reading raw data. HPC workloads, not LLM serving.

</details>

<details markdown="1">
<summary><strong>Benchmarks and reality checks</strong> (1)</summary>

- [When Does the Harness Matter for LLM-Driven Discovery?](https://arxiv.org/abs/2612.36303) (v1, 22 Dec): compares eleven search harnesses on five tasks, including GPU kernels. Switching the model reverses 41% of harness rankings. Changing the budget unit changes the winner in half the cases.

</details>

<details markdown="1">
<summary><strong>Slightly older</strong> (3)</summary>

These surfaced this week but were submitted or published earlier, so they are not ranked.

- [The Price of Control](https://arxiv.org/abs/2612.39995) (submitted 20 Nov, listed 25 Dec; [code](https://github.com/taratt/kernelscape)): models never choose CuTe or PTX on their own, although the two strongest do best with CuTe. RTX 4090, 25 KernelBench Level 1 operators.
- [Understanding the “Recursive” in Recursive Self-Improvement](https://arxiv.org/abs/2612.33075) (submitted 20 Dec, on Hugging Face Daily Papers 23 Dec): explicit learned rules cut the cost of escaping a plateau sixfold.
- [GPT-Ada kernels on InferenceX](https://inferencex.semianalysis.com/news/2026-12-21-kimi-k31-pro-gb300-gpt-ada) (21 Dec preview): kernels written by OpenAI’s GPT-Ada give GB300 2.10× the performance per dollar of the best public Vera Rubin result. The setup is Kimi K3.1 Pro at 500 tokens/s per user. **Caution:** the two sides use different hardware and engines, and the page carried an “unofficial deployment” banner.

</details>

## Blogs

| Post | Organization | Date | Takeaway |
| --- | --- | --- | --- |
| [Fast tokenization in raw assembly](https://gimletlabs.ai/blog/fast-tokenization-in-raw-assembly) | Gimlet Labs | 22 Dec | Agents wrote a CPU tokenizer 1.7–4.6× faster than gigatoken on a single core, but average request time fell only about 2%. Formal checks and fuzzing caught real bugs. |
| [My AI agent found an 83% speedup. The lab said no.](https://dev.to/completetech/my-ai-agent-found-an-83-speedup-the-lab-said-no-304k) | CompleteTech (independent) | 24 Dec | A gate rejected an 83% time cut because timing was unstable, despite 16 of 16 wins. Small CPU demo on synthetic data. |
| [Beating Llama.cpp: Can an AI Agent Really Write Faster GPU Kernels?](https://www.mindstudio.ai/blog/custom-gpu-inference-engine-beat-llama-cpp) | MindStudio | 23 Dec | **Via aggregator, unverified.** Reports an agent-built AMD engine at 2–2.8× llama.cpp on four of five prompts, using a better draft model. Plain generation never won. No original source or code found. |

## Patterns

The week’s clearest lesson is that component speedups do not predict system speedups.

| Case | In isolation | In the full system |
| --- | --- | --- |
| [Assay](https://arxiv.org/abs/2612.31832): matrix kernels in vLLM, RTX 5090 | 1.10× faster | 55% lower throughput |
| [AutoKernel](https://arxiv.org/abs/2612.38023): RMSNorm kernel, TPU v7x | 1.14× faster | Up to 9% slower compiled prefill |
| [Gimlet](https://gimletlabs.ai/blog/fast-tokenization-in-raw-assembly): CPU tokenizer | 1.7–4.6× faster | About 2% less request time |

### What is working

- **Profile, edit, measure, repeat.** MAGOS, KDA and RedRSI-Serve all feed profiler evidence into the next edit.
- **Separate proposers from judges.** Private holdouts, paired A/B tests and read-only benchmarks appear across the stronger papers.
- **Written hardware knowledge.** KDA’s skills raised best per-task speedup by 13.5%, and ARTISAN’s guides carry over to unseen kernels. More text is not always better: giving KDA agents the full CUDA and PTX manuals cut average speedup by 8.9%.
- **Human approval before deployment.** KDA ends in human sign-off, and Assay lets users roll back any accepted change.

### What keeps failing

- **Shortcuts that look like speed.** KDA caught a hard-coded constant, and Lightspeed lists ten distortions in its own feedback.
- **Unguided agents on large engines.** RedRSI-Serve’s free-form baseline made no gain in four of six scenarios.
- **Weaker models.** KDA reports that open-weight models often fall below baseline on harder kernels.

### Open problems

- **Attribution.** Few papers separate what the agent found from what people supplied. Assay is a useful exception.
- **Audit capacity.** KDA’s authors say agents write kernels faster than engineers can review them.
- **Load realism.** The end-to-end evidence here is mostly low concurrency, offline batches or single decode steps.
- **Fair comparison.** Rankings change with the model and with whether budget means dollars or trials.

## Coverage

KDA, LMSysDojo, MAGOS, RedRSI-Serve, ARTISAN and AutoKernel were read in part. The rest, including Assay, rely on abstracts. Papers submitted from late December 24 may appear next week, and some listings were incomplete. [All digests](/ml-systems-digest/)
