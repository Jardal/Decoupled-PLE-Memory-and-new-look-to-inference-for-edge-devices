# Architectural Direction: Decoupled PLE Memory, RAM-Aware Orchestration, and Skeleton-First Execution for Edge LLMs

## Executive Summary

Modern large language model deployments typically treat a model as a single monolithic artifact where compute weights, routing/attention mechanisms, and associative/factual memory are quantized and loaded together. On memory-constrained edge hardware (such as laptops with 8–9 GB of available RAM), this monolith creates a false dilemma: either over-quantize the entire model and suffer severe factual degradation and hallucinations, or hit memory ceilings and disk thrashing that make local execution impractical.

This draft outlines a practical and forward-looking direction for local and edge LLM systems built around three ideas:

1. **Decoupled Per-Layer Embeddings (PLE) / n-gram / engram memory** from the reasoning backbone, keeping high-precision knowledge (`Q8_0`) on disk via `mmap` / lazy loading while running compact or quantized backbones in memory.
2. **RAM-aware dynamic orchestration** that sizes concurrency (`-np`), context (`-c`), and active roles (`planner`, `worker_fast`, `worker_ple`) to available memory, with loop detection, rollback, and escalation.
3. **Skeleton-first, non-linear task assembly** instead of purely linear token-by-token streaming—delivering an immediate structural outline and filling sections in parallel/batched passes according to memory budget and knowledge needs.

---

## 1. Motivation: Why Monolithic Edge Inference Breaks Down

### Asymmetric Sensitivity to Quantization
Different parts of an LLM architecture do not degrade equally under aggressive quantization:
- **Reasoning backbone / MoE experts / structure:** Often tolerates lower-bit quantization (`IQ2_*`, ternary, pruned/REAP variants, or specialized schemes) for structural formatting, logic, and local synthesis, provided reasoning capacity is preserved.
- **PLE / n-gram / engram lookup tables:** Act as large associative lookup tables where only small slices are read per token. Aggressive quantization of PLE disproportionately harms rare entities, exact names, APIs, numbers, and morphological forms—causing factual drift and hallucinations even when surface prose remains fluent.

### Memory Hierarchy Reality on Edge Devices
On a constrained machine (for example, 8–9 GB of free RAM):
- Loading a 20+ GB lookup table eagerly into RAM wastes scarce memory.
- Letting a large PLE table reside on fast NVMe storage via `mmap` with lazy/on-demand paging keeps working RAM focused on active model weights, KV cache, and compute buffers.
- Conversely, forcing 22+ GB of active MoE weights into 8–9 GB of free RAM causes continuous page-cache thrashing and severe throughput collapse.

---

## 2. Core Architectural Pillars

### Pillar A: Modular PLE Surgery and Reuse
Rather than treating every quantized GGUF as an unmodifiable bundle:
- **Inspect & strip:** Identify PLE / n-gram / engram tensors in a GGUF container and separate them from the backbone.
- **Swap / attach higher-precision PLE:** Pair a compact or aggressively quantized reasoning backbone with a higher-precision PLE tensor (such as `Q8_0`), either externally (`--ple` with `mmap` + lazy mode when supported) or merged into a standalone GGUF when single-file distribution is preferred.
- **Cross-size family sharing (Future Research Direction):** Within a unified model family sharing tokenizer, layer geometry, and aligned activation/projection spaces—potentially co-trained or distilled against a shared frozen PLE table—even smaller models may access coarse factual lookup without a separate adapter, while complex reasoning and behavioral nuance remain bounded by backbone capacity. (By contrast, transplanting raw PLE tensors across unrelated architectures without alignment or projection training is not viable.)

### Pillar B: RAM-Aware Role & Slot Scheduling
Instead of keeping every model loaded at full context regardless of free memory:
- **Measure available memory (`MemAvailable`)** before allocating slots or launching processes.
- **Separate roles by function:**
  - `planner`: Uses the largest feasible model within the memory budget to decompose a broad request into a document skeleton and concrete subtasks, tagging which subtasks require factual lookup (`needs_knowledge`).
  - `worker_fast` (no PLE): Handles logic, rewriting, templating, and formatting with minimal memory/I/O overhead and maximum throughput.
  - `worker_ple` (with PLE): Handles subtasks requiring factual recall or domain entities without invoking the heaviest planner model.
- **Dynamic concurrency (`-np`) and context (`-c`):** Scale parallel slots and context windows to fit remaining RAM after accounting for model footprint and an OS safety reserve.

### Pillar C: Uncertainty / Loop Detection, Rollback, and Escalation
Long linear generations risk silent loops, repetition, or ungrounded drift—especially on compact models:
- **Detect degenerate outputs** (repeated lines, repetitive spans, empty/invalid responses) before committing a section.
- **Rollback cleanly** to the prior clean state of that subtask without discarding completed work in other sections.
- **Escalate selectively** on retry (e.g., tighter constraints, lower temperature, switching from `worker_fast` to `worker_ple`, or handing off dense context/KV state where compatible).

### Pillar D: Skeleton-First, Parallel/Batched Assembly
Traditional token-by-token generation forces users to wait linearly from first word to last:
1. **Emit the skeleton immediately** once planning completes so the user sees structure and progress right away.
2. **Execute independent subtasks** in parallel slots (when one model serves multiple KV sequences) or in memory-safe batches (when switching between distinct small models like `1B` and `4B`).
3. **Persist live checkpoints** (`live.md` and `checkpoint.json` via atomic writes) after the skeleton and after every completed/rolled-back subtask so progress survives interruptions and can be inspected in real time.

---

## 3. Practical Workflow Today (No Core Engine or Kernel Changes Required)

You do not need custom OS kernel patches or invasive GGUF format rewrites to validate this workflow today:

1. **Prepare modular GGUFs:** Use GGUF tooling (`gguf` Python library + `llama.cpp` utilities) to inspect tensors, export or strip low-bit PLE tensors, and test against a `Q8_0` PLE tensor on a focused factual/hallucination/logic benchmark at fixed seed and low temperature. For inspiration see:
   - https://github.com/Jardal/GGUF_AUDITOR
   - https://github.com/Jardal/Qwen4-optimalizace
3. **Run a lightweight orchestrator over `llama-server`:**
   - Start the `planner` profile, generate the skeleton and subtask graph, write the initial skeleton to disk, and stop the planner if RAM is tight.
   - Launch `worker_fast` and `worker_ple` profiles with `-np` and `-c` derived from free RAM, using `mmap` + lazy loading (`--lazy-mode on`) and avoiding `--mlock` on tight RAM budgets.
   - Run subtasks with loop checks, rollback, and escalation, updating the live Markdown and JSON checkpoint after each step.

---

## 4. Open Questions & Future Directions for the Community

- **Standardized PLE / Engram tensor naming & metadata:** Conventions in GGUF for declaring external/shared PLE tables, expected shapes, and memory budgets.
- **Native multi-role / lazy tensor swapping in inference engines:** Clean runtime primitives for unloading/swapping roles and managing multi-slot KV cache under strict RAM caps without page-cache bloat.
- **KV cache & state handoff across model sizes:** Practical mechanisms for passing compact context or compatible KV state from larger/planning passes to smaller workers (inspired by speculative/context-aware rollback and cross-size KV cache research).
  - https://github.com/Jardal/Speculative-Context-Aware-Dynamic-Sampling-with-Rollback--SCDSR
  - https://github.com/Jardal/Unified-Cross-Size-KV-Cache---Anti-Hallucination-Guardrails
- **Automated evaluation benchmarks for PLE vs. backbone trade-offs:** Reproducible suites separating factual recall and hallucination rates from multi-step reasoning and instruction following.

---

## Status & Disclaimer

This document is an **architectural draft and exploration note** intended for developers, quantizers, and researchers working on local and edge LLM systems. Performance, memory footprints, and CLI flags depend on the specific model family, quantization format, storage speed, and inference runtime version.
