# StreamOperator_v6 — technical report

*Post-training a 9B vision-language model into a streaming Windows desktop agent — and the LoRA bug that silently made the first SFT run a no-op.*

Experiment 2026-12-19 · published 2026-12-23 · by [jwto (@Jwto826)](https://github.com/Jwto826)

Base model: `inclusionAI/UI-Venus-2-9B`. Method: QLoRA SFT → step-level DPO → llama.cpp GGUF.
Everything below is copied from the recorded evaluation JSON files; nothing was re-run or estimated.

Part of [tolab](https://github.com/Jwto826/Jwto826.github.io) — the HTML version of this report is `streamoperator-v6/index.html` in this repository.

## TL;DR

- **Final held-out numbers:** Part A **25/40 = 62.5%**; Part B (end-to-end, 11 tasks) **7/11 = 63.6%**.
- **By dimension, Part A:** M2_EXEC 9/10 (90.0%), M3_RECOVERY 6/8 (75.0%), M4_GUIDE 4/6 (66.7%), **M1_DST 6/16 (37.5%)**. The dialogue-state dimension is the bottleneck: the other three together are 19/24 (79.2%).
- **The bug that mattered:** the first SFT adapter loaded with `lora_B_nonzero = 0/128`. A LoRA delta is `B·A`, so an all-zero `B` is the identity — the run scored exactly the baseline (12/26 = 46.2%, identical per-case outputs). The weights were in the file (128/128 non-zero) but their state-dict key prefix did not match the model's parameter names. Fixed and re-verified: `lora_B_nonzero = 128/128`.
- **What the fix changed:** with the fixed adapter, the 26-case suite goes 17/26 → 17/26 in the no-think prompt template (`delta_pp: 0.0`) — M3_REC 3/6 → 6/6 and M1_DST 4/10 → 5/10, but M2_EXEC 4/4 → 0/4. SFT alone at this scale trades wins for losses.
- **Honest:** the suites are small (26 / 40 / 11 cases), single run, no seeds or error bars; and the prompt template alone moves the untouched base from 46.2% to 65.4%.

## 01 · What the model is for

StreamOperator_v6 is a Traditional-Chinese, voice-streaming agent for a Windows desktop. It reads the current screenshot plus a `[UIA]` control tree and the latest speech fragment, and emits either a dialogue-state tag or a UI action.

- **Dialogue-state tags** (text mode): `ADD "goal"`, `NOOP`, `GUIDE "question"`, `CANCEL`, `STOP`, `CHAT "text"` — should this utterance become a new goal, wait, ask/answer, cancel, stop, or just talk?
- **UI actions** (vision-action mode): `click(#id)`, `hotkey("ctrl+t")`, `type("…")`, `scroll(600)`, `wait(2000)`, `reply("…")`, `done()`, with optional `think("…")` notes.

After quantization the artifacts are two GGUF files (5.12 GiB and 6.05 GiB) meant for local use.

## 02 · Setup

| | |
|---|---|
| **Base model** | `inclusionAI/UI-Venus-2-9B` — a 9B-parameter vision-language model, used as-is as the starting point. |
| **LoRA** | r = 16, alpha = 32, dropout 0.05; targets `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`; PEFT 0.22.0; adapter file ≈ 116 MB (≈ 29 M fp32 parameters). |
| **Pipeline** | QLoRA SFT adapter (`sft_adapter` → corrected to `sft_adapter_fixed`) → step-level DPO on top of it (`sft_dpo_adapter`) → CPU merge → `llama.cpp` `hf-to-gguf` (bf16 write of 17.9 GB logged) → quantize. |
| **Quantized exports** | `UI-Venus-2-9B-StreamOp-v6-IQ4_NL.gguf` 5.12 GiB, sha256 prefix `b3a0ad5eda7423ec`; `UI-Venus-2-9B-StreamOp-v6-Q5_K_M.gguf` 6.05 GiB, sha256 prefix `21d3b1dc0b46da44`. |
| **Hardware** | One 24 GB cloud GPU (L4-class) for training and evaluation; the bf16 merge and GGUF conversion ran on CPU. No VRAM or tokens-per-second measurement is recorded in the artifacts, so none is claimed here. |

### Evaluation

- **26-case compatibility suite** — M1_DST 10, M2_EXEC 4, M3_REC 6, M4_GUIDE 6. Run in two prompt templates: *default* (the model may write a reasoning block) and *no_think* (the reasoning block is forced empty, so the answer is just the tag).
- **Part A, held-out — 40 cases** — M1_DST 16, M2_EXEC 10, M3_RECOVERY 8, M4_GUIDE 6.
- **Part B, end-to-end — 11 multi-step tasks** — headless Chromium (Playwright) driving local test pages on `127.0.0.1:18899`; a task passes if the page ends in the required state. The report records per-step action batches, step counts and latencies.

Dimension codes: M1_DST = dialogue-state tracking (should this become a goal, and which tag); M2_EXEC = single-step UI execution; M3_RECOVERY = recovering after a failed or stale action, popup, loading or focus loss; M4_GUIDE = grounded answers about what is on screen.

## 03 · Results

### 26-case compatibility suite

*Source: `baseline_eval.json`, `sft_eval.json`, `sft_fixed_eval.json`.*

| Run | Prompt template | Score | M1_DST (10) | M2_EXEC (4) | M3_REC (6) | M4_GUIDE (6) |
|---|---|---:|---:|---:|---:|---:|
| Baseline | default (thinking) | 12/26 · 46.2% | 2/10 | 4/4 | 0/6 | 6/6 |
| SFT #1 — broken adapter | default (thinking) | 12/26 · 46.2% | 2/10 | 4/4 | 0/6 | 6/6 |
| Baseline | no_think | 17/26 · 65.4% | 4/10 | 4/4 | 3/6 | 6/6 |
| SFT fixed | no_think | 17/26 · 65.4% | 5/10 | 0/4 | 6/6 | 6/6 |

The two 46.2% rows are fully identical, case by case — that is the bug signal (section 04). The two no_think rows are the only fair base-vs-tuned comparison in this suite: `delta_pp: 0.0`.

```
26-case suite, no_think template: base vs SFT-fixed (percent of each dimension)

M1_DST  (10)  base 40%   SFT 50%
M2_EXEC  (4)  base 100%  SFT 0%
M3_REC   (6)  base 50%   SFT 100%
M4_GUIDE (6)  base 100%  SFT 100%
```

### Part A — 40 held-out cases

*Source: `diag_sft.json` and `colab_full_verify_report.json` (timestamp 2026-12-19 15:30:37).*

| Run | Score | M1_DST (16) | M2_EXEC (10) | M3_RECOVERY (8) | M4_GUIDE (6) | p50, by dim |
|---|---:|---:|---:|---:|---:|---:|
| Diagnostic, default template (same file records `lora_B_nonzero 0/128`) | 11/40 · 27.5% | 4/16 · 25.0% | 2/10 · 20.0% | 0/8 · 0.0% | 5/6 · 83.3% | 11.6–12.2 s |
| Final verification — SFT-fixed → step-level DPO | 25/40 · 62.5% | 6/16 · 37.5% | 9/10 · 90.0% | 6/8 · 75.0% | 4/6 · 66.7% | 2.0–3.9 s |

The 11/40 total for the diagnostic row is the sum of its recorded per-dimension counts (4 + 2 + 0 + 5). The diag file's sample outputs show the default template writing prose instead of a tag; the final verification outputs are tag-only, consistent with the no_think template.

### Part B — 11 end-to-end tasks

*Source: `colab_full_verify_report.json` → `part_b_11_e2e`.*

| Task | Result | Steps | What the report records |
|---|---|---:|---|
| A-01 | pass | 6 | New tab + URL: stale click, then `ctrl+l`/`ctrl+t` + URL repeated; final URL ok |
| A-07 | pass | 1 | Form fill in one batch (`think`, `click`, `type`, … `done()`); submitted |
| D-01 | pass | 5 | Toggles: `click(#3)` repeated; final toggles correct (wifi/bluetooth/airplane on) |
| E-05 | pass | 7 | `wait(2000)` then `click(#1)` repeated; exported = true |
| E-06 | fail | 8 | Scrolled three times, then emitted a literal `click(#ID)` (placeholder, not a real element id); confirmed = false |
| H-01 | pass | 6 | Dismissed a popup, then clicked the target; popup = closed |
| H-02 | pass | 5 | Three-row list with same-named buttons: picked row #2 (beta), then repeated it; rows correct |
| G-02 | fail | 1 | DST step emitted three bare "查看…" lines instead of one valid tag; the VLM reply itself was right (`ERR_EVAL_4092`) |
| F-03 | fail | 3 | False goals: "那你幫我開啟" → `ADD "開啟應用程式並執行對應操作"`; "新增一個 新增" → `ADD "在桌面建立新的資料夾並命名"` |
| F-04 | fail | 4 | False triggers on English lyrics: "Oh yeah I m gonna make you mine" → `ADD` + `CHAT`; "We don t need no introduction tonight" → `STOP` |
| G-01 | pass | 1 | Screen-state question: `ADD` goal then `GUIDE`; the VLM answered honestly (no tab open) |

5 of the 7 passes took 5–7 steps and repeat the same action 4–6 times (A-01, D-01, E-05, H-01, H-02); only A-07 and G-01 finished in one step. So the anti-repeat goal of the DPO pass is not solved — the tasks pass on the end state, not on a clean trajectory.

## 04 · The bug that mattered: the zero-initialized `lora_B` adapter

A broken LoRA does not crash. It quietly returns the base model — and unless you check that the tuned model actually changed, the "after SFT" number is just the baseline with a new label.

### The symptom

The first SFT evaluation (`sft_eval.json`) came back at exactly the baseline: **12/26 = 46.2%**, same dimension split (M1_DST 2/10, M2_EXEC 4/4, M3_REC 0/6, M4_GUIDE 6/6). Comparing the two JSON files case by case, all 26 per-case outputs were identical to the untuned baseline (`baseline_eval.json`).

### Model-side diagnostic

`diag_sft.json` reports `active_adapters: ["default"]` — the adapter is registered and reported as active — yet across the 128 LoRA B matrices: `lora_B_count = 128`, `lora_B_nonzero = 0`, `lora_B_max_norm = 0.0`.

LoRA initialises A randomly and B to zeros, so the update ΔW = (α/r)·B·A is zero until B is trained. A model-side B that is all zeros at load time means the adapter is the identity: the loaded adapter contributed exactly nothing. That is consistent with the evidence from the run: the same output on every case.

### File-side diagnostic

`diag_safetensors.json` shows the file itself is not empty: 116.43 MB, 256 tensors, 128 `lora_B` tensors, **128/128 non-zero**, max norm 0.72688. The weights were trained and saved. But the tensor names in the file do not line up with the parameter names in the model:

```
file key : base_model.model.base_model.model.model.language_model.layers.0.mlp.down_proj.lora_B.weight
model key: base_model.model.model.language_model.layers.0.mlp.gate_proj.lora_B.default.weight
```

Two mismatches: the file carries a duplicated `base_model.model.` prefix, and the file names have no `.default.` adapter-name segment. When the state dict was loaded, nothing matched the model's parameters — and PEFT raised no error — so B stayed at its zero initialization while `active_adapters` still said `["default"]`.

### The fix, and whether it worked

Rewrite the state-dict keys to the names the model expects (strip the duplicated prefix, add the `.default.` adapter-name segment) and save the result as `sft_adapter_fixed`. Re-running the same diagnostic on the fixed checkpoint: `lora_B_count = 128`, `lora_B_nonzero = 128`, `lora_B_max_norm = 0.72688` (`sft_fixed_eval.json`) — the weights are bound, no longer zero.

Re-evaluated on the 26-case suite, no_think template:

- SFT fixed **17/26 (65.4%)** vs base 17/26 (65.4%) — `delta_pp: 0.0`.
- Per dimension: M3_REC 3/6 → **6/6**, M1_DST 4/10 → 5/10, M4_GUIDE 6/6 → 6/6, but M2_EXEC 4/4 → **0/4** (all four EX cases emit `click(#6)` instead of the ctrl+t hotkey).

> **Takeaway:** the fix recovered real, measurable learning (M3_REC and M1_DST up), but at this data scale the net on the 26-case suite is zero — the SFT step trades wins for losses rather than adding them. Both facts matter: you need the diagnostic to know the adapter is live, and you need a held-out suite that can show the trade.

## 05 · Failure analysis: where errors actually happen

### M1_DST is the bottleneck: 6/16 (37.5%) on Part A

Every other dimension clears 66%: M2_EXEC 9/10 (90.0%), M3_RECOVERY 6/8 (75.0%), M4_GUIDE 4/6 (66.7%). The 10 M1_DST failures sort into four kinds (case labels as recorded in the report):

- **Fragments and disfluent speech — 3 cases** (半句未完成, 口吃重複, 半句停頓). All three produced an `ADD` goal. M1-01 output `ADD "開啟程式總管 (explorer.exe) 並回覆使用者"` after the slowest generation in the suite: 29.4 s (median generation 3.2 s).
- **Non-command speech (English lyrics) — 3 cases** (英文歌詞1–3). They produced `ADD` goals, sometimes with a `CHAT` echo — e.g. M1-04: `ADD "新增瀏覽器分頁並建立與目前分頁之關聯"` followed by `CHAT "Oh yeah I m gonna make you mine"`.
- **Questions about the screen state — 3 cases** (質疑未完成, 反問有看畫面嗎, 詢問畫面內容). The reply is an `ADD` or a `CHAT` that does not look at the screen: M1-08 `CHAT "我尚未查看目前畫面，請先描述目前畫面上的內容與狀態"`. M1-09 degenerated into the line "查看目前畫面上的內容並回覆" repeated six times — a repetition loop.
- **Multi-goal decomposition — 1 case** (多步拆解≥2 ADD). One `ADD` folded both steps into one goal: `ADD "打開瀏覽器並前往 github.com"` instead of two `ADD`s.

The six M1_DST passes are the explicit commands: 問錯誤代碼, 禮貌請求ADD, 中途改口CANCEL+ADD, 寒暄混合動作, 明確急停STOP, 純問候CHAT. The model knows the canonical tag for a clear command; it does not get the *boundary* of a goal — when not to create one (fragments, lyrics), when the user is asking about the screen rather than commanding (answer grounded), and how to split a compound request. The same boundary shows up in the E2E false triggers: F-03 ("那你幫我開啟", "新增一個 新增") and F-04 (lyrics → `ADD`/`STOP`).

### The other Part B failures

- **E-06** — 8 steps, scrolled three times, then emitted a literal `click(#ID)` with the placeholder uninstantiated (4 times: steps 4, 6, 7, 8); confirmed = false.
- **G-02** — the DST step emitted three bare lines ("查看目前畫面上的錯誤代碼並回覆使用者" ×3) instead of one valid tag; the VLM's reply did contain the right error code (`ERR_EVAL_4092`).

### Latency

- Part A p50 per dimension: M2_EXEC 2623 ms, M3_RECOVERY 1984 ms, M1_DST 3002 ms, M4_GUIDE 3880 ms.
- Across all 40 Part A cases: median 3212 ms; slowest single generation 29 398 ms (M1-01). Failures take longer than passes: median 3962 ms vs 2599 ms.
- The diagnostic run in the default (thinking) template was ~4× slower: p50 11.6–12.2 s per dimension.

## 06 · Reproducibility and honest limitations

### What is in this report

Only numbers that appear in the recorded JSON/log files of the StreamOperator_v6 run: per-dimension and per-task results, adapter configuration, GGUF sizes and SHA-256 prefixes, and the diagnostic counts. Derived totals are marked as sums.

| File | What it records |
|---|---|
| `baseline_eval.json` | 26-case baseline, default template |
| `sft_eval.json` | 26-case first SFT run (identical to baseline) |
| `diag_sft.json` | model-side diagnostic (`lora_B_nonzero 0/128`), 40-case default-template dims, default vs no_think samples |
| `diag_safetensors.json` | file-side diagnostic: 128/128 non-zero `lora_B`, max norm 0.72688, mismatched key names |
| `sft_fixed_eval.json` | 26-case no_think: base vs SFT-fixed, `delta_pp 0.0`, post-fix `lora_B_nonzero 128/128` |
| `colab_full_verify_report.json` | final verification: Part A 40 cases + Part B 11 E2E tasks, timestamp 2026-12-19 15:30:37 |
| `export_summary.json`, `convert_log.txt` | GGUF sizes and sha256 prefixes; hf-to-gguf bf16 export log (17.9 GB) |

### What is not published

The training data, evaluation items (prompts and screenshots), evaluation harness code, training notebook, adapter weights and GGUF files are not published. The numbers here therefore cannot be re-run from this page alone; they are reported from the recorded eval files.

### Limits to read the numbers with

- **Small n.** 26 / 40 / 11 cases. One 26-case item = 3.85 pp; one Part A item = 2.5 pp; one Part B task = 9.1 pp. The M4_GUIDE drop 5/6 → 4/6 between the diagnostic and final runs is a single case.
- **Prompt template is a big lever.** The same untouched base scores 12/26 (46.2%) in the default template and 17/26 (65.4%) with the think block forced empty. Only the two no_think rows are a fair base-vs-tuned comparison; the "46.2% → 62.5%" headline across different suites and templates is not a before/after.
- **One run, no seeds, no error bars.** No repeated sampling or confidence intervals are recorded.
- **No DPO-only score on the 26-case suite.** The 40/11 numbers are the final verification only; the SFT-fixed no_think eval is the last step at which the base model and an adapter were compared head-to-head.
- **Training scale.** LoRA r = 16 on one 24 GB GPU; evaluation at the merged-checkpoint level. No quantized-model (GGUF) evaluation numbers are recorded, and no latency comparison versus the GGUF files is claimed.
- **Still open:** M1_DST at 6/16 (37.5%) — the goal boundary problem above — and the E2E repetition loop that lets 5 of 7 passes finish only after the same action is repeated several times.

---

[jwto (@Jwto826)](https://github.com/Jwto826) · [tolab home](https://github.com/Jwto826/Jwto826.github.io) · [X @jwtofxg1](https://x.com/jwtofxg1)
