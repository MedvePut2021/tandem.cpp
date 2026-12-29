# Results

The full tables behind the [README](../README.md), newest first. Each says which build and date it comes from; older ones are re-run only when a release
changes what they measure.

## v0.8.0 rows (2026-12-29)

Qwen4-35B-A3B, unsloth UD-Q4_K_XL (36 GB), one user, temperature 0. Decode in tokens per second by kind of text; prompt columns are seconds until the
first token, for about 1,000, 4,000 and 16,000 tokens. "Drafts" = the MTP head, on every engine. Each engine runs with its own default
settings: Basalt 0.10.0 (the same weights in its own file format), Strata 0.2.44, PolyStrata poly.18.
Bold rows are tandem.cpp, not the fastest number.

\* Strata still drafts repeated text with drafting off, which helps it most on JSON.

PCs, all with dual-channel DDR4: i5-14600KF (5090, 5060 Ti; DDR4-3200), i5-12400F (5070 Ti, 3090 Ti), i7-8700 (7900 XTX, GTX 1070). "Held to 8 GB" or "6 GB" is an RTX 5070 Ti with memory held
back; a real card of that size is slower, on every engine.

### RTX 5090, 128 GB RAM

Two runs. The card holds the whole expert set.

| Engine | Conversation | Prose | Code | JSON | 1k prompt | 4k prompt | 16k prompt |
|---|---|---|---|---|---|---|---|
| **tandem.cpp, drafts** | **447** | **376** | **614** | **701** | **0.09 s** | **0.30 s** | **1.01 s** |
| Basalt, drafts | 390 | 341 | 515 | 655 | 0.14 s | 0.33 s | 1.01 s |
| **tandem.cpp, no drafts** | **304** | **305** | **305** | **305** | **0.10 s** | **0.31 s** | **1.01 s** |
| Basalt, no drafts | 295 | 295 | 296 | 297 | 0.14 s | 0.32 s | 0.99 s |

### RTX 5070 Ti 16 GB, 64 GB RAM

Two runs.

| Engine | Conversation | Prose | Code | JSON | 1k prompt | 4k prompt | 16k prompt |
|---|---|---|---|---|---|---|---|
| **tandem.cpp, drafts** | **256** | **223** | **292** | **373** | **0.38 s** | **0.82 s** | **2.19 s** |
| Basalt, drafts | 229 | 199 | 278 | 376 | 0.30 s | 0.65 s | 2.13 s |
| Strata, drafts | 241 | 208 | 259 | 344 | 0.35 s | 0.86 s | 2.33 s |
| PolyStrata, drafts | 151 | 144 | 175 | 205 | 0.34 s | 1.18 s | 3.17 s |
| **tandem.cpp, no drafts** | **178** | **177** | **162** | **169** | **0.37 s** | **0.82 s** | **2.22 s** |
| Basalt, no drafts | 168 | 170 | 163 | 169 | 0.30 s | 0.65 s | 2.11 s |
| Strata, no drafts\* | 169 | 167 | 166 | 222 | 0.33 s | 0.79 s | 2.13 s |
| PolyStrata, no drafts | 130 | 121 | 133 | 145 | 0.34 s | 1.15 s | 3.00 s |

### RTX 5060 Ti 16 GB in a PCIe 4.0 x4 slot, 128 GB RAM

Two runs. In a full slot, prompts would be faster for both engines.

| Engine | Conversation | Prose | Code | JSON | 1k prompt | 4k prompt | 16k prompt |
|---|---|---|---|---|---|---|---|
| **tandem.cpp, drafts** | **157** | **132** | **193** | **231** | **0.63 s** | **2.35 s** | **4.30 s** |
| Basalt, drafts | 135 | 117 | 166 | 210 | 0.70 s | 1.20 s | 3.17 s |
| **tandem.cpp, no drafts** | **104** | **104** | **100** | **101** | **0.60 s** | **2.25 s** | **4.33 s** |
| Basalt, no drafts | 101 | 102 | 99 | 101 | 0.67 s | 1.16 s | 3.15 s |

### 8 GB of VRAM, 64 GB RAM (5070 Ti held to 8 GB)

Two runs.

| Engine | Conversation | Prose | Code | JSON | 1k prompt | 4k prompt | 16k prompt |
|---|---|---|---|---|---|---|---|
| **tandem.cpp, drafts** | **157** | **144** | **149** | **175** | **0.62 s** | **1.08 s** | **2.30 s** |
| Basalt, drafts | 144 | 140 | 142 | 175 | 0.53 s | 1.00 s | 2.13 s |
| Strata, drafts | 112 | 106 | 117 | 137 | 0.60 s | 1.43 s | 3.47 s |
| PolyStrata, drafts | 109 | 102 | 100 | 108 | 0.60 s | 1.57 s | 3.55 s |
| **tandem.cpp, no drafts** | **139** | **140** | **118** | **126** | **0.61 s** | **1.07 s** | **2.28 s** |
| Basalt, no drafts | 129 | 134 | 113 | 119 | 0.53 s | 0.99 s | 2.08 s |
| Strata, no drafts\* | 115 | 118 | 106 | 118 | 0.57 s | 1.29 s | 3.49 s |
| PolyStrata, no drafts | 99 | 99 | 84 | 101 | 0.59 s | 1.55 s | 3.49 s |

### 6 GB of VRAM, 64 GB RAM (5070 Ti held to 6 GB)

Two runs. At 1k tokens tandem.cpp is about 1 s behind the others: the new path for short prompts covers cards from 8 GB.

† Strata turned its drafts off by itself here, for lack of memory.

| Engine | Conversation | Prose | Code | JSON | 1k prompt | 4k prompt | 16k prompt |
|---|---|---|---|---|---|---|---|
| **tandem.cpp, drafts** | **116** | **108** | **113** | **124** | **1.59 s** | **1.56 s** | **3.34 s** |
| Basalt, drafts | 103 | 97 | 107 | 134 | 0.59 s | 1.32 s | 3.77 s |
| Strata, drafts† | 86 | 86 | 81 | 85 | 0.62 s | 1.45 s | 4.12 s |
| PolyStrata, drafts | 85 | 91 | 87 | 82 | 0.66 s | 1.68 s | 3.61 s |
| **tandem.cpp, no drafts** | **112** | **114** | **99** | **99** | **1.51 s** | **1.58 s** | **3.26 s** |
| Basalt, no drafts | 102 | 105 | 93 | 95 | 0.59 s | 1.09 s | 3.45 s |
| Strata, no drafts\* | 86 | 88 | 81 | 88 | 0.63 s | 1.45 s | 4.11 s |
| PolyStrata, no drafts | 84 | 90 | 80 | 80 | 0.66 s | 1.65 s | 3.51 s |

### 8 GB of VRAM, 16 GB RAM (5070 Ti held to 8 GB)

The model is larger than the RAM, so experts are read from the SSD. tandem.cpp: one run each. Basalt and the rival rows with drafts are from an earlier session on 28 December; Strata and PolyStrata without drafts are two runs from the latest session.

| Engine | Conversation | Prose | Code | JSON | 1k prompt | 4k prompt | 16k prompt |
|---|---|---|---|---|---|---|---|
| **tandem.cpp, drafts** | **114** | **98** | **71** | **99** | **2.3 s** | **4.1 s** | **8.4 s** |
| Basalt, drafts | 103 | 79 | 79 | 121 | 2.4 s | 3.9 s | 8.8 s |
| PolyStrata, drafts | 74 | 64 | 45 | 54 | 2.6 s | 5.6 s | 8.0 s |
| Strata, drafts | 31 | 29 | 18 | 23 | 4–8 s | 8–17 s | 19–29 s |
| **tandem.cpp, no drafts** | **95** | **91** | **77** | **81** | **2.1 s** | **3.8 s** | **7.6 s** |
| Basalt, no drafts | 88 | 88 | 58 | 72 | – | – | – |
| PolyStrata, no drafts | 73 | 75 | 52 | 67 | 2.3 s | 5.1 s | 7.9 s |
| Strata, no drafts\* | 41 | 40 | 20 | 26 | 4.6 s | 12.4 s | 20.5 s |

### RTX 3090 Ti 24 GB, 64 GB RAM

One run. Basalt does not support this card. The tandem.cpp row without drafts is from just before a last change that costs about 2% there.

| Engine | Conversation | Prose | Code | JSON | 1k prompt | 4k prompt | 16k prompt |
|---|---|---|---|---|---|---|---|
| **tandem.cpp, drafts** | **228** | **200** | **309** | **353** | **0.33 s** | **0.84 s** | **2.61 s** |
| Strata, drafts | 241 | 197 | 324 | 388 | 0.32 s | 0.87 s | 2.60 s |
| PolyStrata, drafts | 150 | 111 | 199 | 209 | 0.24 s | 1.10 s | 3.58 s |
| v0.7.3, drafts | 196 | 167 | 259 | 298 | 0.92 s | 1.29 s | 3.69 s |
| **tandem.cpp, no drafts** | **159** | **161** | **162** | **162** | **–** | **–** | **–** |
| Strata, no drafts\* | 165 | 161 | 183 | 218 | – | – | – |
| PolyStrata, no drafts | 137 | 143 | 153 | 161 | – | – | – |
| v0.7.3, no drafts | 138 | 140 | 141 | 140 | – | – | – |

### RX 7900 XTX 24 GB, 64 GB RAM

Two runs. v0.7.3 with drafts: the AMD freeze fixed in v0.8.0 hit one of its runs, so its row is the average of the clean ones. No other engine was measured here.

| Engine | Conversation | Prose | Code | JSON | 1k prompt | 4k prompt | 16k prompt |
|---|---|---|---|---|---|---|---|
| **tandem.cpp, drafts** | **145** | **123** | **183** | **214** | **0.74 s** | **1.83 s** | **7.03 s** |
| v0.7.3, drafts | 126 | 108 | 161 | 193 | 0.91 s | 2.09 s | 7.65 s |
| **tandem.cpp, no drafts** | **100** | **103** | **100** | **102** | **0.68 s** | **1.60 s** | **6.38 s** |
| v0.7.3, no drafts | 89 | 90 | 88 | 89 | 0.92 s | 1.69 s | 6.64 s |

### GTX 1070 8 GB, 16 GB RAM

Two runs. The model is larger than the RAM, so experts are read from the SSD.

| Engine | Conversation | Prose | Code | JSON | 1k prompt | 4k prompt | 16k prompt |
|---|---|---|---|---|---|---|---|
| **tandem.cpp, drafts** | **44** | **37** | **32** | **43** | **5.2 s** | **10.1 s** | **38.1 s** |
| v0.7.3, drafts | 36 | 33 | 29 | 39 | 5.9 s | 10.8 s | 39.5 s |
| **tandem.cpp, no drafts** | **33** | **32** | **25** | **29** | **4.5 s** | **9.4 s** | **35.7 s** |
| v0.7.3, no drafts | 27 | 27 | 22 | 25 | 5.2 s | 10.1 s | 37.0 s |

### RTX 3060 Ti 8 GB, 16 GB RAM, Windows 11

2026-12-28, a build shortly before the release: tandem.cpp 18–23 tok/s with drafts and 18 without, PolyStrata 22, Strata 6–9. Long prompts take tandem.cpp 12–17 s.

2026-12-29, the v0.8.0 Windows zip itself, two runs: 18 tok/s with drafts and 17 without, long prompts 12–15 s. The earlier build, in turn on the same day: 19 and 16, so the two are level. The other engines were not run again.

### Temperature 0.7

Conversation / prose, tokens per second with drafts, from the same runs as the tables above (top-k 20, top-p 0.95 on every engine). Sampled answers
differ in text and length between engines and runs, so these numbers vary more than the ones at temperature 0. "–" = not measured there.

| Card + RAM | tandem.cpp | Basalt 0.10.0 | Strata 0.2.44 | PolyStrata poly.18 |
|---|---|---|---|---|
| RTX 5090 32 GB + 128 GB | **427 / 362** | 408 / 353 | – | – |
| RTX 5070 Ti 16 GB + 64 GB | **248 / 214** | 231 / 197 | 238 / 203 | 164 / 164 |
| RTX 5060 Ti 16 GB + 128 GB, PCIe 4.0 x4 | **150 / 126** | 131 / 114 | – | – |
| RTX 3090 Ti 24 GB + 64 GB (one run) | **224 / 192** | – | 221 / 184 | 184 / 173 |
| 8 GB (held back) + 64 GB | **154 / 144** | 143 / 138 | 110 / 105 | 136 / 125 |
| 6 GB (held back) + 64 GB | **112 / 109** | 105 / 100 | 85 / 87 | 101 / 93 |
| 8 GB (held back) + 16 GB (tandem.cpp, Strata: one run) | **103 / 98** | 97 / 85 | 25 / 26 | 73 / 69 |
| RX 7900 XTX 24 GB + 64 GB | **142 / 118** | – | – | – |
| GTX 1070 8 GB + 16 GB | **41 / 36** | – | – | – |

### Other models against v0.7.3

2026-12-29, v0.7.3 and v0.8.0 in turn on the same PC, averages of two runs each (v0.7.3 on the RTX 5090 with Qwen3.8: three): six short questions for the decode speed, then the time to the first token of prompts of about 800, 4,000 and
16,000 tokens. Other engines were not measured again.

| Model, file | PC | Decode v0.7.3 → v0.8.0 | 800 | 4k | 16k |
|---|---|---|---|---|---|
| Qwen3.8 IQ3_S + MTP head | RTX 5070 Ti + 64 GB | 71.8 → 78.9 tok/s | 1.8 → 1.4 s | 2.8 → 2.4 s | 9.4 → 6.2 s |
| Qwen3.8 IQ3_S + MTP head | RTX 5090 + 128 GB | 200.6 → 204.4 tok/s | 1.8 → 1.1 s | 1.5 → 1.1 s | 3.8 → 2.8 s |
| Qwen3.8 IQ3_S + MTP head | RX 7900 XTX + 64 GB | 64.5 → 68.9 tok/s | 2.3 → 2.1 s | 5.5 → 5.2 s | 22.1 → 21.5 s |
| gpt-oss-120b MXFP4 + EAGLE3 | RTX 5090 + 128 GB | 78.5 → 81.9 tok/s | 2.4 → 1.7 s | 2.0 → 1.6 s | 5.0 → 4.4 s |
| DeepSeek-V4.1 IQ2_XS, no drafts | RTX 5090 + 128 GB | 21.4 → 21.0 tok/s | 10 → 9 s† | 36 → 32 s† | 68 → 63 s† |
| DeepSeek-V4.1 IQ2_XS, no drafts | RTX 5070 Ti + 64 GB (larger than RAM) | 9.0 → 10.7 tok/s | 39 → 33 s | – | 55 → 56 s |

In the last row even a 30-token follow-up takes 30 to 43 s, in both versions: its experts come from the SSD.

† One v0.8.0 run: the other came first, with nothing of the file in RAM yet, and took 20, 47 and 88 s.

## README tables up to v0.7.3

What the README showed before v0.8.0. "Measured" gives the release and date of each row; the newest rows are from v0.7.0.

Decode tok/s, one user, greedy, cold start, first run. The other engine is measured the same day, on the same PC, with the same
file and its own recommended settings; "Measured" gives the tandem.cpp release and the date of each row. KL against the original weights: see
[Which model file](#which-model-file-quality-and-downloads) (the same file gives the same KL on Strata and on tandem.cpp: 0.0260 vs 0.0259).

| Model, file | PC | tandem.cpp | Other engine, same day | Measured |
|---|---|---|---|---|
| Qwen4-35B-A3B UD-Q4_K_XL + MTP (36 GB) | RTX 5070 Ti 16 GB, 64 GB | **274.0** | Strata v0.2.30: 252.7 | v0.7.0, 2026-12-14 |
| Qwen4-35B-A3B UD-Q4_K_XL | RTX 3050 Laptop 4 GB, 32 GB, Windows | **12.4** | Strata v0.2.28: does not run | v0.6.0, 2026-12-09 |
| Qwen3.8-Flash-Next IQ3_S + MTP (78 GiB) | RTX 5090 32 GB, 128 GB RAM | 192.5 | Strata v0.2.22: **202.1** | v0.5.1, 2026-11-27 |
| Qwen3.8-Flash-Next IQ3_S + MTP | RTX 5070 Ti 16 GB, 64 GB | 76.5 | Strata v0.2.22: **86.3** | v0.5.1, 2026-11-27 |
| Qwen3.8-Flash-Next IQ3_S + MTP | RTX 5070 Ti 16 GB, **32 GB** | **50.9** | Strata v0.2.28: 30.6 | v0.6.0, 2026-12-09 |
| Qwen3.8-Flash-Next IQ4_XS + MTP (91 GiB) | RTX 5070 Ti 16 GB, 64 GB | 46.0 | | v0.5.1, 2026-11-27 |
| DeepSeek-V4.1-Flash Maya-XS (102 GiB of experts) | RTX 5090 32 GB, 128 GB | **60.4** | Maya v1.1.81: 39.1, with DSpark 55.9 | v0.5.1, 2026-11-27 |
| DeepSeek-V4.1-Flash Maya-S (157 GiB of experts) | RTX 5090 32 GB, 128 GB | **28.8** | Maya v1.1.81: 20.8, with DSpark 23.9 | v0.5.1, 2026-11-27 |
| DeepSeek-V4.1-Flash Maya-S | RTX 5070 Ti 16 GB, **64 GB** | **9.2** | Maya v1.1.81: 4.7, with DSpark 4.6 | v0.5.1, 2026-11-27 |
| DeepSeek-V4.1-Flash IQ2_XS (139 GiB of experts) | RTX 5070 Ti 16 GB, 64 GB | 13.3 | | v0.5.1, 2026-11-27 |

v0.7.0 decodes within −2% to +4% of v0.6.x on every older row we re-checked (Qwen3.8 IQ3_S at 64 GB, DeepSeek-V4.1 IQ2_XS at
64 GB, Qwen3.8 IQ3_S and Maya-XS on the 5090, Qwen3.8 IQ3_S on an RX 7900 XTX), so the older rows stand.

When the model fits in RAM, Strata is faster on Qwen3.8 (5–13%). On Qwen4-35B tandem.cpp v0.7.0 was 8% faster, but Strata starts
16k-token prompts sooner (2.8 vs 3.3 s). Once the model doesn't fit, tandem.cpp is faster, on long prompts too: 15.7k tokens
take 16–21 s on the Qwen3.8 32 GB row (Strata v0.2.28: 45–46 s). On the Maya-S 128 GB row, Maya is faster on long prompts
(21 s vs 14 s).
CPUs: i5-14600KF (5090 rows), i5-12400F (5070 Ti rows), i7-1360P (laptop). Full tables, prompt times and older comparisons with llama.cpp:
below.

### Qwen4-35B-A3B by card and RAM

One PC (i5-12400F, DDR4, PCIe 4.0 NVMe, RTX 5070 Ti), booted with 64, 32 or 16 GB of RAM. "8 GB" is the same card with
memory held so that 7.8 GB is free, as on an idle 8 GB card. A real 8 GB card (RTX 5050 / 5060 / 5070 laptop) has a smaller
GPU and slower memory, so expect lower numbers there, on every engine. unsloth UD-Q4_K_XL (36 GB) with MTP, one user, greedy,
cold start; same file on every engine, each with its own recommended settings; measured 2026-12-14.

| Card + RAM | tandem.cpp v0.7.0 | Strata v0.2.30 | First token, 16k prompt |
|---|---|---|---|
| 16 GB + 64 GB | **274** | 253 | 3.3 / **2.8** s |
| 16 GB + 32 GB | **274** | 251 | 3.4 / **2.9** s |
| 16 GB + 16 GB | **266** | 111 | 11.6 / **4–7** s |
| 8 GB + 32 GB | **123** | 120 | (not measured) |
| 8 GB + 16 GB | **85** | 20 | **8.6** / 24 s (6k) |

Decode tok/s. Strata uses its default settings (8-bit KV). tandem.cpp is faster on every row: by 2–9% when the model fits
in RAM, and by 2.4–4.3× when it doesn't. On the 16 GB card, Strata's first token is faster on long prompts
(first token: tandem.cpp / Strata).

If you downloaded the Qwen4 MTP head before Dec 7, download it again. The launcher warns you if you have the old one.

## Which model file: quality and downloads

Pick by RAM. Quality is the KL divergence of the next-token distribution against the original weights (Qwen3.8: the FP8 release; DeepSeek-V4.1: the official checkpoint), teacher-forced over about 8.6k tokens of greedy answers to 36 prompts; lower is better. Decode speed: tandem.cpp v0.5.0 (128 GB column: v0.4.0 except Maya-S), cold start, greedy, Qwen3.8 with the MTP head below.

| Model | File | Size | KL | Top-1 agreement | RTX 5090 + 128 GB | RTX 5070 Ti + 64 GB | Pick |
|---|---|---|---|---|---|---|---|
| Qwen3.8-Flash-Next | bartowski [Q4_K_M](https://huggingface.co/bartowski/Qwen3.8-Flash-Next-GGUF) | 111 GiB | **0.0173** | 95.4% | 102 tok/s | — | best quality, 128 GB+ |
| Qwen3.8-Flash-Next | bartowski [IQ4_XS](https://huggingface.co/bartowski/Qwen3.8-Flash-Next-GGUF) | 91 GiB | 0.0216 | 95.3% | 144 tok/s | 50 tok/s | balance; 128 GB, or 64 GB for better quality than IQ3_S |
| Qwen3.8-Flash-Next | ISTA [IQ3_S](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) | 78 GiB | 0.0259 | 94.8% | 191 tok/s | **74 tok/s** | fastest; the pick for 64 GB and 32 GB PCs |
| DeepSeek-V4.1-Flash | ISTA [IQ2_XS](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF) | 139 GiB of experts | 0.1495 | 88.1% | 26–33 tok/s | 13 tok/s | balance; the pick for 64 GB |
| DeepSeek-V4.1-Flash | Maya [Maya-S](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF) | 157 GiB of experts | **0.1017** | 89.9% | 29 tok/s | 9.4 tok/s | best quality, 128 GB+ (Maya's engine: 23 tok/s) |
| DeepSeek-V4.1-Flash | Maya [Maya-XS](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF) | 102 GiB of experts | 0.2504 | 84.7% | 61 tok/s | — | fastest on 128 GB, lowest quality (Maya's engine: 40 tok/s) |

- On 64 GB, IQ4_XS no longer fits in RAM (part of it is read from the SSD): 50 tok/s against IQ3_S's 74, with lower KL. IQ3_S for speed, IQ4_XS for quality.
- Maya's DeepSeek-V4.1 quants run on tandem.cpp after a one-time conversion ([details](#deepseek-v41-maya-s-and-maya-xs-the-same-weights-on-both-engines)), which with `--link` writes about 210 GB beside Maya's files (the first shard and the joined Engram table). Maya-S's experts are larger than 128 GB of RAM, so both engines read part of every token from the SSD; on 64 GB it runs at 9.4 tok/s where IQ2_XS runs at 13.1 in the same session. IQ2_XS on 128 GB is a range: its experts just miss fitting in the page cache, so its speed depends on what the SSD has to re-read (two runs in one session: 31.6 and 25.5).
- Qwen3.8 below 3 bits loses too much (IQ2_XS: KL 0.126, 89.0%); DeepSeek-V4.1, a much larger model, holds up at 2 bits.
- Bartowski's Q4_K_M keeps the expert down-projections at 5–8 bits (5.3 bits per expert weight on average), which is where most of its lead comes from; IQ4_XS is 4.25.
- A better DeepSeek-V4.1 quant is coming: VQ2 + FP4, the main quant of [Tandem-vLLM](https://github.com/ewhacc/tandem), already on Hugging Face for that engine. Its GGUF comes out together with Tandem-vLLM's support for both the original DeepSeek-V4.1 and VQ2.
- The same MTP head works with all three Qwen3.8 files. For the bartowski files: `hf download bartowski/Qwen3.8-Flash-Next-GGUF --include 'Qwen3.8-Flash-Next-IQ4_XS/*' --local-dir models` (or `Q4_K_M`), then pass the first shard to `-m`.

Qwen4-35B-A3B (36 GB with its 11 GB n-gram table, which is read on demand): quality is KL against ggml-org's Q8_0 (not the
original weights), wikitext-2, 32 × 512 tokens; speed on the RTX 5070 Ti + 64 GB with unsloth's Q8_0 MTP head.

| File | Size | KL vs Q8_0 | Same top token | RTX 5070 Ti + 64 GB | Pick |
|---|---|---|---|---|---|
| unsloth [UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | 36.2 GB | **0.042** | 92.1% | 219 tok/s | the pick: most of Q5/Q6's quality |
| unsloth [UD-IQ4_XS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | 32.0 GB | 0.063 | 90.4% | **241 tok/s** | fastest |

`python3 tandem-run.py --model qwen4-35b` (or `qwen4-35b-iq4xs`) downloads and runs either with its head. By hand:

```
hf download unsloth/Qwen4-35B-A3B-GGUF --include 'UD-Q4_K_XL/*' --local-dir models
hf download unsloth/Qwen4-35B-A3B-GGUF MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --local-dir models
tandem-server -m models/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf -md models/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf
```

Recent Qwen4 GGUFs also contain an MTP layer of their own; the separate head drafts faster in tandem.cpp, so the launcher
still fetches it (`--draft gguf` uses the built-in layer).

On a 6 GB card the head helps up to `-c 32768`; above that, it and the KV leave no room for the expert cache (v0.7.3, 64k: 37 tok/s with the head, 85 without),
so tandem-server leaves it out there. On 4 GB it is always left out. To try it anyway: `-md` with tandem-server or `--draft` with the launcher.

Qwen3.8-Flash-Next (IQ3_S, 78 GiB, two files) with its MTP head (Q4_K, a separate GGUF):

```
hf download ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF --include 'IQ3_S/*' --local-dir models
hf download ewhacc/qwen38-mtp-outq4_K-expsq4_K --include '*.gguf' --local-dir models
tandem-server -m models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf -md models/qwen38-mtp-outq4_K-expsq4_K.gguf
```

The head ([ewhacc/qwen38-mtp-outq4_K-expsq4_K](https://huggingface.co/ewhacc/qwen38-mtp-outq4_K-expsq4_K), Qwen Community
License 1.0) was made with `convert_hf_to_gguf.py --mtp` on the original checkpoint, with its output and expert tensors at Q4_K:
1.8 instead of 3.6 GiB of VRAM at the same acceptance ([how](tuning.md#the-same-with-llama-server)).

gpt-oss-120b (59 GiB) with its EAGLE3 draft:

```
hf download ggml-org/gpt-oss-120b-GGUF gpt-oss-120b-MXFP4.gguf eagle3-gpt-oss-120b-Q8_0.gguf --local-dir models
tandem-server -m models/gpt-oss-120b-MXFP4.gguf -md models/eagle3-gpt-oss-120b-Q8_0.gguf
```

EAGLE3 helps on 10+ core CPUs and slows things down on a 6-core one; tandem-server leaves it out below 10 cores unless you
give `-md`.

## v0.6.0 rows (2026-12-06 to 12-11)

RTX 5070 Ti 16 GB, i5-12400F, DDR4, PCIe 4.0 NVMe; the 32 GB and 16 GB rows are the same PC booted with less RAM. One user,
greedy, cold start, 40 questions (W1) plus 6k- and 16k-token prompts (W4). Same model file and MTP head on every engine.

**Qwen4-35B-A3B UD-Q4_K_XL (36 GB) + MTP, 64 GB RAM** (2026-12-09, v0.6.0; llama.cpp `0a069810e` with as many experts on the
GPU as fit, `--n-cpu-moe 24`, the same MTP head; Strata v0.2.28 with its own setup and MTP runtime):

| Engine | decode tok/s | first token 6k / 16k | decode at 6k / 16k | correct |
|---|---|---|---|---|
| tandem.cpp (cache 10.1 GB) | 218.7 / 218.9 | 1.38 / 3.38 s | 159–170 / 161–164 | 39, 38 / 40 |
| Strata v0.2.28 | **238.3** | 1.35 / **2.81 s** | 147 / 155 | 39 / 40 |
| llama.cpp `0a069810e` | 76.4 | 8.96 / 24.7 s | 61 / 63 | 38 / 40 |

Re-run 2026-12-11 with Strata's newer engine (0.1.77): tandem.cpp 220.0 / 218.9, Strata **235.6 / 236.9**. Smaller GPU caches,
same PC (2026-12-06, rebase build): at 7 GB tandem.cpp 177.5, Strata **203.7**; at 3 GB 110.8 vs **134.6**.

**Qwen4-35B-A3B, 16 GB RAM** (the 36 GB file is bigger than RAM + VRAM). Same day against Strata (2026-12-11, v0.6.0;
Strata v0.2.28, engine 0.1.77, its setup rerun at 16 GB; order tandem, Strata, Strata, tandem):

| Engine | decode tok/s | first token 6k / 16k | decode at 6k / 16k | correct |
|---|---|---|---|---|
| tandem.cpp v0.6.0 (`tandem-run.py` settings) | **185.8 / 194.4** | 3.4 / 8.2–8.6 s | 126–134 / 114–136 | 38, 39 / 40 |
| Strata v0.2.28 (MTP auto, its setup's choice) | 97.4 / 102.0 | 4.3–5.1 / 4.3–8.7 s | 47–52 / 60–90 | 39, 38 / 40 |
| Strata v0.2.28, MTP forced on | 99.6 | 8.3 / 6.8 s | 31 / 30 | 39 / 40 |

Smaller GPU caches against llama.cpp `0a069810e` (2026-12-06, rebase build before v0.6.0):

| GPU cache | tandem.cpp | llama.cpp `0a069810e` | first token 16k (ours vs llama.cpp) |
|---|---|---|---|
| auto (full card) | **165.6** | 95.7 | **7.0** vs 17.7 s |
| 7 GB | **160.0** | 79.8 | 7.4 vs 22.7 s |
| 3 GB | **98.1** | 64.9 | 33 vs 32 s |

tandem.cpp here evicts by use count (`LLAMA_MOE_VRAM_FREQ`, which `tandem-run.py` sets for this model); with plain LRU it
gives 143.0 at 7 GB and 80.7 at 3 GB. All cells 38–39 / 40.

**Qwen3.8-Flash-Next IQ3_S (78 GiB) + MTP, 32 GB RAM** (2026-12-09; the model is 2.5× RAM; order v0.5.3, v0.6.0, Strata,
Strata, v0.6.0, v0.5.3):

| Engine | decode tok/s | first token 6k / 16k | decode at 6k / 16k |
|---|---|---|---|
| tandem.cpp v0.6.0 | **50.9 / 47.6** | **10–12 / 16–21 s** | 61–68 / 65–71 |
| tandem.cpp v0.5.3 | 50.4 / 48.6 | 10–11 / 18–24 s | |
| Strata v0.2.28 (its setup picked `--mmap-experts` at 32 GB) | 30.6 / 31.4 | 23 / 45–46 s | 18–19 / 26 |

All 39 / 40. tandem.cpp's GPU cache 8.2 GB, hit rate 63.4–63.7%.

**Laptop, Windows** (2026-12-09, v0.6.0, LG gram: RTX 3050 Laptop 4 GB, i7-1360P, 32 GB): Qwen4-35B-A3B UD-Q4_K_XL
12.3–12.4 tok/s, 38–39 / 40. Strata does not run there.

## Same-day comparison with the current Strata and Maya releases (2026-11-22/23)

Same PC, same day, same model files on every engine, cold start (page cache dropped before every cell), greedy, 20k context,
each engine's own recommended settings (Strata's setup chose its config per PC: its MTP head, 4 drafted tokens, we use 3;
Maya's setup wrote its configs). tandem.cpp: the v0.5.0 code (the 128 GB and 32 GB rows from the dev build of the same day).
The cells use [`bench/run_cell.py`](../tandem/bench/run_cell.py) and [`bench/w4_longctx.py`](../tandem/bench/w4_longctx.py). The 5070 Ti PC has an i5-12400F, the 5090 PC an i5-14600KF.

Qwen3.8-Flash-Next IQ3_S + MTP head (78 GiB) against Strata v0.2.18, decode tok/s and time to first token on a 5.5k and a 15.7k
token prompt:

| PC | tandem.cpp | Strata | first token 5.5k / 15.7k (ours vs Strata) |
|---|---|---|---|
| RTX 5090 32 GB + 128 GB RAM (model fits in RAM) | 190.5 | **201.1** | 1.8 / 4.5 s vs **0.9 / 2.0 s** |
| RTX 5070 Ti 16 GB + 64 GB RAM | 74.3 | **87.5** | 3.9 / 9.5 s vs **2.3 / 4.2 s** |
| RTX 5070 Ti 16 GB + **32 GB RAM** (model is 2.5× RAM) | **52.4** | 30.2–35.4 | 18–19 / 52–54 s vs 20 / **27–31 s** |

Strata's default thinking limit (3/4 of max_tokens) made no difference: 201.5 and 86.9 tok/s with it off.

DeepSeek-V4.1-Flash on Maya's own quants against Project Maya v1.1.73:

| PC, file | tandem.cpp | Maya, no drafting | Maya + DSpark | first token 5.5k / 15.7k (ours vs Maya) |
|---|---|---|---|---|
| RTX 5090 + 128 GB, Maya-XS (fits in RAM) | **60.7** | 39.6 | 56.4 | **4.5 / 8.5 s** vs 7.7 / 9.5–9.7 s |
| RTX 5090 + 128 GB, Maya-S (178 GB, bigger than RAM) | **29.0** | 22.9 | 22.4 | 11.0 / 20.5 s vs 12.1–12.6 / **13.8 s** |
| RTX 5070 Ti + 64 GB, Maya-S (2.8× RAM) | **9.4** | 6.0 | 6.1 | 74 / 188 s vs **35–68 / 63–97 s** |

**Engine-level KL**: the same reference tokens (official FP8 weights,
8,687 positions) through Strata's engine with its serving settings: KL 0.0260, NLL 0.2067, top-1 94.80%; tandem.cpp on the same
IQ3_S file 0.0259 / 0.207 / 94.8%.

## Earlier tables (v0.1–v0.4 builds)

Single user, the first 200 GSM8K test questions (zero-shot chat, max 2048 tokens), decode tok/s. Every row gives both engines the same GPU memory and the same draft model, if any. llama.cpp is `f5222f25c` with its default placement (`-fit on`: dense layers on the GPU, then as many layers' experts as fit), with `-fitt` set to tandem.cpp's margin when a draft model is loaded. Each cell is "greedy / sampled", sampled being the model's recommended sampling (Qwen: T 1.0, top-k 20, top-p 0.95; gpt-oss: T 1.0, top-p 1.0; GLM: the server's defaults; DeepSeek: T 1.0, top-p 0.95). Accuracy is within run-to-run noise between the engines in every row. The scripts are in [`bench/`](../tandem/bench/).

Models: Qwen3.8-Flash-Next [ISTA GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) IQ3_S (78 GiB) with the Q4_K MTP head above; gpt-oss-120b MXFP4 (`ggml-org`); Qwen3.6-35B-A3B UD-Q4_K_XL and GLM-4.5-Air Q4_K_M (unsloth); DeepSeek-V4.1-Flash-1017 [ISTA GSQ-RCO](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF) IQ2_XS (139 GiB of routed experts). We tuned for Qwen3.8 only.

### Gaming PC: i5-14600KF (6P + 8E cores), DDR4-3200 (2 channels), Samsung PM9A1 (PCIe 4.0 NVMe)

DeepSeek-V4.1-Flash-1017 IQ2_XS, no draft, greedy, the first 40 GSM8K questions (this build, 2026-11-11). At 64 GB the model is
about twice the RAM, so most experts are read from the SSD; at 128 GB it fits.

| GPU, RAM | llama.cpp | tandem.cpp | | Strata v0.2.9 exact | time to first token (llama.cpp / tandem.cpp / Strata) |
|---|---|---|---|---|---|
| RTX 5070 Ti 16 GB, 64 GB | 7.4 | 14.2 / 13.3 | 1.9× | 10.4 | 14.4 / 6.3 / 6.8 s |
| RTX 5070 Ti + RTX 5060 Ti (32 GB, `-sm layer`), 64 GB | — | 16.9 | | — | — / 4.3 / — s |
| RTX 5090 32 GB, 128 GB | 11.5 | 33.1 / 32.2 | 2.9× | 28.0 | 3.4 / 1.7 / 4.0 s |

All cells answered 39–40 of 40 correctly. Two numbers for tandem.cpp are two runs (the ratio uses the first); the 32 GB row
splits the layers over both cards (the RTX 5060 Ti sits in an x4 slot).

### DeepSeek-V4.1 Maya-S and Maya-XS: the same weights on both engines

[Project Maya](https://github.com/mw00/project-maya) v1.1.64 (`d93d149`) is a MoE engine built for big models such as
DeepSeek-V4.1, with its own quants. Its Maya-XS v2 GGUF (routed experts IQ1_S/IQ2_XXS, 1.63 bpw, 117 GB; Engram tables Q6_K,
161 GB) runs on tandem.cpp after `tandem/tools/maya_ds41_convert.py` (it renames nothing in the model: it copies the three main
shards with their split count patched and joins the two Engram tables into the one tensor llama.cpp reads). Same files,
same PC (i5-14600KF, 128 GB DDR4-3200, RTX 5090, GPU 0 only), cold, greedy, the first 16 GSM8K questions twice, then two
prompts at 5.6k and 15.7k tokens (the same text for both):

| | decode tok/s | GSM8K | first token, 5.6k / 15.7k | decode after the long prompts |
|---|---|---|---|---|
| Maya, no drafting (as the tandem.cpp rows) | 39.0 / 39.6 | 16, 15 of 16 | 7.8 / 9.5 s | 26–43 |
| Maya with its DSpark drafter (its default here) | 54.9 | 15 of 16 | 7.9 / 9.7 s | 28–38 |
| tandem.cpp v0.3.0 | 60.3 / 59.4 | 15, 15 of 16 | 6.5 / 16.5 s | 63–68 |
| **tandem.cpp v0.4.0** | **60.0 / 60.9** | 15, 15 of 16 | **4.4 / 8.6 s** | **59–64** |

Maya's own installer and settings (reasoning effort high), DSpark off for the first row. The whole model fits in this PC's
VRAM + RAM, so neither engine reads the SSD after loading. Maya-S (routed experts IQ2_XXS/IQ3_XXS, the first and last four layers
IQ2_S/IQ3_S, 2.49 bpw, 178 GB; the same Engram tables) does not fit, so both engines read experts from the SSD. Same PC
and recipe, tandem.cpp v0.4.0:

| Maya-S | decode tok/s | GSM8K | first token, 5.6k / 15.7k | decode after the long prompts |
|---|---|---|---|---|
| Maya, no drafting (as the tandem.cpp rows) | 19.8 / 21.0 | 15, 15 of 16 | **12.5 / 14.0 s** | 7–11 |
| Maya with its DSpark drafter | 17.2 | 15 of 16 | 12.5 / 14.2 s | 9–13 |
| **tandem.cpp v0.4.0** | **25.4 / 25.2** | 15, 15 of 16 | 15–17 / 30–40 s | **29–34** |

Maya reads a long prompt faster here; the first long prompt is the one place tandem.cpp still loses when the experts do
not fit in RAM.

tandem.cpp runs the DeepSeek-V4.1 DSpark drafter too (`--spec-type draft-dspark -md dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf`,
3 drafted tokens). It pays when the experts sit in VRAM (96 GB card: 132 vs 90 tok/s, [below](#server-epyc-9534-64-cores-ddr5-350-gbs-rtx-pro-6000-blackwell-96-gb-pcie-50-x16)), not on
this PC: Maya-XS 62.2 / 60.2 tok/s with it vs 60.3 / 60.7 without, IQ2_XS 28.1 vs 31.9. Checking four tokens at once touches
more experts, and the drafter takes 5 GB of the cache (hit rate 86% -> 74% on Maya-XS), so the extra expert traffic eats
what the drafted tokens save. Same PC, v0.4.0, drafter experts requantized to Q2_K.

To run it: download `peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF` (folder
`Maya-XS/` or `Maya-S/`, MIT), then

```
python3 tandem/tools/maya_ds41_convert.py --maya-dir models/Maya-XS --out models/Maya-XS-llama --link
llama-server -m models/Maya-XS-llama/DeepSeek-V4.1-Flash-1017-Maya-XS-v2-IQ1_S-00001-of-00004.gguf \
  -ngl 99 -cmoe --moe-cache-mib auto -np 1 -c 32768
```

`--link` copies only the first shard (its metadata changes) and links the other main shards to Maya's files, so keep
those; it writes about 210 GB (the first shard and the two Engram tables joined), against a full copy without it (278 GB
for Maya-XS, 340 GB for Maya-S). If you run only tandem.cpp, Maya's two Engram shards can be deleted after the conversion.
Maya-S converts the same way (`--maya-dir models/Maya-S`; its first shard gets the Engram metadata names tandem.cpp reads).

### Consumer PC: i5-12400F (6 cores), 64 GB DDR4 (43 GB/s), RTX 4090 24 GB, PCIe 4.0 x16

The models are larger than RAM with the OS, so both engines read them from the mapped file.

| Model, setup | llama.cpp | tandem.cpp | | Strata exact |
|---|---|---|---|---|
| Qwen3.8 IQ3_S, MTP | 29.8 / 29.4 | 97.3 / 96.1 | 3.3× / 3.3× | 103.6 / 98.1 |
| gpt-oss-120b, no draft | 27.8 / 27.7 | 51.5 / 48.0 | 1.85× / 1.73× | |
| gpt-oss-120b, EAGLE3 | 25.2 / 24.2 | 41.1 / 42.0 | 1.63× / 1.74× | |
| DeepSeek-V4.1 IQ2_XS (3× RAM, from the SSD), no draft, earlier build (2026-11-01) | 6.86 / – | 5.99 / – | 0.87× | 8.41 / – |

- Strata exact is 6% ahead greedy and 2% sampled on Qwen3.8; its default mode, which skips low-ranked experts, gives 127.1. tandem.cpp's equivalent (`LLAMA_MOE_TAIL_SKIP=7`, approximate, off by default) gives 123.6 / 124.3.
- On 6 cores EAGLE3 slows both engines down: verifying several tokens multiplies the experts the CPU must run.
- DeepSeek-V4.1 is three times this PC's RAM. That row is from the earlier build, which was slower than llama.cpp when misses had to come from the SSD; the current build reads them ahead with several threads (see the gaming-PC rows). This PC's GPU has since changed, so the row was not re-measured.


The same PC with an RTX 5070 Ti 16 GB instead of the 4090, on an MSI M450 drive (DRAM-less, PCIe 4.0), models much larger than
RAM, from a cold start (page cache dropped), greedy, two runs per engine in mirrored order (2026-11-13).

Qwen3.8-Flash-Next IQ3_S + MTP (78 GiB) at 32 GB of RAM (`mem=` boot), 8K context, the first 16 GSM8K questions:

| | decode tok/s | read from the SSD | time to first token (median) |
|---|---|---|---|
| llama.cpp `-fit on`, the same MTP head | 14.9 / 15.1 | 294 / 290 GB | 5.1 / 5.3 s |
| tandem.cpp (defaults: store mode) | **34.3 / 35.0** | 231 / 232 GB | 2.9 / 4.1 s |
| Strata v0.2.9 exact, its own low-RAM setup and MTP settings | 30.3 / 32.0 | 492 / 418 GB | 4.3 / 4.2 s |

All cells 15 of 16 correct. Strata's draft settings are its own (not the same speculative decoding as the other two rows).

DeepSeek-V4.1-Flash IQ2_XS at 64 GB, no draft, the first 8 GSM8K questions: tandem.cpp
**10.4 / 10.2** tok/s (374 / 385 GB read, first token 13.4 / 14.4 s), Strata v0.2.9 exact 5.7 / 5.7 (746 / 708 GB, 15.0 / 13.7 s):
**1.8×**. All 8/8 correct. On the gaming PC's faster drive above the gap is smaller (1.4×).

### Older workstation: i9-10900X (10 cores), 8× DDR4-2666 (78 GB/s), RTX 4090 24 GB, PCIe 3.0 x16

| Model, setup | llama.cpp | tandem.cpp | |
|---|---|---|---|
| Qwen3.8 IQ3_S, MTP | 31.1 / 31.9 | 100.9 / 100.9 | 3.2× / 3.2× |
| gpt-oss-120b, no draft | 31.2 / 30.1 | 49.6 / 49.6 | 1.59× / 1.65× |
| gpt-oss-120b, EAGLE3 | 30.3 / 28.8 | 62.5 / 61.0 | 2.06× / 2.12× |

Drafts do not speed up llama.cpp on this host (Qwen3.8 29.8 without MTP): most of its experts run from system RAM, so verifying several tokens costs nearly as much as it saves.

### Workstation: Threadripper PRO 5955WX (16 cores), DDR4 (~80 GB/s read), RTX 6000 Ada 48 GB, PCIe 4.0 x16

| Model, setup | llama.cpp | tandem.cpp | | Strata exact |
|---|---|---|---|---|
| Qwen3.8 IQ3_S, MTP, whole card | 98.6 / 97.1 | 182.5 / 180.9 | 1.85× / 1.86× | 185.9 / 169.9 |
| Qwen3.8 IQ3_S, MTP, 12 GiB expert cache | | 131.1 / 131.9 | | 129.2 / 119.4 |
| Qwen3.8 IQ3_S, MTP, 4 GiB expert cache | | 91.3 / 89.5 | | 89.3 / 83.7 |
| gpt-oss-120b, whole card | 87.9 / 86.3 | 95.3 / 90.7 | 1.08× / 1.05× | |
| gpt-oss-120b, 24 GB budget | 47.1 / 47.3 | 70.7 / 68.5 | 1.50× / 1.45× | |
| gpt-oss-120b, EAGLE3, whole card | 88.7 / 84.4 | 136.7 / 126.8 | 1.54× / 1.50× | |
| Qwen3.6-35B-A3B (22.4 GB), fits | 173.1 / 173.1 | 179.2 / 179.2 | 1.04× / 1.04× | |
| Qwen3.6-35B-A3B, 16 GB budget | 117.8 / 117.8 | 148.6 / 148.6 | 1.26× / 1.26× | |
| Qwen3.6-35B-A3B, 12 GB budget | 97.2 / 96.5 | 136.5 / 135.4 | 1.40× / 1.40× | |
| Qwen3.6-35B-A3B, 8 GB budget | 79.8 / 80.0 | 115.0 / 114.5 | 1.44× / 1.43× | |
| GLM-4.5-Air (73 GB), whole card | 31.9 / 31.9 | 54.6 / 55.1 | 1.71× / 1.73× | |
| GLM-4.5-Air, 24 GB budget | 20.1 / 20.0 | 34.7 / 34.6 | 1.73× / 1.73× | |

The cache-size rows compare against Strata at the same expert cache; a "budget" is the GPU memory both engines may use. Strata's cache rows are its exact mode as above.

Long context: a 64k-token prompt of real text in a 72k context, two planted code words found in every cell, greedy. Prefill is the prompt's tokens over the time to its first token:

| Model, setup | prefill llama.cpp | prefill tandem.cpp | | decode llama.cpp | decode tandem.cpp | |
|---|---|---|---|---|---|---|
| Qwen3.8 IQ3_S, MTP | 600 tok/s (109 s) | 860 tok/s (76 s) | 1.44× | 88.0 | 158.4 | 1.80× |
| gpt-oss-120b, no draft | 660 tok/s (100 s) | 1150 tok/s (57 s) | 1.75× | 64.9 | 75.4 | 1.16× |
| gpt-oss-120b, EAGLE3 | 560 tok/s (117 s) | 1030 tok/s (63 s) | 1.84× | 85.0 | 125.5 | 1.48× |

On the GSM8K questions (short prompts) the time to first token is 1.6–2.7× lower with tandem.cpp in the rows we checked, except the consumer-PC DeepSeek row (22 s against 12 s, the SSD issue below).

### Server: EPYC 9534 (64 cores), DDR5 (~350 GB/s), RTX PRO 6000 Blackwell 96 GB, PCIe 5.0 x16

DeepSeek-V4.1-Flash-1017 IQ2_XS (139 GiB of experts), whole card, reasoning on:

| Setup | llama.cpp | tandem.cpp | | Strata v0.2.9 |
|---|---|---|---|---|
| no draft | 51.7 / 46.0 | 89.6 / 81.0 | 1.73× / 1.76× | 84.4 / 84.0 (6 experts, no DSpark) |
| DSpark draft (3 tokens) | 63.0 / – | 132.4 / 107.2 | 2.10× | 148.9 / – (its default: DSpark, up to 5 tokens) |

tandem.cpp caches 87 GiB of the experts here (98.7% hit rate). Five draft tokens with a 0.65 confidence cut-off, Strata's default, was slower for tandem.cpp (122.3).

### Quality

Qwen3.8 Q2_0, teacher-forced KL divergence of the next-token distribution against plain llama.cpp `f5222f25c` with the whole model on the GPU, 8-token batches:

| Build | mean KLD | same top token | PPL ratio |
|---|---|---|---|
| tandem.cpp, `LLAMA_MOE_NO_DEFAULTS=1` | 0.000000 | 100% | 1.000 |
| defaults, whole model on the GPU | 0.0091 | 96.1% | 0.999 ± 0.003 |
| defaults, 4 GiB cache + CPU path | 0.0093 | 95.5% | 1.000 ± 0.003 |

With the defaults off the patch computes exactly what llama.cpp does; the defaults change only rounding (fused kernels, kernel choice), and the cache and CPU path add ≤ 0.0002.


### AMD (ROCm), 2026-11-15

Tested on one PC: i7-8700 (6 cores), 64 GB DDR4, RX 7900 XTX 24 GB on PCIe 3.0, Ubuntu 26.04 with its ROCm 7.1 packages.
Qwen3.8-Flash-Next + MTP, greedy, the first 40 GSM8K questions, same day (2026-11-15), decode tok/s:

| Engine, quant | tok/s |
|---|---|
| tandem.cpp IQ3_S | 68.6 |
| Strata v0.2.9 IQ3_S | 69.7 |
| Strata's RDNA3 fork IQ3_S | 80.1 |
| Avalon IQ3_KS (its own quant) | 83.6 |

Stock Strata and tandem.cpp are level; on this 6-core CPU the AMD-specific engines are ahead. Most of that gap is the CPU's work on missed experts: IQ3_S is costly to
decode on a CPU, and Avalon's own quant types decode cheaply.

