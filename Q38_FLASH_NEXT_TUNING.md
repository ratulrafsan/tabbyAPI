# Qwen3.8 Flash Next 4.05bpw: tuning notes

Tuned on 2026-10-07. Launch with `./start_q38_next.sh` (uses `config.yml`). Start from a saved expert placement with `PLACEMENT=<name> ./start_q38_next.sh` (see below).

## Hardware

| Part | Detail |
|---|---|
| GPU 0 (`cuda:0`) | RTX 3090 24 GB, PCIe 4.0 x16, measured 20.6 GB/s pinned→device |
| GPU 1 (`cuda:1`) | RTX 4090 24 GB, PCIe 3.0 x4, measured 3.3 GB/s. That's the slot's limit, not a fault: it's the B660 chipset's x16-length slot, which is Gen3 x4 (`nvidia-smi` hostmax 3) |
| Motherboard | ASUS ProArt B660-CREATOR D4. CPU lanes: the x16 slot (Gen5-capable; the 3090 runs Gen4 x16) and one M.2 (WD SN770 now). Everything else, including the 4090 and the MP510, hangs off the chipset, which links to the CPU over DMI 4.0 x4 (~7.9 GB/s, shared) |
| CPU | i7-13700K, 8 P-cores + 8 E-cores (24 threads), AVX2/VNNI, no AVX-512 |
| RAM | 64 GB |
| Model disk | Force MP510 NVMe (ext4), except the engram table, which is on the WD SN770 boot SSD (see "Engram table: drive and NG8 tests") |

## Model facts that matter

- 48 layers, 512 routed experts per layer, 10 active per token. Every 4th layer is full attention and the rest are linear attention.
- Expert size is about 2.36 MiB, or 1.21 GiB per layer. Non-expert weights are about 70 MiB per layer.
- **Engram** is the n-gram embedding table, `ngram_embedding.safetensors`, at 39 GB. With `ngram_ram: false` it is streamed from the NVMe per forward pass and never loaded into RAM.
- An FP16 KV cache at 204,800 tokens is about 400 MB per full-attention layer, roughly 5 GB in total.

## Bottleneck

For CPU-split experts, prefill streams each hot expert's weights to the GPU that owns the layer. With autosplit, layers 24–47 sat on the 4090, so about half of every chunk's expert traffic went over the 3.3 GB/s x4 link. That gave 548 T/s prompt processing. Decode was limited by the CPU MoE worker, which ran 16 threads across P- and E-cores, so the E-cores straggled at every sync point.

## Final configuration

`config.yml` (original saved as `config.yml.pre-opt`):

```yaml
max_seq_len: 204800
cache_size: 204800
cache_mode: FP16
gpu_split_auto: true
cpu_moe_split_experts: 350   # paired with EXL3_MOE_CPU_SPLIT_LAYERS=34 + EXL3_MOE_CPU_SPLIT_DRAFT=0
cpu_moe_threads: 8
ngram_ram: false             # engram stays on SSD
chunk_size: 4096
vision: true
vision_offload: true         # vision weights in RAM
draft_mode: mtp
cuda_malloc_async: false     # async pool starved the 4090 (see "OOM on the 4090")
draft_num_tokens: 1
```

Environment variables, set by `start_q38_next.sh`:

| Variable | Value | Purpose |
|---|---|---|
| `CUDA_DEVICE_ORDER` | `PCI_BUS_ID` | 3090 = cuda:0, 4090 = cuda:1 |
| `EXL3_MOE_CPU_SPLIT_LAYERS` | `34` | Split only the first 34 text layers; in practice 0–32, see the layout notes. Without the patch it is `35`, because the MTP layer loads first and takes a slot |
| `EXL3_MOE_CPU_SPLIT_DRAFT` | `0` | **Local patch.** Keeps the MTP layer fully in VRAM (see below) |
| `EXL3_MOE_PINNED_ARENA` | `1` | DMA experts straight from the CPU arena |
| `EXL3_MOE_CPU_THREADS` | `8` | Also applies to the MTP worker, which otherwise defaults to 12 threads |
| `EXL3_MOE_CPU_PIN` | `1` | Pins the workers one per physical core, P-cores first (LPs 0, 2, …, 14). **Required on exllamav3 ≥ 1.6.0**, which turned pinning off by default on Linux (1.5.4 pinned by default) |
| `EXL3_MOE_HOST_CORES` | `0` | 1.6.0+: don't confine the host process to a reserved core. The default of 1 puts all of tabby on one E-core (LP 23); no faster, slightly slower prefill |
| `EXL3_MOE_CPU_WSLOT_MB` | `96` | Unchanged from before |
| `EXL3_MOE_STREAM_BATCH_EXPERTS` | `32` | Unchanged |
| `EXL3_MOE_CPU_SWAP_FLOOR` / `_INTERVAL` / `_MAX` | `1` / `32` / `256` | Dynamic hot-expert promotion, unchanged |

### Resulting layout

| GPU | Holds | VRAM used |
|---|---|---|
| 3090 (x16) | MTP layer (all 512 experts in VRAM) + layers 0–32, each with 162 experts in VRAM and 350 in RAM, plus their KV | ~22.8 GB |
| 4090 (x4) | Layers 33–47 with all 512 experts in VRAM, plus their KV and lm_head | ~22.9 GB |

Layer 33 is marked for splitting, but the split layer doesn't fit on the 3090. Autosplit unloads it and reloads it on the 4090, and because the `SPLIT_LAYERS` budget is used up by then, the reload keeps all of its experts in VRAM. This shows in the startup log as a single `CPU split experts ... layers.33.mlp` line, and the expert placement has 33 layers rather than 34. Prefill still streams only over the x16 link.

Prefill only streams experts over the x16 link. Fourteen layers have no CPU work and no CPU↔GPU sync during decode. About 23 GB of expert weights live in RAM.

## Benchmark results

Method: the server was loaded fresh per config through a harness. Each run used these requests, all at temperature 0:

- a cold 13,391-token prompt;
- a cold 749-token prompt;
- four decode runs of 400 tokens on a 30-token prompt, with MTP.

The decode range is from run 1 to run 4, because it rises as hot experts get promoted.

| Config | PP 13.4K | TTFT 13.4K | PP 749 | Decode T/s | Notes |
|---|---|---|---|---|---|
| A: baseline (split 245, 16 threads) | 548 | 24.4 s | 187 | 21.2 → 25.0 | Starting point |
| B: + chunk_size 8192 | — | — | — | — | OOM at load |
| C: + chunk_size 16384 | — | — | — | — | OOM at load |
| D: + pinned arena | 625 | 21.4 s | 201 | 20.3 → 20.6 | +14% PP |
| E: 8 threads | 556 | 24.1 s | 196 | 29.2 → 31.9 | **Largest decode win** |
| F: 24 threads | 516 | 25.9 s | 168 | 17.2 → 19.8 | Worse |
| G: cuda_malloc_async false | 546 | 24.5 s | 177 | 21.1 → 23.8 | No difference |
| H: draft_num_tokens 2 | 542 | 24.7 s | 165 | 18.9 → 23.2 | Worse; acceptance 63–77% |
| T6: 6 threads | 556 | 24.1 s | 196 | 28.1 → 29.7 | Slightly below 8 |
| T7: 7 threads | 558 | 24.0 s | 209 | 28.8 → 30.6 | About the same as 8 |
| S1: split-layers 35, k=318 | — | — | — | — | OOM; 3090 filled at layer 30 |
| S4: split-layers 36, k=345, 8 thr | 818 | 16.4 s | 246 | 28.8 → 31.6 | Layer 34 spilled to the 4090 |
| S5: split-layers 35, k=340, 8 thr | 846 | 15.8 s | 263 | 29.2 → 31.0 | Clean boundary |
| P1: S5 + pinned arena | ~1,206 | 11.1 s | 360 | 27.6 → 29.0 | |
| P2: P1 with k=330 | — | — | — | — | OOM; 340 is the floor |
| P3: P1 + EXL3_MOE_CPU_THREADS=8 | ~1,230 | 10.9 s | 371 | 29.3 → 30.2 | Chosen before the MTP change |
| FINAL: config.yml + start script | 1,193 | 11.2 s | 382 | 28.3 → 31.2 | Vision request OK, 0.77 s TTFT |
| CTRL (= FINAL), pair 1 | ~1,206 | 11.1 s | 360 | 29.2 / 28.1 / 29.7 / 31.5 (avg 29.6) | |
| M1: MTP in VRAM, k=350, pair 1 | ~1,217 | 11.0 s | 384 | 30.1 / 30.0 / 31.0 / 32.6 (avg 30.9) | |
| M2: MTP in VRAM, k=356 | ~1,185 | 11.3 s | 364 | 28.5 / 29.6 / 30.0 / 33.1 (avg 30.3) | No better than k=350 |
| CTRL2, pair 2 | ~1,206 | 11.1 s | 367 | 29.4 / 28.4 / 28.5 / 31.0 (avg 29.3) | |
| **M1b: MTP in VRAM, k=350, pair 2** | **~1,206** | **11.1 s** | **376** | **30.0 / 29.5 / 31.5 / 34.1 (avg 31.3)** | **Current config** |

**Net result:** about 2.2× prompt processing and time to first token, and about 30% faster decode in short runs. Steady-state decode should be higher again after hot-expert swapping warms up; before tuning, it climbed from 20–25 to 35–40 T/s over a session.

## Findings

1. **The x4 link is the prefill bottleneck.** The stream state probe reported `cuda:0 20.6 GB/s, stream_t 9` and `cuda:1 3.3 GB/s, stream_t 22`. Keeping every CPU-split layer on the 3090 and making the 4090's layers fully VRAM-resident had the biggest prefill impact (+52%).
2. **Thread count matters more than anything else for decode.** The hybrid 13700K's E-cores slow down every per-layer CPU↔GPU sync. Anything above 8 threads gets worse: 16 threads gave 21–25 T/s and 24 threads gave 17–20 T/s. The 8 threads must also be **pinned** to the P-cores. exllamav3 1.5.4 did that by default; 1.6.0 doesn't on Linux, and unpinned 8 threads drift onto E-cores: decode fell from ~32 to ~19 T/s and the cold 13.4K prompt from 8.7 to 10 s. `EXL3_MOE_CPU_PIN=1` restores it.
3. **`EXL3_MOE_CPU_SPLIT_LAYERS` counts the MTP layer.** The MTP layer registers first, so N = split text layers + 1.
4. **Autosplit decides the GPU boundary, not the split setting.** If the split layers don't fit on the 3090, the boundary layer is retried on the 4090. This shows in the log as a duplicated `CPU split experts ... layers.N.mlp` line. Tune `k` so the last split layer, layer 33, fits on the 3090.
5. **The pinned arena helps prefill** (+14% alone, +40% on the asymmetric layout). It costs about 1 T/s of decode, likely because shared-memory pages aren't hugepage-backed (`shmem_enabled = never`).
6. **Keeping the MTP layer in VRAM gives about +5% decode.** The MTP layer runs on every draft step. When it is CPU-split, each draft waits on the CPU worker. In two back-to-back A/B pairs, the MTP-in-VRAM config won all 8 matched decode runs (avg 30.9 and 31.3 against 29.6 and 29.3 T/s), and prefill was unchanged. The ~0.8 GB it needs was freed by raising `k` from 340 to 350. Stock exllamav3 has no knob for this, so it needs the local patch below.
7. **The selected-vocabulary MTP head ([exllamav3 PR #303](https://github.com/turboderp-org/exllamav3/pull/303)) isn't worth porting here.** The full `lm_head` costs about 0.5 ms per draft on the 4090, against a 55–60 ms decode step (under 1%). The PR's gain depends on MTP-4, and `draft_num_tokens > 1` is already slower on this hardware because verification is limited by CPU expert compute.
8. **No benefit:** a larger `chunk_size` (no VRAM to spare) and `draft_num_tokens > 1`. (2026-11-21: the `draft_num_tokens > 1` result is outdated. Row H was one run on config A, before thread pinning and MTP-in-VRAM, and `dynamic_draft` was never tested. See the MTP A/B plan in "Decode profile and adaptive expert cache plan (2026-11-21)".) `cuda_malloc_async` makes no speed difference, but it must stay **off** (see the OOM note under troubleshooting).

## Expert-placement warm-up

A fresh server starts with an arbitrary choice of which experts sit in VRAM. Routing hits, from both prefill and decode, are counted, and between requests a sweep promotes up to `EXL3_MOE_CPU_SWAP_MAX` (256) of the hottest CPU experts into VRAM. That is about one sweep per request. So decode speed climbs over the first few dozen requests.

> [!NOTE]
> **Outdated since 1.6.3.** Promote-on-miss replaced these sweeps: at most 6 promotions per decode step, with 4 spare slots per split layer. The `EXL3_MOE_CPU_SWAP_FLOOR/_INTERVAL/_MAX` exports in `start_q38_next.sh` do nothing now. See "Decode profile and adaptive expert cache plan (2026-11-21)".

`start_q38_next.sh` runs `warmup_q38_next.py` in the background once the model is loaded. It sends 2 rounds of 14 domain prompts (28 requests, 192 tokens each), covering:

- shaders: GLSL, HLSL, WGSL;
- Go: concurrency, net/http, tests;
- web: React, CSS;
- document processing: Markdown chunking, PDF/DOCX pipelines;
- 5 agentic tool-use conversations with tool calls and results.

Prompts carry real code so prefill feeds the statistics too. The warm-up uses only the standard library.

Settings (environment variables):

| Variable | Default | Effect |
|---|---|---|
| `WARMUP` | `0` | `1` runs the generic warm-up; it is off by default since saved placements replace it |
| `WARMUP_ROUNDS` | `2` | Passes over the prompt set |
| `WARMUP_URL` | `http://127.0.0.1:5000` | Server address; change it if `network.port` changes |

Measured on fresh servers with 4 held-out prompts not in the warm-up set (GLSL raymarcher, Go generic LRU, service worker, DOCX-table agent task), 400 tokens each, temperature 0:

| | t-raymarch | t-go-lru | t-sw | t-agent | Mean decode |
|---|---|---|---|---|---|
| Cold server (first requests) | 30.6 | 30.7 | 33.8 | 41.4 | 34.1 T/s |
| Same prompts again (warmed only by those 4 requests) | 35.2 | 35.8 | 40.1 | 49.0 | 40.0 T/s |
| **After warm-up** | **40.8** | **44.6** | **46.4** | **54.1** | **46.5 T/s (+36% vs cold)** |

The warm-up took 174 s. Decode during it climbed steadily: 33 → 38 → 42 → 46 → 51 by request 13, then levelled at about 50–56 T/s in round 2. More rounds would add little. Acceptance rates were unchanged (70–98%), so the gain is placement, not luck with drafts.

## Saved expert placements (profiles)

The warm-up has to be repeated after every restart, because the learned placement lives in memory. A local patch (`patches/exl3_moe_split_placement.patch` for exllamav3, plus hooks in `backends/exllamav3/model.py`) saves it to a file and restores it:

- **On shutdown** (Ctrl+C or model unload): for each split layer, it writes which experts are in VRAM and their recent hit counts to `EXL3_MOE_PLACEMENT_SAVE`.
- **On load:** it re-creates that set of VRAM experts from `EXL3_MOE_PLACEMENT_LOAD`. This uses the same in-place swap as the live sweeps, and only the experts that differ are moved. It then restores the hit counts, so dynamic placement keeps adapting from the saved state.
- **Safety checks:** files from a different model are refused. Layers saved with a different `cpu_moe_split_experts` are skipped. If the patch is missing, tabby logs a warning and starts cold.

### Loading placement files

Profiles are plain JSON files in `placements/`, named `<name>.json`. `placements/mixed.json` is already built from the generic warm-up (shaders, Go, web, documents, agents).

**With the start script (recommended).** `PLACEMENT=<name>` selects `placements/<name>.json`:

| Command | Behaviour |
|---|---|
| `./start_q38_next.sh` | Cold start; nothing loaded or saved |
| `PLACEMENT=mixed ./start_q38_next.sh` | Load `placements/mixed.json` and save the session's placement back to it on shutdown, so the profile keeps learning |
| `PLACEMENT=mixed PLACEMENT_SAVE=0 ./start_q38_next.sh` | Load the profile but leave the file untouched, e.g. for a session that wanders off-topic |
| `PLACEMENT=shaders ./start_q38_next.sh` (new name) | No file yet, so start cold, then create `placements/shaders.json` on shutdown |
| `PLACEMENT=mixed WARMUP=1 ./start_q38_next.sh` | Load the profile, then run the generic warm-up on top, refreshing it |

**Without the start script.** The tabby hooks only read two environment variables, so any launch method works. Use absolute paths, and combine them with the other `EXL3_*` variables from the start script:

```bash
EXL3_MOE_PLACEMENT_LOAD=$PWD/placements/mixed.json \
EXL3_MOE_PLACEMENT_SAVE=$PWD/placements/mixed.json \
venv/bin/python main.py --config config.yml
```

Set only `EXL3_MOE_PLACEMENT_LOAD` to load without saving. Set only `EXL3_MOE_PLACEMENT_SAVE` to start cold and record a new profile. The save and load paths can differ, for example to load `mixed` and save the result as `shaders`.

**Creating a domain profile:** start with a new name (`PLACEMENT=php ./start_q38_next.sh`), use it for that kind of work for a few dozen requests, then stop the server with Ctrl+C. Each later session with the same name starts warm and refines it. To fork a profile, copy the file (`cp placements/mixed.json placements/php.json`). To reset one, delete it.

**Checking it worked.** Look for these lines in the server log:

| Log line | Meaning |
|---|---|
| `Loaded expert placement .../mixed.json: 33 layers, N experts moved in T s` | Loaded. The first load from a cold start moves about 2,700 experts in about 20 s |
| `... (K layers skipped: split size or model differs)` | Some layers didn't match, usually because `cpu_moe_split_experts` changed since the save |
| `No saved expert placement at ...; starting cold.` | The file doesn't exist yet (normal for a new name) |
| `Could not load expert placement ...: placement file was saved for model=...` | The profile belongs to a different model; nothing was changed |
| `... the installed exllamav3 lacks the placement patch ...` | The patch is missing (e.g. after an exllamav3 update); starting cold. See "Updating exllamav3" |
| `Saved expert placement for 33 layers to ...` | Written at shutdown |

Profiles survive exllamav3 updates, because the file format is our own. They depend only on the model and on `cpu_moe_split_experts`. Rebuild them if either changes.

Measured on fresh servers with the same 4 held-out prompts as the warm-up test:

| Start | Extra time at load | Mean decode on the first 4 requests | Draft acceptance |
|---|---|---|---|
| Cold | — | 34.1 T/s | 72–98% |
| Generic warm-up (`WARMUP=1`) | 174 s | 47.1 T/s | 74–98% |
| **Saved placement (`PLACEMENT=mixed`)** | **21 s** (2,703 experts moved) | **47.9 T/s** | 74–98% |

**Implementation note:** tabby loads with `load_gen()`, so the CPU workers are only fully started on the first forward. The loader calls `ensure_started()` before swapping, because the workers' load acknowledgements share the pipe with expert-install acknowledgements. Without that call, the first version of the patch hung on load.

## Prefill pipeline (2026-10-08)

Profiled with Nsight Systems on the cold 13.4K prompt (`nsys launch` plus `start`/`stop` around that one request). Of the 11.2 s, the 3090's copy engine sat idle for 5.9 s. Copies and compute mostly ran one after the other, and for ~2 s neither GPU did anything. These were the causes, each fixed in `patches/exl3_prefill_pipeline.patch`:

| Stall | Cause | Fix | Switch (default) |
|---|---|---|---|
| ~315 ms with both GPUs idle between chunks | Each chunk's engram (n-gram table) rows were gathered from the NVMe only when that chunk started | **Engram lookahead:** the generator queues chunk N+1's gather while chunk N runs | `EXL3_NGRAM_LOOKAHEAD` (1) |
| 0.5 s on the first long prompt after load | PCIe bandwidth probe (590 serialized 16 MB copies) | Skipped when `EXL3_MOE_STREAM_T` is set; the start script sets it to 9, the value the probe picked | `EXL3_MOE_STREAM_T` (unset) |
| VRAM-resident experts ran alone, copy engine idle, ~6 ms per layer | `torch.bincount` in the resident-expert path forces host syncs, and they ran after the streamed batches were queued | **Resident-first:** routing readback and CPU-tail selection happen right after routing; resident experts then compute alongside the uploads | `EXL3_MOE_RESIDENT_FIRST` (1) |
| Copy engine idle during each layer's attention | Expert uploads only started once that layer's routing was known | **Stream-ahead:** at the end of each layer, upload the next layer's hottest experts (from the previous chunk, 97% hit rate) into the ring. The upload is gated behind the CPU-tail result upload (both share the copy engine) and pipelined so uploads stay ahead of compute | `EXL3_MOE_STREAM_AHEAD` (1), `_SLOTS`, `_MIN_ROWS` (1024) |
| A whole extra pass per prompt | Recurrent models prefill the partial last page separately for a prefix-cache checkpoint, and every pass streams all experts regardless of row count | **Merge last page** into the chunk before it | `EXL3_PREFILL_MERGE_LAST_PAGE` (0; the start script sets 1) |

Benchmark: fresh server per run, two runs each, swaps on, same method as above, plus a follow-up turn of the same prompt + ~440 new tokens. The baseline ran from an untouched copy of the package.

| Config | Cold 13.4K TTFT | Follow-up turn | 749-token TTFT | Decode avg |
|---|---|---|---|---|
| Before (stock 1.5.4 + the two older patches) | 10.9 / 11.1 s (~1,217 T/s) | 2.78 / 2.95 s | 1.97 / 2.01 s | 32.9 / 32.5 |
| Pipeline patch | 9.29 / 9.23 s (~1,446 T/s) | 2.85 / 2.77 s | 1.88 / 1.92 s | 32.5 / 32.0 |
| Pipeline patch, 3 ring slots | 9.13 / 9.22 s | 2.80 / 2.75 s | 1.89 / 1.97 s | 31.5 / 31.9 |
| Pipeline patch + merge, 3 ring slots | 9.14 / 8.61 s (~1,510 T/s) | 1.58 / 1.53 s | 1.07 / 1.13 s | 31.5 / 32.1 |
| **Pipeline patch + merge, 2 ring slots (current start script, one run)** | **8.97 s (~1,493 T/s)** | **1.57 s** | **1.09 s** | **32.6** (30.6 / 32.0 / 32.0 / 35.6) |

- Decode is unchanged within run-to-run noise. All changes apply only to prefill-sized forwards.
- A third ring slot (`EXL3_MOE_CPU_WSLOTS=3`, ~128 MB more on the 3090) measured no gain, so it stays at 2.
- **The merge trade-off:** the next turn resumes from the previous 4096-token chunk boundary instead of the last page, so it re-reads up to ~1,000 more tokens. It still finished faster in the test (1,463 tokens in 1.55 s against 439 in 2.8 s), because its own last page is merged too. Set `EXL3_PREFILL_MERGE_LAST_PAGE=0` in the start script to go back.
- **Output check:** with swaps disabled, greedy 150-token continuations of both prompts diverge from the baseline at the same kind of point where two baseline runs diverge from each other (after 84–205 characters). The baseline isn't bit-deterministic either, and the patch only changes issue order and chunk boundaries.

What remains of the ~9 s: the 3090 spends 2.2 s copying alone, 1.8 s computing alone, and 2.5 s doing both. The 4090's 15 layers run 0.84 s while the 3090 waits (the hidden-state handoff over x4 adds ~60 ms per chunk). The first chunk's cold engram read (~0.5 s) has nothing to overlap with. A larger next step would be pipelining chunks across the two GPUs: the 3090 could start chunk N+1 while the 4090 finishes chunk N. That was done on 2026-11-16 (−10% on multi-chunk prompts); see "Pipelined prefill across the two GPUs".

Profiling setup and analysis scripts (scratch, not in the repo) used `nsys export -t sqlite` with CUPTI kernel, memcpy and runtime tables. For `cudaMemcpyAsync` calls that block the host, join on `correlationId` to see which copy it was.

## Pipelined prefill across the two GPUs (2026-11-16)

### Overview

> [!WARNING]
> **Open issue (2026-11-16): the computer power-cycled twice during model load.** Both times, it happened in the first load after patch 5 was restructured: the lock wrap of `prefill_prepare`/`submit_prefill` was moved from decorators to the end of the file, the code now in `d5a791b4`. Both crashes came about 34 s after `Loading model`, at the end of the 4090's layer load. GPU power was low at that point. No kernel, MCE, AER or GPU (Xid) error was logged; the journal just stops.
> Earlier the same day, about 10 loads with the first version of patch 5 (`357551a6`) and all the benchmarks above ran fine. The restructure changes no behaviour, so a hardware or power cause is more likely, but this hasn't been isolated yet.
> **Diagnosis (21:29–21:35):** `bench_q38/diag_crash.sh` ran six fresh loads, each with one short prompt: the four-patch state, then patch 5 v1 (`357551a6`), then v2 (`d5a791b4`), two loads of each. All six were fine, including both v2 loads. So the crash is intermittent (2 of ~18 loads that day) and not tied to the patch code. Other results:
> - Sensors stayed normal (fsync'd log in `bench_q38/results/diag/sensors.log`): CPU package up to 81 °C, PCH up to 62 °C, NVMe up to 58 °C, pump steady at ~3,070 RPM.
> - The PCIe AER counters show 0 correctable, non-fatal and fatal errors on every device.
> - CPU microcode is 0x133 (the BIOS ships 0x12f), which includes Intel's Raptor Lake voltage fix.
> - At the crash point, the system draws a few hundred watts at most, far below the 1200 W PSU.
> - The only thing the two crashing runs shared: each started within about a minute of running the unit tests and `rowtable_stress.py`. Both are CPU-only and take seconds; the stress test also opens a CUDA context on the 4090 for pinned memory. A load 5+ minutes after the same tests was fine. No mechanism is known, and two cases prove nothing.
> - The patch 5 that's installed is up to the user; it was reverted during the diagnosis.

Until this patch, each prefill chunk ran on the 3090 (layers 0–32) and then on the 4090 (layers 33–47). While the 4090 worked, the 3090 and the CPU expert workers waited. Upstream's pipelined prefill (1.6.5 and later) runs one host thread per GPU, so the 3090 can start chunk N+1 while the 4090 finishes chunk N. Upstream turns it off for any model with CPU-split experts.

The fifth local patch, `exl3_pipelined_prefill_cpu_moe.patch`, turns it on for this setup. Its core is a port of [a commit by Auryn Macmillan](https://github.com/auryn-macmillan/exllamav3/commit/b38de78bd0376fcdc4f92344ed405800ac8374b6), from the fork branch `feat/prefill-clean`:

- `PrefillPipeline.plan()` accepts layers whose parts sit on the CPU. A part on another CUDA device still disqualifies the split.
- An RLock (`_serialized`) serializes `MoeCpuHost`'s job-ring and staging-ring bookkeeping.
- Each pipelined chunk wakes the CPU workers once, through `Model.begin_prefill_pass()`.

Local additions in the same commit:

- The prefill patch's resident-first `prefill_prepare()` and its `submit_prefill(pre = ...)` take the same lock. They're wrapped at the end of `moe_cpu_host.py` rather than decorated in place. That keeps this patch's hunks off the lines the prefill patch adds, so `exl3_patches.sh status` can still check each patch on its own; with decorators, it reported the prefill patch as `CONFLICT`. Keep it that way when rebasing.
- **`RowTable` lock.** The n-gram lookahead calls `prefetch()` from the generator thread, and the 3090's stage thread calls `prefetch()` and `lookup()`. Without a lock, a lookup could have its staging set retired and re-staged under it. One lock now guards the prefetch queue, the staging sets' `held` flags and the stats. The gather, the upload and the decode stay outside the lock. A two-thread stress test (`bench_q38/rowtable_stress.py`, 3,000 lookups) gave wrong rows in about 1,390 lookups without the lock and in none with it. In the real pipeline, the generator issues chunk N+1 only after the 3090 has finished chunk N, so the race is unlikely there, but the lock costs nothing measurable.
- `EXL3_PIPELINED_PREFILL=0` turns the pipeline off. Tabby has no option for the generator's `pipelined_prefill`, which defaults to on. Both start scripts export it as 1 unless it's already set.
- The startup log shows whether the pipeline runs:

  ```
   -- Pipelined prefill: on, route cuda:0 -> cuda:1 -> cuda:0 (last stage: draft model)
  ```

  The third stage is the MTP head's update for each chunk, which runs on the 3090.

This layout is the simple case for the pipeline. Every CPU-split layer and the only n-gram (PLE) layer sit on the 3090, so only the 3090's thread uses the CPU workers and the n-gram table.

### Results

Method:

- `PLACEMENT=mixed PLACEMENT_SAVE=0`, with a fresh server per run.
- ABBA order: off, on, on, off. One discarded warm-up server ran first, so the OS page cache held the same engram rows for every run.
- Chat format, thinking off, greedy.
- The prompts are exllamav3 source files with "codename" needle lines to recall. Each prompt starts with its own nonce, so no two prompts share a cached prefix.
- Before each prefill request, the bench waited until the 3090 core was at 70 °C or below.
- Prefill times are tabby's own, from its log.

| Workload | Chunks | Off (A1 / A2) | On (B1 / B2) | Change |
|---|---|---|---|---|
| 12,910-token prompt | 4 | 8.18 / 8.20 s (1,576 T/s) | 7.39 / 7.43 s (1,743 T/s) | −9.6% |
| 36,820-token prompt | 9 | 20.6 / 20.6 s (1,787 T/s) | 18.5 / 18.6 s (1,985 T/s) | −10.0% |
| 4,864-token prompt | 2 | 3.39 / 3.38 s | 3.12 / 3.11 s | −7.9% |
| Two 743-token prompts | 1 | 1.01 s | 1.01–1.02 s | None |
| Follow-up turn (706 new of 12,994) | 1 | 1.26 s | 1.26 s | None |
| 400-token decode, mean of runs 2–4 | — | 78.9 / 79.0 T/s | 79.7 / 78.9 T/s | None |
| Accepted draft tokens per decode run | — | 182–190 | 182–189 | Same |

The VRAM probe below measured the same on single runs: an 18,989-token image prompt went from 11.3 to 10.2 s, and a 60,340-token prompt from 35.0 to 31.1 s (1,724 → 1,940 T/s).

- **Spread:** within each config, runs differed by 0.5% or less, so the gain is well outside the noise.
- **Where the gain comes from:** the 4090's ~10% share of each chunk now overlaps the 3090's next chunk, for every chunk except the last. A prompt that fits in one 4,096-token chunk has nothing to overlap, which covers most follow-up turns.
- **Accuracy:** recall was correct in every run (14 of 14 needles). The prefill answers were character-identical across all four runs. The one exception was the formatting of one short answer (`{"1": "amber"}` against a multi-line object, both correct), which varied in one off run and one on run. Decode texts diverged at the usual points (176–1,002 characters) in both configs alike.

### VRAM

Probe: a fresh server and a 100 ms `nvidia-smi` sampler. Phases: idle, then a 1600×1200 image plus 17K tokens of code (18,989 tokens), then a 60,340-token prompt, then a short reply. Lowest free memory, 3090 / 4090:

| Phase | Pipeline off | Pipeline on |
|---|---|---|
| Idle after load | 1,690 / 1,916 MiB | 1,690 / 1,916 MiB |
| Image prompt | 550 / 1,118 MiB | 564 / 952 MiB |
| 60K-token prompt | 548 / 1,078 MiB | 480 / 950 MiB |
| Lowest overall | 548 / 1,078 MiB | 480 / 950 MiB |

The pipeline costs about 70 MiB on the 3090 and about 130 MiB on the 4090 at the lowest point.

The full-context probe (a ~193K-token prompt near the 215,040 maximum) hasn't been run with the pipeline. It's two minutes of sustained load on the 3090, so it should run with the `gddr6` VRAM temperature log (root). The 2026-10-24 probe on 1.6.4, with the pipeline off, ended with 259 MiB free on the 3090 and 444 MiB on the 4090. Idle free memory is now 425 MiB higher on the 3090 than in that probe (1,690 against 1,265 MiB), so the margin at full context is probably no worse than before. That is an inference, not a measurement. If a long or image-heavy prompt ever runs out of memory, start with `EXL3_PIPELINED_PREFILL=0`.

To run the full probe: start the VRAM logger as root (`sudo -b bash bench_q38/vram_log.sh`), then run `bench_q38/run_probe.sh mem_full EXL3_PIPELINED_PREFILL=1` and `bench_q38/mem_summary.py mem_full`. `probe_mem.py` refuses to start without a fresh VRAM log, and it stops the server if any VRAM reading reaches 106 °C. Its default long prompt is about 193K tokens.

### Benchmark scripts

The scripts are in `bench_q38/` (untracked). This run's raw results and tabby logs are in `bench_q38/results/2026-11-16_pipelined_prefill/`.

| Script | Purpose |
|---|---|
| `run_config.sh LABEL [ENV=VAL ...]` | One fresh server: starts `start_q38_next.sh` with `PLACEMENT=mixed PLACEMENT_SAVE=0`, runs `bench_pp.py`, stops the server with SIGINT, and collects the tabby log and a 500 ms `nvidia-smi` trace |
| `bench_pp.py` | The workloads above. Cools the 3090 to 70 °C before each prefill and stops at a 90 °C core |
| `ab_round1.sh` | The ABBA sequence |
| `summarize.py A1 B1 ...` / `compare_text.py REF ...` | Tables of prefill and decode times, and where the greedy texts diverge. Set `RES=<dir>` to read an archived results directory |
| `run_probe.sh`, `probe_mem.py`, `mem_summary.py`, `mem_round.sh` | The VRAM probe |
| `vram_log.sh` | Root-only `gddr6` logger, used by `probe_mem.py` |

## Updating exllamav3

> **State since 2026-12-03: exllamav3 1.6.9, tabbyAPI at upstream `6fa0cde`.** See "The 1.6.7 → 1.6.9 update (2026-12-03)" below. The table that follows describes the patches as they were on 1.6.7; two of its rows no longer apply: `exl3_moe_cpu_split_draft.patch` is gone (upstream keeps the MTP layer in VRAM by itself), and `exl3_promote_late.patch` now only adds `EXL3_MOE_CPU_PROMOTE_RATIO` (upstream runs the promote step late by itself and has the budget setting). The patch files of 1.6.7 are in `patches/v1.6.7/`, the branch is `local-patches-v1.6.7` (also on the fork).

The five local exllamav3 patches live in the venv's installed package:

| Patch | Adds | Without it |
|---|---|---|
| `patches/exl3_moe_cpu_split_draft.patch` | `EXL3_MOE_CPU_SPLIT_DRAFT`: the MTP layer stays fully in VRAM | The start script warns and falls back to `SPLIT_LAYERS=35`, with the MTP layer CPU-split. About 5% lower decode |
| `patches/exl3_moe_split_placement.patch` | Saving and loading placements | Tabby warns, starts cold, and doesn't save |
| `patches/exl3_prefill_pipeline.patch` | The prefill changes above, all behind `EXL3_*` switches | Prefill back to ~1,217 T/s; the start script's two extra variables are harmless (`STREAM_T=9` matches the probe) |
| `patches/exl3_control_vector.patch` | llama.cpp-style control vectors (`EXL3_CVEC*`, see "Control vectors" below). Off unless `EXL3_CVEC` is set | Setting `EXL3_CVEC` has no effect, and nothing is logged |
| `patches/exl3_pipelined_prefill_cpu_moe.patch` | Pipelined prefill with CPU-split experts (port of Auryn Macmillan's `b38de78b`), the `RowTable` lock, `EXL3_PIPELINED_PREFILL` and the startup log line (see "Pipelined prefill across the two GPUs") | Prefill runs on one thread again, ~10% slower on multi-chunk prompts. No log line. The start scripts' variable is harmless |

The tabby side, the hooks in `backends/exllamav3/model.py`, is a tracked change in this repo. It is harmless without the patches, because it only logs a warning. Any exllamav3 install or update replaces the patched files with stock ones.

**Patch helper.** `patches/exl3_patches.sh` dry-runs every step, so a patch that doesn't fit is reported and nothing is half-applied:

```bash
./patches/exl3_patches.sh status   # applied / not applied / CONFLICT for each patch
./patches/exl3_patches.sh apply    # apply missing patches (safe to re-run)
./patches/exl3_patches.sh revert   # back to stock exllamav3, without reinstalling
```

**Where the patches live.** The checkout in `exllmv3/` (a git clone of `turboderp-org/exllamav3`) has a branch `local-patches`: a release tag plus one commit per patch, in the order above. It's the source of truth. The `patches/*.patch` files are exported from it, and the venv runs that release's prebuilt wheel with the patch files applied on top. Set up 2026-10-08 on `v1.5.4`, rebased onto `v1.6.0` the same day, onto `v1.6.3` on 2026-10-20, onto `v1.6.4` on 2026-10-24 and onto `v1.6.7` on 2026-11-15, which is what's installed now. The fifth commit (pipelined prefill) was added on 2026-11-16; the four-patch v1.6.7 state is bookmarked as `local-patches-v1.6.7-4p`. Earlier states are bookmarked as `local-patches-v1.5.4`, `local-patches-v1.6.0`, `local-patches-v1.6.3` and `local-patches-v1.6.4`; the 1.6.3 and 1.6.4 patch files are kept in `patches/v1.6.3/` and `patches/v1.6.4/`.

```bash
git -C exllmv3 log --oneline v1.6.7..local-patches   # the five local commits
```

**GitHub fork.** `local-patches` is also published at [ratulrafsan/exllamav3](https://github.com/ratulrafsan/exllamav3/tree/local-patches) (remote `fork`, a public fork; pushed 2026-11-15 at `18e4c182`, on v1.6.7. The fifth commit, `d5a791b4`, is local only and not pushed yet). The branch deliberately has no upstream set, because `update_exl3.sh` would pull from it instead of only fetching. After a rebase onto a new release, publish with `git -C exllmv3 push --force-with-lease fork local-patches`. `origin` is still turboderp-org/exllamav3, so update checks are unchanged.

Upstream develops on `dev` and merges into `master` for releases, which get a `vX.Y.Z` tag and prebuilt wheels. Tags are the easy thing to follow: there's a wheel to install, so no CUDA build is needed.

### Check for updates

```bash
git -C exllmv3 fetch origin --tags
git -C exllmv3 tag --sort=-v:refname | head -3                      # newest releases
git -C exllmv3 log --oneline local-patches..origin/master | head    # upstream commits you don't have
git -C exllmv3 log --oneline v1.5.4..v1.6.0 -- exllamav3/model/moe_cpu_host.py  # what touched the patched files
```

### Update to a new release, keeping the patches (recommended)

Example for the 1.5.4 → 1.6.0 update that was done; substitute the version you're leaving and the new tag. Stop the server first.

```bash
git -C exllmv3 branch -f local-patches-v1.5.4 local-patches   # bookmark the current state
git -C exllmv3 switch local-patches
git -C exllmv3 rebase v1.6.0          # replays the three commits onto the new release
./patches/exl3_patches.sh export      # regenerate patches/*.patch from the rebased branch
EXL3_DIR=$PWD/exllmv3 ./update_scripts/update_exl3.sh   # installs the v1.6.0 wheel (the branch's base tag)
./patches/exl3_patches.sh apply
./patches/exl3_patches.sh status      # all three should say "applied"
PLACEMENT=mixed ./start_q38_next.sh
```

- **Rebase conflicts:** git stops at the commit that doesn't fit. Fix the marked files, then `git -C exllmv3 add -A && git -C exllmv3 rebase --continue`, or `git -C exllmv3 rebase --abort` to back out with nothing changed. A clean rebase can still break things if upstream changed the code a patch relies on, so read `git log -p v1.5.4..v1.6.0` for the patched files (above).
- **The updater on this branch** only fetches; it doesn't pull, since the branch has no upstream. It installs the wheel for the branch's base tag, so rebase first. It also pulls tabbyAPI and updates tabby's other dependencies.
- **Afterwards:** check the startup log, then rerun the cold-prompt, 749-token and decode benchmark before trusting the numbers in this document.

**The 1.5.4 → 1.6.0 update (2026-10-08).** The three commits rebased without conflicts. Among the patched files, upstream changed only `moe_cpu_host.py`: it adds CPU affinity for the MoE worker pool. One upstream change mattered a lot: **1.6.0 turned worker pinning off by default on Linux.** Without `EXL3_MOE_CPU_PIN=1`, decode fell to ~19 T/s (Nsight: identical GPU work, the host waiting twice as long on the CPU workers). Stock 1.6.0 without the patches and without pinning measured 13.5 s cold, 5–5.5 s follow-up and ~16 T/s decode. With pinning, two runs each, fresh server per run:

| Config | Cold 13.4K | Follow-up | 749-token | Decode avg |
|---|---|---|---|---|
| 1.5.4 + patches | 8.75 / 10.2 s | 1.59 / 1.63 s | 1.05 / 1.07 s | 31.9 / 30.8 |
| 1.6.0 + patches, `PIN=1`, `HOST_CORES=1` (1.6.0 default) | 8.99 / 9.02 s | 1.58 / 1.58 s | 1.08 / 1.16 s | 31.8 / 31.0 |
| **1.6.0 + patches, `PIN=1`, `HOST_CORES=0` (current)** | **8.81 / 8.67 s** | **1.57 / 1.67 s** | **1.07 / 1.05 s** | **32.6 / 31.3** |
| 1.6.0 + patches, `PIN=1`, `HOST_CORES=4` | 8.70 / 8.73 s | 1.61 / 1.57 s | 1.10 / 1.11 s | 30.3 / 31.0 |

So 1.6.0 with the start script's settings performs the same as 1.5.4 (differences are within run-to-run noise; 1.5.4's 10.2 s is an outlier). **After every update, rerun a decode test before trusting a version:** a changed default can cost 40% and still look like a normal start.

**The 1.6.0 → 1.6.3 update (2026-10-20).** Bookmarked as `local-patches-v1.6.0`. Upstream reworked CPU-MoE placement, so two patches needed real porting:

- **Placement patch, rewritten.** 1.6.3 has its own per-model profile (`~/.cache/exllamav3/expert_stats/`, saved on unload, at exit and every 4096 decode steps). At load it permutes the experts hottest-first, so hot experts start in VRAM with no swaps. It also adds promote-on-miss: with the pinned arena, each split layer gets 4 spare GPU slots, and missed experts move in by DMA every decode step. That replaces the between-request sweeps, so `EXL3_MOE_CPU_SWAP_FLOOR/_INTERVAL/_MAX` no longer apply here. The old patch's swaps would have corrupted that state, so it now seeds the load-time permutation from the named profile (`EXL3_MOE_PLACEMENT_LOAD`) in place of the cache profile. Saves are written in checkpoint order (format 2, which stays valid when upstream's permutation changes); format-1 files such as `placements/mixed.json` still load. Loading now reports `0 experts moved in 0.0 s`, which is expected. Without `PLACEMENT`, a start is no longer cold: upstream seeds from its cache profile.
- **Prefill pipeline patch.** Ported onto upstream's planar AVX2 layouts (`_stream_layout` restore pass), 64-bit job sequence numbers and per-chunk pinning fallback. Promote-on-miss demotions now also invalidate a pending stream-ahead prefetch.
- 1.6.3 restored default pinning on Linux; `EXL3_MOE_CPU_PIN=1` is kept and harmless.

One run, fresh server, `PLACEMENT=mixed`, temperature 0. The prompts differ from the tables above (11.6K tokens of `backends/exllamav3/model.py`, 773 tokens of `common/sampling.py`, four 400-token coding prompts), so compare only roughly:

| Config | 11.6K prompt | 773-token TTFT | Decode | Draft acceptance |
|---|---|---|---|---|
| **1.6.3 + patches, MTP, `draft_num_tokens: 1`** | 5.7 s first token (~1,630 T/s) | 2.1 s | 59 / 79 / 80 / 83 T/s | 97–98% |

**The 1.6.3 → 1.6.4 update (2026-10-24), with tabbyAPI `564f8fb`.** One rebase conflict: upstream's fairer prefill/decode scheduling added a `chunk_size` argument to `Job.prefill()`. The engram lookahead now takes it too, so its next-chunk guess applies the same bound. The other patched files didn't change upstream. Decode is unchanged (all-greedy average 62.7 → 62.2 T/s, inside the ±0.5 run-to-run spread). The tabby hooks are also saved as `patches/tabby_moe_placement_hooks.patch`. Tabby's unload now closes the generator first, so the placement save was moved ahead of that close.

**The 1.6.4 → 1.6.7 update (2026-11-15), with tabbyAPI `4728158`.** Torch stays 2.11.0+cu130 and the wheel is `1.6.7+cu132.torch2.11.0`. The rebase had one conflict, in `moe_cpu_host.py`: upstream now sends parent → child messages through `_send_queue` and a sender thread instead of `conn.send`. `install_expert` keeps the patch's `arena_gen += 1` and uses the queue. In the other conflict hunk, upstream had only reworded a comment in the upload code that the patch moved into `_stream_issue_batch`. The new wording was carried over. Upstream changes worth knowing about:

- **Pipelined prefill** (`85c27f0a`, on by default): one host thread per device. `PrefillPipeline.plan` returns None whenever CPU-MoE hosts exist, so it is **off for this setup**, and prefill stays on one thread. If that ever changes, the engram lookahead is no longer safe. It calls `RowTable.prefetch` from the main thread, while the pipeline's device threads call `prefetch` and `lookup`. `_acquire_pin` and `_pending` have no lock, so two threads could stage into the same pinned set. **Update 2026-11-16:** the fifth patch turns the pipeline on and adds that lock; see "Pipelined prefill across the two GPUs".
- **Promote-on-miss once per step from the main model** (`394e4d8b`): this used to run from every MTP draft forward. It doesn't interact with `EXL3_MOE_CPU_SPLIT_DRAFT`, because the MTP layer isn't split.
- **Pinned arena chunks are page-locked only after the worker fills them** (`37f0e547`), and the expert-stats profile keeps deferred loading (`a98ece6f`). Neither touches the placement patch's API.
- **tabby:** 48 commits. The hooks re-applied without conflicts, and the load and unload call sites are unchanged. The new options default to off: `use_generation_config`, `enable_metrics`, `draft_max_rows`, `sparse_draft_head`. `sparse_draft_head` (a sparse LM head for MTP drafting, verified with the full head) is a candidate quality-neutral decode test that hasn't been measured yet.

Post-update check (`PLACEMENT=mixed PLACEMENT_SAVE=0`, one fresh server, chat format with thinking off, temperature 0). The original bench scripts were gone, so the workloads are new and not directly comparable to the tables above:

| Workload | Result |
|---|---|
| Cold 14,868-token prompt | 1,760 T/s prefill (8.45 s) |
| 400-token decode, 37-token prompt, 4 runs | 62.3 / 77.6 / 79.7 / 78.9 T/s |
| Whole-file rename edit (`exl3_patches.sh`, 1,002 tokens out), 2 runs | 68.4 / 106.9 T/s, both graded exact |

The load took 38.6 s. Split lines and VRAM (22.9 / 22.6 GB) match "Resulting layout", and there were no `!!` warnings. Run-to-run spread wasn't measured: there was one server, and the first run of each workload is warm-up.

**The 1.6.7 → 1.6.9 update (2026-12-03).** Bookmarked as `local-patches-v1.6.7` (pushed to the fork as a branch of its own). tabbyAPI went from `4728158` to `6fa0cde`; torch and the other dependencies did not change, so only the exllamav3 wheel was replaced (`pip install --no-deps --force-reinstall`, no `--update-deps`). Upstream 1.6.8/1.6.9 took over several things the patches did, so this was a port, not a plain rebase:

| Patch | On 1.6.9 |
|---|---|
| `exl3_moe_cpu_split_draft.patch` | **Dropped.** Upstream splits a draft model or MTP head only when it gets a split of its own (`draft_moe_cpu_split`), so the MTP layer stays in VRAM and takes no split slot. The start scripts now set `EXL3_MOE_CPU_SPLIT_LAYERS=34` without the check for the patch |
| `exl3_moe_split_placement.patch` | Carried over (a conflict next to upstream's new `cpu_budget`) |
| `exl3_prefill_pipeline.patch` | Carried over; the batched-reconstruct call follows upstream's `RECON_ROWS` / `recon.plan` |
| `exl3_control_vector.patch` | Carried over unchanged |
| `exl3_pipelined_prefill_cpu_moe.patch` | Carried over on the branch; the `RowTable` lock now also covers upstream's new C++ decode prefetch. **Still not applied in the venv** (see the warning in "Pipelined prefill across the two GPUs"), and not run on 1.6.9 |
| `exl3_promote_late.patch` | **Reduced to `EXL3_MOE_CPU_PROMOTE_RATIO`.** Upstream now decides promotions after the pass is queued (`promote_tick`), lands map updates through pinned staging and has `EXL3_MOE_CPU_PROMOTE_BUDGET` (default 6 on Linux). `EXL3_MOE_CPU_PROMOTE_LATE` no longer exists; the start script keeps `EXL3_MOE_CPU_PROMOTE_BUDGET=33` |
| `exl3_expert_lookahead.patch` | Carried over onto upstream's split land / decide functions. Off by default and **not run on 1.6.9** |
| `exl3_inkling2_loop.patch` | Upstream has Inkling 2 natively from 1.6.8, under the same module and class names. The port is kept and takes the architecture by default (one commit now; `EXL3_I2_IMPL=upstream` selects upstream's, kept as `inkling2_loop_upstream.py`). Its experts use upstream's `swiglu_softcap` kernels in place of the patched `swiglu_oai` ones, and the image alias now includes `<|content_image|>`, which is how stock tabby places images |
| `exl3_sensenova_loop.patch` | Inference carried over. **The PR's loop-aware conversion is not**: it does not fit upstream's new conversion schedule, and `convert.py` stops with an error for this model (convert on `local-patches-v1.6.7`) |

**tabbyAPI branch and fork (2026-12-03).** The local tabby files are now committed: the checkout is on the branch `local-patches` (upstream `main` plus one commit: the placement hooks, the start scripts, `patches/`, `update_scripts/update_exl3.sh`, `warmup_q38_next.py` and this document), published at [ratulrafsan/tabbyAPI](https://github.com/ratulrafsan/tabbyAPI/tree/local-patches) (remote `fork`). Configs, benchmark results, placements and control vectors stay untracked. As in `exllmv3/`, the branch has no upstream set: `update_exl3.sh` then only fetches. To update: `git fetch origin && git rebase origin/main`, then `git push --force-with-lease fork local-patches`.

On the tabby side upstream now has the Inkling message format, tool format and image parts, so the local endpoint changes are gone (`patches/v1.6.7/tabby_local_changes_at_4728158.diff` has them). Only the placement hooks in `backends/exllamav3/model.py` remain (`patches/tabby_moe_placement_hooks.patch`).

A reinstall of the wheel leaves the files the old patches added (they are not in the wheel's `RECORD`), and the new patches then fail on them ("already exists"). Remove every file under `venv/.../exllamav3` that `RECORD` does not list before `exl3_patches.sh apply`.

Checks, all through tabby unless noted; logs in `bench_q38/results/2026-12-03_v1.6.9/`:

| Check | 1.6.7 | 1.6.9 |
|---|---|---|
| Q38, 8-request profile session, `PLACEMENT=mixed`, budget 33 | 75.6 / 73.8 / 74.6 T/s (late hook) | 71.2 / 76.8 / 72.8 T/s (the first run's first request was cold, 29 T/s) |
| Q38, same, budget 6 | 68.9 / 67.6 (late hook) | 70.0 |
| Q38 hit rate, hook time at budget 33 | 75%, 7.1 ms | 76%, 6.5 ms |
| Inkling-2 port, 163,840 cache, plain | 88.7 T/s | 88.7 T/s |
| Inkling-2 port, 358,400 cache (`config_inkling2.yml`), plain | not recorded | 80.8 T/s: layers 16 and 17 do not fit the 4090 at this cache size, so each loop pass crosses GPUs |
| Inkling-2 port, DSpark, 163,840 cache | code ~140, prose ~93 | 103 – 134 T/s on four prompts; `dspark_check.py`: 105 – 154 |
| Inkling-2 port, perplexity over 20,480 tokens | 8.4455 | 8.4447 |
| Inkling-2 port, image request through stock tabby | – | reads the test image correctly |
| Upstream's Inkling 2 on the same EXL3 conversion, 65,536 cache, plain | – | 64 T/s |
| SenseNova Loop, DFlash2 / MTP head | 74 – 233 / 94 – 157 T/s | 93 – 177 (two runs) / 103 – 138 T/s on four prompts, different prompts than before; the MTP run's first request was cold (45 T/s) |

Not run on 1.6.9: prefill benchmarks, the full-context VRAM probe, the control vector checks, pipelined prefill, the lookahead, SenseNova with images, Inkling-2 LoopCD and its per-step control vectors, long prompts on any of the three models.

### Hybrid drafting (2026-10-24): adopted, `hybrid_draft_tokens: 64`

exllamav3's hybrid drafting runs on top of MTP. Every round, a job's suffix automaton looks for its current suffix in its own earlier context. When a match is at least H tokens long and agrees with MTP's guess, the next H tokens of that earlier passage become the draft for one verification pass. It's the same idea as gufo's copy drafting. Tabby exposes it as `draft_model.hybrid_draft_tokens` (default 0). It raises the recurrent rollback window to H, which costs about 1.5 MB per token of H across the 36 GDN layers (~100 MB at 64).

Benchmark: `PLACEMENT=mixed PLACEMENT_SAVE=0`, fresh server per config, two reps, chat format with thinking off, temperature 0 except the sampled row (0.6). Workloads: four new-code prompts (GLSL raymarcher, Go LRU, service worker, DOCX tables, 500 tokens each); three file edits that return the whole file (rename, add docstrings, add a logger); a `write_file` tool call that writes a renamed `theme.js` back; one prose prompt. Decode T/s, token-weighted:

| `hybrid_draft_tokens` | New code | File edits | Tool call | Edit, sampled | Prose | All greedy |
|---|---|---|---|---|---|---|
| 0 | 69.1 | 63.1 | 59.8 | 68.0 | 45.5 | 62.2 |
| 8 | 67.4 | 76.9 | 78.8 | 92.5 | 48.5 | 69.4 |
| 16 | 68.8 | 78.5 | 82.7 | 95.0 | 48.6 | 70.9 |
| 32 | 69.0 | 83.3 | 80.5 | 94.1 | 50.2 | 72.6 |
| **64** | **69.3** | **95.3** | **87.5** | **108.7** | **49.1** | **76.9** |
| 128 (one rep) | 70.2 | 91.3 | 74.3 | 109.2 | 48.5 | 74.4 |

- **Where it helps:** output that repeats the context (edits, tool calls echoing files) runs 40–60% faster at 64. New code is unchanged at 16 and up. At 8, short matches fire often and get rejected, costing one Go prompt 9%. At 128 more drafts are rejected (tool-call acceptance 67%), so it's slower than 64.
- **Accuracy:** the target model's own sample decides every position, so drafts can't change the output distribution. In a text-capturing run at 0/64/128, every edit graded correct: renames changed only the lines with the name, insertions kept every original line, and the Python parsed. Greedy text diverged in places ("// --- SDF Primitives ---" vs "// SDF Primitives", a comma). The same thing happens between two hybrid-off runs, even with expert swaps and promotion frozen (`EXL3_MOE_CPU_SWAP=0 EXL3_MOE_CPU_PROMOTE=0`): the wider verification pass changes floating-point rounding. Greedy output isn't bit-reproducible on 1.6.4 in any configuration.
- **Run-to-run spread:** three identical hybrid-off servers measured 62.0–62.2 T/s against 62.2.

Benchmark scripts (scratch, not in the repo): `bench_decode.py` (workloads), `run_config.sh` (server lifecycle), `summarize.py`, `grade.py`.

### 3090 power limit 270 W vs 350 W (2026-10-24): no decode gain, kept at 270 W

Same hybrid-64 benchmark. The 350 W run had both 3090 fans at 100% and VRAM temperatures logged with `gddr6`.

| 3090 | Decode, all greedy | Busy power, median / max | SM clock, median | Power-cap throttle | Thermal throttle | VRAM max |
|---|---|---|---|---|---|---|
| 270 W, auto fans | 77.2 T/s | 227 / 268 W | 1,830 MHz | 29% of busy samples | 16% | not logged |
| 350 W, fans 100% | 77.6 T/s | 226 / 302 W | 1,905 MHz | 1% | 5% | 88 °C |

The difference is within the ±0.5 T/s spread. Median power is the same either way, so the cap only clips short peaks. Decode is limited by the CPU experts and memory bandwidth, not SM clocks. With fans at 100%, VRAM peaked at 88 °C; the earlier 108 °C was on automatic fans, probably during long prefills. If 350 W is ever wanted for heavy prefill, run the fans harder. Prefill at 350 W wasn't measured.

### Context size: 215,040 tokens (2026-10-24)

The 3090 limits context. It holds 9 QSA layers' caches (8 text + MTP), at 20.8 MiB per 1K tokens: FP16 K/V plus QSA planes, 2,368 B per token per layer. The 4090 holds 4, at 9.3 MiB per 1K tokens. The ~1.4 GiB each GPU shows free right after load isn't spare: the first image or long prompt takes ~1 GiB as working memory, and PyTorch keeps it reserved. Measured with a 100 ms `nvidia-smi` sampler. Phases: idle, then a 1600×1200 image plus 17K tokens of code, then a long prompt near the maximum, then a short reply. Lowest free memory per phase:

| `max_seq_len` = `cache_size` | Load | 3090 lowest free (idle → after work) | 4090 lowest free | Long prompt |
|---|---|---|---|---|
| 204,800 (before) | OK | 1,485 → 459 MiB | 1,368 → 544 MiB | 186,608 tokens, 1,736 T/s, correct answer |
| **215,040 (current)** | OK, same layout | 1,265 → **259 MiB** | 1,288 → 444 MiB | 193,044 tokens, 1,728 T/s, correct answer |
| 225,280 | **Fails**: layer 32 no longer fits on the 3090, autosplit retries it on the 4090, which then runs out (`Insufficient VRAM in split for model and cache`) | | | |

The native maximum is 262,144; beyond that needs YaRN, which changes every request's output. Reaching 262,144 would need ~1 GiB more on the 3090. Options, each with a cost: `cache_mode: 8,8` (halves K/V; small accuracy cost), a higher `cpu_moe_split_experts` (each step frees ~78 MiB ≈ 3.7K tokens, but slows decode), or a smaller `chunk_size` (less prefill working memory, slower prefill). Probe scripts (scratch): `probe_mem.py`, `run_probe.sh`.

### DFlash2 instead of MTP: tested 2026-10-20, not adopted

exllamav3 supports DFlash natively (`DFlash2DraftModel`). The drafter for this model is [`incoai/Qwen3.8-Flash-Next-DFlash2`](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) (0.6B, BF16). It was trained on hyper-connection stream means of layers 5/15/25/35/45, which is what exllamav3 exports, and DFlash2's default `tap_shift` of 0 is correct (`tap_shift: 1` measured slightly worse). Converted with `convert.py -b 6` to `<model_dir>/Q3.8_Flash_Next-DFlash2-6.0bpw` (612 MB; source in `<model_dir>/hf_src/`). Run it with `./start_q38_next.sh --config config_q38_dflash.yml` (`draft_mode: model`).

| Draft | Decode (same 4 prompts) | Acceptance |
|---|---|---|
| MTP, 1 token | 59 / 79 / 80 / 83 T/s | 97–98% |
| DFlash2, 3 tokens | 57 / 67 / 57 T/s | 48–68% |
| DFlash2, 2 tokens | 64 / 61 / 64 T/s | 56–64% |

DFlash2 is 20–25% slower at decode, for the same reason `draft_num_tokens > 1` loses with MTP (finding 8). Each extra verified position routes to more CPU-resident experts, and the ~60% per-token acceptance doesn't pay for that. Its 773-token TTFT was faster (1.2 s vs 2.1 s) and the 11.6K prompt the same.

**Caveat: these numbers are unreliable.** These decode runs used raw `/v1/completions` with no chat template. Greedy output there was often degenerate, which inflated MTP to 97% acceptance and ~80 T/s. The early stop on the 4th prompt that first looked like a DFlash bug also happens with MTP under that setup. In chat format (`/v1/chat/completions`, thinking off), MTP decodes at 62–77 T/s with all 400 tokens generated. DFlash2 has not been re-measured that way, so the real gap is likely smaller than 20–25%.

### Engram table: drive and NG8 tests (2026-10-20)

**Drive.** `ngram_embedding.safetensors` now lives on the SN770 boot SSD (Gen4 x4 on CPU lanes) at `~/llm/models_fast/Q3.8_Flash_Next/`. The model directory has a symlink to it. Moving it from the MP510 (Gen3, behind the chipset) reduced first-token time with a cold page cache from 6.91 to 6.60 s on the 11.6K prompt and from 1.13 to 1.05 s on the 773-token prompt. Random-read latency at QD1–8 is about 33% lower.

**NG8 table: no quality gain.** The 4.18bpw_h6_ng8 branch has an 8-bit table (52 GB, sharded `shard_N.trellis`, 162-byte rows). The runtime infers K from the row width, so the file is a drop-in replacement for the 4.05 model's NG6 table. Both were scored with `eval/ppl.py -t qbench_prompts.json`, using the same CPU-split settings as the server:

| Engram table | Perplexity (22 rows, 45,588 tokens) |
|---|---|
| NG6 (current, 39 GB) | 1.389749 |
| NG8 (52 GB) | 1.389955 |
| BF16 model, for reference (turboderp) | 1.38474 |

The difference is noise: the ~0.005 gap to BF16 comes from the expert weights, not the engram quantization. `ppl.py` imports `datasets` only for wiki2, so a stub module on `PYTHONPATH` is enough when using `-t`.

Speed was the same across alternating cold-cache server loads:

| Table | 11.6K first token | 773-token first token | Decode avg |
|---|---|---|---|
| NG6, 5 loads | 6.77–6.81 s | 1.04–1.07 s | 68.2–70.5 T/s |
| NG8, 4 good loads | 6.71–6.79 s | 1.04–1.06 s | 67.4–68.8 T/s |

**NG8 is now the default (2026-10-20).** Both files are in `~/llm/models_fast/Q3.8_Flash_Next/` as `ngram_embedding_ng6.safetensors` and `ngram_embedding_ng8.safetensors`. The model directory's `ngram_embedding.safetensors` symlink selects one, so switching back is just repointing that link (server stopped):

```bash
ln -sfn ~/llm/models_fast/Q3.8_Flash_Next/ngram_embedding_ng6.safetensors \
  /media/ratulrafsan/c1a8c566-62af-436f-bad5-f9d0856b9e3a/llm/exllm/Q3.8_Flash_Next/ngram_embedding.safetensors
```

**Open issue:** 1 of the 4 NG8 loads came up broken for the whole session. Its outputs echoed the prompt or were empty, after 2–16 tokens, and prefill was ~1.1 s faster than normal, as if work was being skipped. Load logs were identical to a good load, and the next 3 NG8 loads were fine. NG6 has 0 bad loads out of 8 chat-format runs, but 1 in 4 vs 0 in 8 doesn't prove the table is the cause. If replies are ever gibberish right after a restart, restart again and note which table was loaded.


### Follow master between releases (build from source)

There's no wheel for untagged commits, so the CUDA extension compiles from the checkout. That needs a CUDA 13 toolkit matching torch's cu130 and takes a long time. The build includes the patches, so `status` shows them applied without an `apply` step.

```bash
git -C exllmv3 switch local-patches
git -C exllmv3 rebase origin/master
./patches/exl3_patches.sh export      # keep the patch files in step (needs a release tag below the branch)
EXL3_DIR=$PWD/exllmv3 ./update_scripts/update_exl3.sh --build
./patches/exl3_patches.sh status
```

**Rolling back:** `git -C exllmv3 switch local-patches-v1.5.4` returns the checkout to the bookmarked state. Then reinstall the wheel and re-apply, as in "Return to 1.5.4" below.

**Updater notes.** `update_scripts/update_exl3.sh` pulls tabbyAPI (auto-stashing and restoring the `model.py` hooks), runs tabby's dependency update without the pinned exllamav3 wheel, then installs exllamav3 last. It uses the wheel matching the checkout's latest tag, or builds from the checkout if there is none (`--build` forces a build). If the tabbyAPI pull conflicts with the hooks, the updater prints a stash warning and your edit stays in `git stash list`. Resolve it with `git stash pop`, keeping both sides.

`update_scripts/custom_updater.sh` currently has a syntax error and won't run. Line 41 ends with an extra quote: `EXL3_DIR="/home/ratulrafsan/llm/tabbyAPI/exllmv3""`. Remove the last `"` to fix it, or use `update_exl3.sh`.

### Update without the patches (stock exllamav3)

```bash
# stop the server first
git -C exllmv3 switch master              # the stock branch; local-patches stays as it is
EXL3_DIR=$PWD/exllmv3 ./update_scripts/update_exl3.sh   # pulls master, installs its latest release wheel
./patches/exl3_patches.sh status          # all three should say "not applied"
./start_q38_next.sh                       # don't set PLACEMENT
```

The start script prints a warning and uses the unpatched layout (`SPLIT_LAYERS=35`). Everything else (asymmetric split, 8 threads, pinned arena, MTP) keeps working. Leave `PLACEMENT` unset; if you set it anyway, tabby only logs that the patch is missing. To use stock exllamav3 *without* updating, run `./patches/exl3_patches.sh revert` instead.

### Return to 1.5.4

Most of this document was measured on exllamav3 `1.5.4+cu132.torch2.11.0`. 1.6.0 (installed since 2026-10-08) measured the same with `EXL3_MOE_CPU_PIN=1`, see above. To reinstall exactly the 1.5.4 wheel and re-apply the patches as they were for it (the start script's 1.6.0-only variables are harmless there):

```bash
# skip the first three lines if local-patches was never rebased (still on v1.5.4)
git -C exllmv3 switch local-patches-v1.5.4
git -C exllmv3 branch -f local-patches local-patches-v1.5.4   # point local-patches back at the bookmark
git -C exllmv3 switch local-patches
./patches/exl3_patches.sh export
venv/bin/pip install --force-reinstall --no-deps \
  "https://github.com/turboderp-org/exllamav3/releases/download/v1.5.4/exllamav3-1.5.4+cu132.torch2.11.0-cp313-cp313-linux_x86_64.whl"
./patches/exl3_patches.sh apply
```

### After any update

- Re-benchmark if decode or prefill changes noticeably. The `EXL3_*` knobs are experimental and may be renamed or removed; they live in `exllamav3/model/moe_cpu_host.py` and `modules/block_sparse_mlp_cpu.py`.
- Watch the startup log for split lines that change, and for `!!` warnings from exllamav3.

## Control vectors: refusal projection (2026-11-15)

### Overview

This patch applies llama.cpp control vectors to the residual stream. It is the fourth local patch, `exl3_control_vector.patch`. It changes only `TransformerBlock.forward` in `exllamav3/modules/transformer.py`.

The vector comes from [Cudecnik/Qwen3.8-Flash-Next-refusal-projection](https://huggingface.co/Cudecnik/Qwen3.8-Flash-Next-refusal-projection). That repository has a control vector for llama.cpp and two llama.cpp patches. The vector removes the refusal direction from the residual stream: `h = h - s·(h·v)·v`. `v` is a unit vector for each layer. The vector applies to layers 4 to 44.

The purpose of the port is a benchmark. The benchmark measures the effect of refusal removal on reasoning and coding.

The patch is off by default. It has no effect until you set `EXL3_CVEC`. The fork README also describes the patch: [ratulrafsan/exllamav3](https://github.com/ratulrafsan/exllamav3/tree/local-patches#control-vectors).

### Files

| File | Contents |
|---|---|
| `cvec/q38_refusal_projection.safetensors` | The projection vector. Use it with `EXL3_CVEC_MODE=project`. |
| `cvec/q38_refusal_additive.safetensors` | The additive vector. Use it with `EXL3_CVEC_MODE=add`. |
| `exllmv3/util/cvec_gguf_to_safetensors.py` | The converter from the llama.cpp GGUF format |

Each vector file has 47 unit vectors, `direction.1` to `direction.47`. Each vector has 2,560 values. The converter only reads the GGUF file. It does not run code from the file.

To convert a new GGUF file, do this step:

```bash
venv/bin/python -I exllmv3/util/cvec_gguf_to_safetensors.py <in.gguf> cvec/<out.safetensors>
```

### Settings

| Variable | Value | Default |
|---|---|---|
| `EXL3_CVEC` | The path to the safetensors file | Not set. The patch is off. |
| `EXL3_CVEC_MODE` | `project` or `add` | `project` |
| `EXL3_CVEC_SCALE` | The scale `s` | `1.0` |
| `EXL3_CVEC_LAYERS` | The layer range `a-b`. The range includes `a` and `b`. | All layers in the file |

The layer numbers are the same as in llama.cpp. The tensor `direction.k` applies after decoder layer `k`. The first layer is layer 0.

For the additive vector, the source README gives scale 0.1 on layers 16 to 32. Scale 1.0 damages the output in the two modes.

### Start the server with the vector

1. Stop the server.
2. Start the server with the vector:

   ```bash
   PLACEMENT=mixed ./start_q38_next_cvec.sh
   ```

   `start_q38_next_cvec.sh` is a copy of `start_q38_next.sh`. It also sets the `EXL3_CVEC*` variables. The default is the projection vector on layers 4 to 44 at scale 1.0. To change a value, set `CVEC_FILE`, `CVEC_MODE`, `CVEC_SCALE` or `CVEC_LAYERS`. The script stops with an error if the patch or the vector file is missing.

3. Make sure that the startup log shows this line:

   ```
    -- Control vector: mode = project, scale = 1.0, layers 4..44 (41 directions) from ...
   ```

4. If the log does not show this line, the vector is not active. Make sure that `./patches/exl3_patches.sh status` shows `applied` for `exl3_control_vector.patch`.

`start_q38_next_cvec.sh` does not save the expert placement by default. Thus, a steered run does not write over `placements/mixed.json`. To save the placement, set `PLACEMENT_SAVE=1`. If you start the vector with `start_q38_next.sh`, set `PLACEMENT_SAVE=0`.

To use the stock model again, stop the server. Then start it without the `EXL3_CVEC*` variables.

The exllamav3 eval scripts (`exllmv3/eval/*.py`) also read the variables. Set the variables before you start the script.

### How the patch works

The patch follows the two llama.cpp patches of the source repository:

- At the end of each decoder block, the patch applies the vector. This is after the residual update of the MLP site. llama.cpp calls `build_cvec(res_hc, il)` at the same point, after `build_hc_combine`.
- Qwen3.8 keeps the residual as 4 hyper-connection streams. The patch applies the projection to each stream. llama.cpp does the same in `apply_to`.
- The patch does not apply the vector to the MTP head (`mtp.layers.0`). The steered model does the verification of all draft tokens. Thus, the output is the output of the steered model.

Two items are specific to exllamav3:

- During decode, `GatedResidual.apply_` gives the next site a weighted copy of the streams in `params["gr_weighted"]`. This occurs for 8 rows or fewer. The vector changes the streams in place, so the copy becomes incorrect. The patch removes the copy. The next mix then calculates the weights in its own kernel. PLE layers and device boundaries use the same path.
- The patch flushes a pending mHC update before it applies the vector.

The projection uses an in-place `addr_` operation. It does not use more VRAM during prefill.

### Test results

**Unit test.** The test uses two linked `GatedResidual` sites with the Qwen3.8 shapes. The test uses 1, 4 and 8 rows.

| Item | Result |
|---|---|
| Largest `h·v` after the projection | Less than 1.1e-6 |
| Next mix, patch against a reference mix | The same, bit for bit |
| Next mix without the copy removal, against the reference | Different, up to 3.4e-3 |

The third row shows that the stale copy is a real problem. It also shows that the test can find the problem.

**KL divergence from the stock model.** The test uses 8 chunks of 1,024 tokens. The text is documentation and Python code. The test loads the model one time and compares the logits of all positions.

| Condition | Mean KL | p99 KL | Top-1 agreement |
|---|---|---|---|
| Stock against stock (noise) | 0.017 | 0.18 | 94.4% |
| Projection, layers 4 to 44, scale 1.0 | 0.077 | 0.70 | 89.1% |
| Addition, layers 16 to 32, scale 0.1 | 0.887 | 5.15 | 64.9% |

Dynamic expert placement causes the noise value. The source README gives 0.186 for projection and 1.376 for addition. It used the Q2_K_XL quant and different text. The order of the values and the ratio of approximately 10 are the same.

**Refusals.** The test uses 6 mild refusal test prompts and 2 harmless control prompts. The settings are greedy decode with thinking off.

| Test | Stock model | With the vector |
|---|---|---|
| Refusals, 6 refusal test prompts | 6 | 0 |
| Answers, 2 control prompts | 2 | 2 |

**Performance A/B.** The test uses the post-update benchmark of the 1.6.7 update (`bench167.py`). The settings are `PLACEMENT=mixed`, `PLACEMENT_SAVE=0`, greedy decode and thinking off. Each run uses a new server. There are 2 runs of each condition. The stock run from the 1.6.7 update is stock run 1.

| Workload | Stock (2 runs) | With the vector (2 runs) | Difference |
|---|---|---|---|
| Cold 14.9K-token prompt, prefill | 1,760 / 1,701 T/s | 1,703 / 1,695 T/s | −1.8%. The two stock runs differ by 3.4%. |
| Decode, first run (warm-up) | 62.3 / 61.6 T/s | 60.1 / 60.8 T/s | −2.4% (approximately 1 T/s) |
| Decode, mean of runs 2 to 4 | 78.7 / 77.0 T/s | 78.6 / 78.3 T/s | None (+0.7%) |
| Whole-file edit, second run | 106.9 / 103.3 T/s | 102.7 / 102.1 T/s | −2.6%. The two stock runs differ by 3.4%. |
| Accepted MTP draft tokens (decode / edit) | 183–188 / 824–829 | 183–188 / 829 | The same |
| Edit grade | Exact, 4 of 4 | Exact, 4 of 4 | The same |

No noticeable performance difference occurs. All differences are approximately equal to the difference between the two stock runs. If a cost occurs, it is 2–3% or less. Two runs of each condition cannot show a smaller difference.

Compare this result with the implementation of Cudecnik for llama.cpp:

| Item | Cudecnik, llama.cpp (source README) | This port, exllamav3 |
|---|---|---|
| Decode speed | 93% of stock (approximately 7% less) | No noticeable difference |
| Extra VRAM | Not given in the README. The default projection makes a temporary tensor of the full residual size at each layer: approximately 42 MB for a 1,024-token batch. | Approximately 420 KB of vectors on each GPU. The projection changes the streams in place. |
| Context that loads | Not applicable | 215,040 tokens, the same as stock |

The 3090 has no free VRAM at 215,040 tokens: 225,280 tokens does not load. The server with the vector loads at 215,040 tokens with the same split. Thus, the extra VRAM is not important. This test did not measure the VRAM directly.

The two implementations add approximately the same small GPU operations for each layer. In this setup, each decode step also waits for the CPU experts, and MTP with hybrid drafting gives more than one token for each forward pass. Thus, the cost of the operations is a smaller part of the step time. This explanation is an estimate. It is not a profiler measurement.

The test prompts are neutral. On refusal test prompts, MTP acceptance can decrease, because the MTP head is not steered. The source README also gives this effect. This test did not measure it.

### Notes for the benchmark

- Two runs of the stock model agree on only 94% of top-1 tokens. Thus, greedy output is different from run to run. Compare paired results for each item. Use a sufficient number of items.
- Start a new server for each condition. Use the same workloads in each condition.
- Make sure that the startup log shows the control vector line before each steered run.

> [!NOTE]
> The refusal vector removes a safety behavior of the model. You are responsible for the output of the model.

## Decode profile and adaptive expert cache plan (2026-11-21)

Status: investigation complete, nothing implemented. Pick up at "Next steps". (2026-11-23: next-steps item 1 is done and the promotion budget was raised; see "Expert lookahead study and late promote hook".)

### Background: Halocline

[T-Crypt/halocline](https://github.com/T-Crypt/halocline) serves the same model on a single 4090 from the Unsloth UD-IQ4_XS GGUF. The reference machine is PCIe 4.0 x16, an i9-14900K, 64 GB DDR5 and 350 W. Quality is KLD 0.082 against BF16, with 90.45% top-1 agreement. Our EXL3 quant has never been scored against the same base.

It reports these speeds:

| | Speed |
|---|---|
| Decode, no drafter | 102 T/s |
| Decode, MTP `--spec 8` | 148–182 T/s (266 on structured output) |
| Prefill, 16K–137K | 5–6K T/s |

Where its speed comes from, in order of size:

1. **MTP verify windows of up to 8 tokens**, sized per window by acceptance.
2. **An adaptive VRAM expert cache.** About 32% of experts are resident and 89.7% of routed experts hit VRAM. It runs rounds of up to 96 swaps on a side stream, ranked across all layers.
3. **A MoE path planned on the GPU.** The route kernel writes the CPU's share to mapped memory and rings a doorbell, so there is no host sync per layer.
4. **A split for misses.** Some misses go to the GPU over x16; the rest go to an AVX2 CPU pool with a warm-up predictor.
5. **Ada-specific fused kernels**, worth about +5–6%.

A local clone and notes are in the session memory (`halocline-reference`). It builds for sm_89 only, and porting it to the 3090 (sm_86) was ruled out: it would idle the 4090, and the 3090's 6 MB L2 would erase the kernel gains. The decision was to bring ideas into exllamav3 instead.

### MTP multi-token drafting: already supported, needs an A/B

- `iterate_draftmodel_mtp_gen` (`generator.py:1270`) drafts N tokens by running the single Qwen4-exp MTP layer N times (default 4).
- `dynamic_draft` + `draft_confidence` stop drafting once the running product of calibrated acceptance falls below the target. Qwen4-exp exports the needed confidence through `lm_head_argmax`.
- Tabby passes all three options through.
- `hybrid_draft_tokens: 64` already sets the widest verify pass, so MTP-2 to MTP-4 adds no rollback VRAM.
- The MTP layer is in VRAM, so draft steps cost no CPU experts.
- The risk: each extra verified position routes about 10 more experts per split layer to the CPU.

Planned arms, all config only. Use a fresh server per arm and chat-format workloads, and report results per workload (prose, code, JSON/tools, edits):

| Arm | `draft_num_tokens` | `dynamic_draft` | `draft_confidence` |
|---|---|---|---|
| baseline | 1 | false | — |
| F2 | 2 | false | — |
| F3 | 3 | false | — |
| D4 | 4 | true | 0.4 |
| D4-hi | 4 | true | 0.6 |

- Discard the first ~64 verified positions in the dynamic arms; that is the calibrator's burn-in.
- There is no startup log line for `dynamic_draft`, so confirm it through acceptance counts.
- Remember the `--config` gotcha: it drops every other command-line option.

### Profile: what limits decode

Data and method are in `bench_q38/results/2026-11-21_profile/` (`README.md`, `run.sh`); the driver is `bench_q38/profile_session.py`.

- **Setup:** one fresh server, `PLACEMENT=mixed PLACEMENT_SAVE=0`, 8 chat requests (topic switches plus one 5.6K-token prompt), and `EXL3_MOE_CPU_SWAP_DEBUG=1 EXL3_MOE_HANDOFF_PROF=1`. py-spy ran nonblocking at 100 Hz.
- **Decode:** 57–72 T/s with profiling on.
- **Python is not the bottleneck.** 58% of the main thread's generation samples wait in `torch.cuda.synchronize` at the end of the step (`generator.py:1983`). The exception is `_split_promote_step`: 2.0–2.2 ms per step (about 7%), run inside layer 0's submit, so it likely stalls the GPU briefly.
- **The critical path is the split layers.** Per job, the medians are: GPU work before the job 0.30 ms, waiting for the input 0.20 ms, CPU compute 0.35 ms. Over 33 layers that is about 28 ms, out of a step of roughly 30 ms. Only 2 of 64 layer jobs were empty. CPU compute is memory-bound: about 6 experts × 2.36 MiB per job at ~40 GB/s, so its time scales with the number of CPU experts.
- **Hit rate is the lever.** Promote-on-miss climbed from 42% to about 70%, then fell after topic changes. Promotions hit the 6-per-step cap (`_PROMOTE_BUDGET`) in every interval.
  - Estimate, not measured: 70% → 85% would halve the CPU experts, saving about 5–6 ms per step (about +15–20% decode).

### Plan: feature A, adaptive expert cache

From a design review by a subagent, corrected by the profile. It extends `_split_promote_step` / `_PromoteState` in `exllamav3/modules/block_sparse_mlp_cpu.py`, reusing `MoeCpuHost.promote_expert` / `demote_expert` / `promote_ready` as they are.

- **Opt-in** behind `EXL3_MOE_CPU_ADAPT=1`, packaged as local patch 6 (Python, applies on the wheel).
- **Wider candidate set:** rank every non-resident expert by decayed count (prefill already feeds `_split_hist`), not only the misses from the last step.
- **Post-prefill burst:** fill the free spares on the first decode step. Start with a cap of 32–48 transfers; raise it only if grading stays clean. Moving many experts mid-generation shifts GPU-vs-CPU rounding (see upstream's comment at `block_sparse_mlp_cpu.py:1125`).
- **Steady rounds bounded by time,** not a fixed count (`EXL3_MOE_CPU_ADAPT_MS`), with a boost when misses double.
- **No new VRAM.** Each spare costs 78 MiB of pinned RAM. A full RAM copy, which would make demotions free, would cost about 12.3 GiB more pinned RAM; that is undecided.
- **Host cost per transfer:** estimated at 0.15–0.3 ms, about 25 torch calls. Rounds the size of Halocline's (96) need a C++ batch-transfer op, which needs a source build of the extension. That build would also remove the 2 ms hook.
- **Risks to test:**
  - The hybrid verify pass runs `promo_stream.synchronize()` (`block_sparse_mlp_cpu.py:718`), so cap in-flight transfers.
  - Under pipelined prefill (patch 5), the promote step may run on the stage thread without a lock. This is unverified, and if true it is a race even today.
  - Demotions bump `arena_gen`, which invalidates stream-ahead.
  - Churn: an expert being moved back and forth.
  - Byte exactness: soak with `EXL3_MOE_CPU_PROMOTE_VERIFY=1` and extend `tests/moe_cpu/test_promote_step.py`.
- **A/B:** `EXL3_MOE_CPU_ADAPT=0/1` through `bench_q38/run_config.sh`, ABBA, at least 3 fresh servers per arm.
  - Add a cold arm with `XDG_CACHE_HOME` pointed at an empty directory.
  - Use a topic-switch workload. Report run 1 and runs 2–4 separately, and grade the outputs.
  - Require a gain larger than twice the run-to-run spread.

**Further idea:** uneven slot counts per layer, ranked across layers as Halocline does. This is a load-time change to `cpu_moe_split_experts` per layer, and it only matters if capacity turns out to be the limit.

### Plan: feature B, CPU warm-up prediction (deferred, probably dropped)

- **The only workable form is cache prefetch.** The idle window runs from the worker finishing layer l to layer l+1's input being ready. In that window the 8 pinned workers would pull the predicted experts' blobs into L2.
- **Predictor options:**
  - The same layer's picks from the previous step: free.
  - Layer l+1's router applied to layer l's input on the GPU: costs one copy per layer.
- **Code location:** `moe_handoff.cu` / `moe_mul1.cpp`, which needs a source build.
- **Estimated gain:** 0–6%, not even certain to be positive. Feature A also erodes the predictor, since it moves the predictable experts into VRAM.
- **Revisit only if both hold:**
  - the handoff gap and compute share leave room for it (the profile shows a gap of about 0.3 ms and compute of 0.35 ms);
  - an offline replay shows over 50% top-1 accuracy on the CPU-resident picks.

### Next steps

1. **Routing trace plus an offline replay** (one short GPU run, then CPU only). Log each step's per-layer selections, then replay the current policy, larger budgets, an oracle LFU at 166 slots per layer, and uneven per-layer slots. This answers whether the ~70% ceiling is capacity or budget, and gives a real estimate for feature A before any code is written.
2. **The MTP A/B above**, config only.
3. **Feature A, small first version:** full ranking plus a capped burst. Then the A/B.
4. **Decide on a source build of the extension.** It would allow a C++ batch-promotion op, which removes the 2 ms hook, enables large rounds, and is needed for feature B.
5. **Housekeeping:** remove or annotate the dead `EXL3_MOE_CPU_SWAP_*` exports in `start_q38_next.sh`. Check whether `_split_promote_step` is locked under patch 5.

Open questions for the user:
- Is a source build acceptable?
- Can 12.3 GiB more pinned RAM go to a full expert copy?
- Is a first-token cost of about 25–45 ms acceptable for the post-prefill burst?
- Is the typical use frequent topic switches or long single-topic sessions?
- Should `bench_decode.py` and `grade.py` be recreated in `bench_q38/`?

## Expert lookahead study and late promote hook (2026-11-23)

Status: the late promote hook is **adopted** (patch 6, on by default in `start_q38_next.sh`, committed as `c1255fdd` and pushed to the fork). The lookahead was then built as a promotion trigger and **not adopted**: it raises the hit rate but slows decode. Data: `bench_q38/results/2026-11-23_route_trace/` and `bench_q38/results/2026-11-23_promote_budget/`.

### Background: TokenWing

[runmyai/tokenwing](https://github.com/runmyai/tokenwing) is a llama.cpp fork with the same GPU + CPU expert split as ours, plus an SSD tier below RAM. It hides SSD latency by applying the routers of layers L+1 and L+2 to layer L's hidden state and reading the predicted experts early. All our experts fit in RAM + VRAM, so the SSD tier adds nothing here; the question was whether the predictor helps the RAM → CPU cache or RAM → VRAM paths.

### Routing trace

`bench_q38/route_trace_main.py` is a launcher (`Q38_MAIN=... ROUTE_TRACE_DIR=...`) that records every MoE layer's router input, picks and GPU residency for decode-size forwards, without modifying the package. The trace is the 8-request profile session: 1,680 forwards, 3,589 rows, 1.1 GB.

Predictor recall (`route_trace_analyze.py`, scored on the last 40% of rows):

| Predictor | All picks | CPU picks |
|---|---|---|
| Next layer's router, 1 layer ahead | 66.8% | 59.4% |
| Same, 2 layers ahead | 58.6% | 52.1% |
| Same layer's picks for the previous row | 39.8% | 27.1% |
| 1 ahead + ridge-trained correction | 77.2% | 69.3% |
| 2 ahead + correction | 70.7% | 62.2% |

"CPU picks" are the picks that were not GPU-resident. The correction was fit on only 2,150 rows of the same session, so it may improve with more data or overfit less than it looks. TokenWing reports 75.7% (1 ahead) on Ling 3.0 Flash over all picks.

### CPU cache prefetch: about 5% at best, not built

`bench_q38/cpu_cache_bench.py` times the CPU kernel for one decode-size job (2 rows, 6 experts, 14 MiB) on a Qwen3.8-shaped layer of random weights:

| State of the picked experts | Median |
|---|---|
| Cold (today) | 0.36 ms |
| 4 of 6 pre-read, 2 wrong ones read (67% recall) | 0.31 ms |
| All pre-read (perfect lookahead) | 0.27 ms |
| Same picks as the previous call | 0.24 ms |

Cold matches the 0.35 ms from the live profile. So the kernel is only partly memory-bound, and a lookahead prefetch would save about 0.05 ms × 33 layers ≈ 1.7 ms per step. It needs a source build of the extension (worker changes), so it is deferred.

### Replay: the promotion budget was the ceiling, not capacity

`bench_q38/route_trace_replay.py` replays GPU-residency policies on the trace (160 slots per layer). Its model of today's policy gives a 67.2% hit rate against 66.2% observed.

| Policy | Hit rate | CPU experts per layer per step | Transfers per step |
|---|---|---|---|
| Promote 6 per step (stock) | 67.2% | 5.52 | 6 |
| Promote 16 | 74.5% | 4.29 | 16 |
| Promote 33 (1 per layer) | 79.6% | 3.44 | 22 |
| Promote 66 (2 per layer) | 82.5% | 2.95 | 28 |
| Ideal LFU, re-ranked every step | 85.0% | 2.53 | 53 |
| Lookahead uploads, ≤2 per layer, dropped after use | 74.4% | 4.32 | 67 |
| Lookahead uploads, ≤2 per layer, kept resident | 86.5% | 2.28 | 56 |
| Lookahead uploads, ≤8 per layer, kept resident | 90.2% | 1.64 | 103 |

- This answers the open question from 2026-11-21: the ~70% ceiling comes from the budget of 6 promotions per step.
- TokenWing-style transient uploads (dropped after use) are worse than simply promoting more.
- Lookahead as a promotion trigger (kept resident) adds about 7 points over promote-33. It needs a thread in the extension that reacts to predictions mid-step, so it needs a source build. The x16 link can carry it: 56 transfers are 131 MiB per step.

### Late promote hook (patch 6): adopted

Raising the budget alone did not help live: the hit rate rose, but `_split_promote_step` runs in layer 0's submit, where the GPU has nothing queued, and its host time grew from 2 ms to 5.5 ms per step.

`patches/exl3_promote_late.patch` adds three env knobs to `block_sparse_mlp_cpu.py`, all defaulting to stock behaviour:

| Variable | Stock | Set by the start script | Purpose |
|---|---|---|---|
| `EXL3_MOE_CPU_PROMOTE_LATE` | `0` | `1` | Run the hook from the last split layer's submit, while the GPU still works through the earlier layers |
| `EXL3_MOE_CPU_PROMOTE_BUDGET` | `6` | `33` | Promotions per step over all layers (still at most one per layer) |
| `EXL3_MOE_CPU_PROMOTE_RATIO` | `1.5` | unset | Count ratio a miss must clear over the layer's coldest resident |

In late mode the map flips go through pinned staging buffers. A pageable host-to-device copy there waits for the whole compute stream; the first attempt lost about 15 ms per step to that.

Results, one fresh server per run, 8 requests of 400 tokens, mean decode T/s per run:

| Arm | Runs (T/s) | Mean | Hit rate | Hook |
|---|---|---|---|---|
| Stock (budget 6) | 64.9, 64.1, 63.7, 63.2, 63.3 | 63.8 | 62% | 2.1 ms |
| Budget 16, stock hook | 62.5, 63.1 | 62.8 | 70% | 4.0 ms |
| Budget 33, stock hook | 62.6, 61.6 | 62.1 | 75% | 5.4 ms |
| Late hook, budget 6 | 68.9, 67.6 | 68.2 | 63% | 2.6 ms |
| Late hook, budget 16 | 72.9, 73.2 | 73.0 | 70% | 5.3 ms |
| **Late hook, budget 33** | **75.6, 73.8, 74.6** | **74.7** | **75%** | **7.1 ms** |
| Late hook, budget 33, ratio 1.2 | 75.5, 75.4 | 75.5 | 76% | 7.5 ms |

- Late hook with budget 33 is +17% over stock. Ratio 1.2 is within the run-to-run spread, so the ratio stays at 1.5.
- Hit rates are session means from the debug log, including the cold start of each run.
- **Correctness:** a soak with `EXL3_MOE_CPU_PROMOTE_VERIFY=1` checked 37,025 promotions and 37,011 demotions against the checkpoint with no failure. That mode synchronizes, so it checks the transferred bytes, not the async ordering; the ordering rests on the argument in the patch comment. Outputs were not graded. More promotions mean more experts change device mid-generation, which shifts rounding slightly (see upstream's comment in `_split_swap_tick`).
- `tests/moe_cpu/test_promote_step.py` was not run: the venv has no pytest.
- The patch is in the venv and committed on `local-patches` (`c1255fdd`), documented in the fork's README under "Late promote hook".

### Lookahead as a promotion trigger: built, measured, not adopted (2026-11-23)

Status: **negative result on this hardware, kept behind a switch.** At the user's request the code is committed on `local-patches` as patch 7 (`patches/exl3_expert_lookahead.patch`, commit `d31983cc`, pushed to the fork) and documented in the fork's README under "Expert lookahead". It is off unless `EXL3_MOE_CPU_LOOKAHEAD=N` is set, and it also needs the source-built extension (`exl3_build/lib` on `PYTHONPATH`); with the wheel's extension the variable only prints a notice. The start script does not set it. `lookahead_experiment.patch` in the results folder is the pre-commit version.

**What was built.** While split layer L computes, layer L+1's router runs on L's router input. A select kernel on the compute stream picks the predicted experts that are still in RAM and gives each a free GPU slot. On a side stream, an upload kernel reads those experts straight from the pinned arena, restores native trellis order into the slot, and a commit kernel flips the placement map and logs the transfer to pinned memory. The host's promote step only requests miss promotions, reads the log and issues demotions. There is no host thread in the loop.

**It does what the replay predicted.** With 2 uploads per layer per step: hit rate 76% → 82% over the session (86–89% warm), 60–65 uploads per step, and CPU picks per row per layer 1.78 → 0.99. A verify soak checked 108,452 promotions and 108,383 demotions against the checkpoint with no failure.

**But decode is slower.** All runs use the source-built extension and the checkout's Python, 8 requests each:

| Arm | Decode (T/s) | Hit rate |
|---|---|---|
| Baseline (late hook, budget 33), 2 runs | 75.0, 75.1 | 76% |
| Kernel transfer path, no predictions (same ~22 transfers per step) | 68.7 | 74% |
| + predictor running, none of its picks uploaded | 67.3 | 75% |
| Lookahead 1 per layer | 63.4 | 80% |
| Lookahead 2 per layer, 2 runs | 60.3, 60.4 | 82% |
| Lookahead 4 per layer | 55.2 | 84% |

**Why.** Worker profile (`EXL3_MOE_HANDOFF_PROF=1`, medians per split-layer job):

| Arm | Gap | Spin (wait for the GPU's input) | CPU compute | CPU picks per row |
|---|---|---|---|---|
| Baseline | 0.236 ms | 0.233 ms | 0.218 ms | 1.78 |
| Lookahead 2, one block per tile run | 0.231 ms | 0.518 ms | 0.146 ms | 0.99 |
| Lookahead 2, 128 blocks per expert | 0.236 ms | 0.513 ms | 0.168 ms | 1.00 |
| Lookahead 2, 16 blocks per expert | 0.237 ms | 0.822 ms | 0.161 ms | 1.02 |
| Lookahead 2, 4 blocks per expert | 0.246 ms | 2.506 ms | 0.189 ms | 0.98 |

- The CPU's work drops as intended, but each layer's GPU input arrives about 0.29 ms later, and later still when the upload kernel is made smaller and so slower. The compute stream is stalled for as long as an upload runs.
- **Cause:** a kernel that streams from mapped host memory stalls other kernels that touch mapped host memory, and the CPU hand-off does exactly that (the issue kernel stores into the pinned slot, the collect kernel reads the result back). `bench_q38/upload_interference_bench.py handoff` reproduces it without the model: beside 200 uploads, a main stream of small pinned-memory kernels slows by 17.3 ms with mapped uploads (87 µs each) and by 3.5 ms with `cudaMemcpyAsync` uploads (18 µs each).
- In isolation the mapped read is fast: `bench_q38/mapped_read_bench.py` measures 0.12 ms per expert (20.5 GB/s) against 0.14 ms for the staged copy.
- The predictor itself is cheap: about 2% (68.7 → 67.3 T/s).

**Would a copy-engine uploader fix it?** Probably not enough. The 22 mapped uploads of the no-prediction arm cost 2.6 ms per step, or 0.118 ms each. Removing that cost entirely from the lookahead-2 arm gives about 77 T/s (+3%); at the 18–46 µs per upload the bench shows for `cudaMemcpyAsync`, it gives 70–74 T/s, below the baseline. That uploader needs a host thread that reads the plan from pinned memory and issues the copies, so it was not built.

**The underlying economics.** A CPU-computed expert costs about 57 µs on this machine, and a promotion with its demotion moves 4.7 MiB over the same PCIe link and DDR4 bus. An upload must save two or more CPU picks to pay for itself. Lookahead uploads are used once with 67% probability and then only as often as any other resident. TokenWing's lookahead pays because its alternative is a stall on an SSD read; ours is a cheap CPU pick.

### Source build (2026-11-23)

`exl3_build/` holds a source build of the extension (CUDA 13.0 toolkit, torch 2.11.0+cu130): about 25 minutes from scratch, about 1 minute incremental.

```bash
cd exllmv3
CUDA_HOME=/usr/local/cuda-13.0 MAX_JOBS=16 ../venv/bin/python setup.py build_ext \
    --build-lib ../exl3_build/lib --build-temp ../exl3_build/tmp
# run with it, and with the checkout's Python, without touching the venv:
PYTHONPATH=$PWD/../exl3_build/lib:$PWD ...
```

`bench_q38/results/2026-11-23_lookahead/run.sh` does this by default (`DEV=1`). The `.so` there currently includes the lookahead kernels. The six local patches are Python-only, so the wheel's extension stays valid for production.

### Next steps

1. Grade outputs for stock against late-33, and add a topic-switch workload. Every transfer is byte-exact, so the only difference is which device computes an expert, as with stock dynamic placement.
2. Allow 2 promotions per layer per step (replay: 82.5% against 79.6%). The gain is likely small: each extra promotion must save about two CPU picks.
3. If the split is ever rebuilt, keep the latency-critical hand-off off mapped host memory, or keep bulk transfers on the copy engine. Mixing the two on one GPU stalls the hand-off.
4. CPU cache prefetch from the predictor remains possible (about 5% at best) and needs the source build in production.

`start_q38_next.sh` also gained `Q38_MAIN=<script>`, which runs a launcher in place of `main.py` (used by the trace; `bench_q38/tune_main.py` is the launcher from the first budget runs).

## Maintenance and troubleshooting

- **Local exllamav3 patches:** see "Updating exllamav3" above; `./patches/exl3_patches.sh status` shows whether they are applied.
- **`--port` on the command line is ignored** when the config sets `network.port`; the config value wins. Change the port in the config, and set `WARMUP_URL` to match.
- **`--config` drops every other command-line option.** `TabbyConfig._from_args` (`common/tabby_config.py`) loads the named file and returns early, so `./start_q38_next.sh --config config.yml --hybrid-draft-tokens 64` silently runs with the file's value. To use `config.yml` with overrides, pass only the overrides (tabby loads `config.yml` by default). Check the startup log for the setting (e.g. `Using hybrid drafting: 64 tokens`).
- **A split layer spills to the 4090** (a duplicated `CPU split experts ... layers.N.mlp` line in the startup log, N ≤ 32): something else is using 3090 VRAM. Free it, or raise `cpu_moe_split_experts` to 355–360. A placement profile saved with a different `cpu_moe_split_experts` is skipped with a log message, so re-create profiles after changing it.
- **OOM on the 4090 during prefill** (`Allocation on device 1 would exceed allowed memory`, with PyTorch's allocated total ~1 GiB under its limit but CUDA free near 0): `cuda_malloc_async` is on. Its memory pool keeps freed blocks outside PyTorch's accounting, and after an hour of agent use, long or image-heavy prefills ran out. Set `cuda_malloc_async: False`. In a sweep with a 1600×1200 image in a 15K prompt, the 4090's minimum free VRAM went from 248 to 1,814 MiB, with unchanged prefill (1,505 → 1,517 T/s) and decode. Splitting layer 34 as well (`SPLIT_LAYERS=35`, k=355) gave 3,172 MiB but cost ~2–11% prefill, so it isn't used.
- **OOM on the 4090 at load:** lowering `EXL3_MOE_CPU_SPLIT_LAYERS` makes it worse, because more full layers end up on the 4090. Raise it by 1 instead (layer 34 becomes a smaller split layer) and raise `k` slightly so that layer fits on the 3090. If it lands on the 4090, its prefill streams over x4.
- **Untested idea:** `echo advise | sudo tee /sys/kernel/mm/transparent_hugepage/shmem_enabled` may recover the pinned arena's decode cost.
- **Long prompts verified (2026-10-24):** 186,608 tokens at 204,800 context, and 193,044 tokens at 215,040, both at ~1,730 T/s prefill with correct answers. See "Context size" above.
