<p align="right"><strong>English</strong> | <a href="README.de.md">Deutsch</a></p>

# Plato's Key on Instruct LLMs: Root Cause of the Rank-1 Collapse, One Shared GPA Space, Multi-Hop Reasoning, and Cross-Lingual Transfer

<p align="center">
  <img src="assets/h47_gpa_shared_space.png" width="98%" alt="One Shared 1536-D GPA Space Across 5 Instruct Models (H47)" />
</p>

Independent empirical follow-up (`Nov 28 – Dec 23, 2026`; falsification series `H1`–`H57`) to Stanford Hazy Research's [Plato's Key: The Shared Geometry of Language Models](https://github.com/HazyResearch/platos-key) (Cheng, Liu, Sul, Baig, Yau, and Ré, 2026).

Tested across **7 open-weight instruct/base families / 3 architectural paradigms (`1.7B`–`14B`, Dense Transformers + `64`-Expert Sparse MoE + Pure Mamba/SSM with `0` attention layers, `BPE ↔ SentencePiece`)** using Stanford's closed-form **`PlatosKey`** Eq. (1) (semi-orthogonal Procrustes in `float64` with Frobenius RMS scale $s_{\text{rms}} = \|Y_c\|_F / \|X_c\|_F$) on both controlled downstream benchmarks (`H16`–`H56b`) and **Stanford's official `8,800`-fact Wikidata dataset** (`H57`, `HazyResearch/platos-key/data/facts.jsonl`, `seed = 42`).

---

## At a Glance: Results Mapped Directly to *Plato's Key*

| Area in *Plato's Key* | Experiment | Key Measured Result (`N = 200`, `seed = 42`) | Verdict |
| :--- | :--- | :--- | :---: |
| **Ref. `[62]` / Unprefixed `pos 0` Anchors vs. `"Fact: "` Prefix** | **`H37`, `H38`, `H41`, `H44`, `H57`** | On unprefixed fit pools containing `~4 %` `pos 0` 1-token anchors, `1–3`-neuron attention sinks (`PC1` = `95–99.99 %` variance) collapse raw Eq. (1) (`0–7.5 %`); ablating `PC1` on `pos 0` kills the live model (`98 % → 0 %`) while `pos > 0` is lossless (`97–98 %`), and either removing `pos 0` anchors (Stanford's `"Fact: "` prefix, **`H57`**: `r90 = 781–1,082`, `0` outliers across all 4 models) or **`Drop-PC1`** restores transfer (`+46` to `+80 pp`). | **Bounded + Corrected (`v10`)** |
| **One Shared Space (Sec. 4.2)** | **`H47`** | Aligning all 5 instruct models (`1.7B`–`14B`) into **one `1536-D` GPA hub** (`O(N)` maps): raw GPA **poisons even clean `Mistral`** (`-18 pp`), while **`GPA + Drop-PC1`** converges to `cos = 0.92–0.95` and beats direct pairwise bridges on **5 of 7** cross-model pairs (`75–79.5 %`, Swap up to **`84.0 %`**). | **Corroborated** |
| **4-Family Matrix, `14B` Scale & Chaining** | **`H39`, `H40`, `H42`** | Bidirectional `BPE ↔ SP` (`Qwen3 → Mistral` `75.5 %`, `SmolLM2 → Qwen3` `83.5 %`), `8×` scale (`Qwen3-14B → 1.7B` `73.0 %`, `14B → Mistral` `68.0 %`), and transitive chaining $A \to B \to C$ without running $B$ (`96.7–122.2 %` on **5/6** triples). | **Corroborated** |
| **Beyond 1-Hop Recall (p. 8)** | **`H43`, `H46`** | Causal transfer of discrete operators (`+`/`-`/`max`: `80.5–99.0 %` swap) and **true 2-hop composition** `t = OP1(x, y); result = OP2(t, z)` (`107.9–120.7 %` within-recipient retention; independent Hop-1, Hop-2, and Dual-Hop swaps with **`0.0 %`** old-answer leakage on 4/5 pairs). | **Corroborated** |
| **Non-English Prompts (p. 8)** | **`H45`** | Pure **`EN-only` fit (`0 %` German anchors)** transfers strictly non-cognate German operators (`zusammenzählen`, `abziehen`, `größte Zahl`) into English recipients (`Qwen3 → Mistral`: **`75.5 %`**, Swap **`75.5 %`**, old **`0.0 %`**). Small held-out bilingual dictionaries degrade (`3–27.5 %`). | **Corroborated** |
| **Why < 100 % & Multi-Hop Latent Channel (p. 8)** | **`H49a`, `H49b`** | Rotation-invariant parallax (`Kruskal Stress-1 = 0.098–0.212`, `Ridge` still leaves `41–45 %` nonlinear L2 error); **`55.6–75.5 %`** of remaining `H34` errors are native receiver failures (only `5.5–14.5 %` pure bridge loss). While a **10-hop linear matrix ring** survives (`89.5 % → 88.7 %` 1-NN, `86 % → 73 %` H34), passing through **real nonlinear transformer layers (`L1..L16`)** collapses analog states in 3 hops (`1-NN: 82.3 % → 21.8 %`, `H34: 60 % → 17 %`), whereas **discrete regeneration** in the GPA hub locks drift at **`0.0 pp`** (`1-NN: 88.7 %`, `H34: 48.0 %`). | **Bounded + Fix** |
| **Beyond Dense Transformers: Official Stanford `8,800`-Fact Benchmark (`Mamba` & `OLMoE`)** | **`H52`, `H57`** | Directly on **Stanford's official `8,800`-fact Wikidata benchmark (`H57`, `"Fact: "` prefix, `0` plaintext target words, `n = 300` pairs)**: **Pure Mamba/SSM (`Falcon-Mamba-7B`, `0` attention) ↔ `Mistral-7B-v0.3`** reaches **`29.3 %`** (`69.8 %` retention, Shuffled `1.0 %`, Missed-Fact recovery **`34.1 %`** vs. `11.8 %`) and in reverse **`Mistral → Mamba` `48.3–50.0 %`** (**`76.5 %` retention**, **Unseen Answers `36.7 %`**, Missed-Fact `16.2 %` vs. `4.5 %`). **`64`-Expert Sparse MoE (`OLMoE-1B-7B`) → `Mistral`** reaches **`32.3 %`** (**`77.0 %` retention**, Missed-Fact `25.0 %` vs. `10.4 %`). | **Corroborated (Official Benchmark)** |
| **Pointer vs. Payload, Convex-Hull Law, Span & Low-Rank Bus (p. 6–8)** | **`H50`, `H51`, `H53`, `H54`** | **Pointer ≠ Payload (`H50`):** Mid entity layer = pointer only (`46.4 %` stored vs. `0 %` blind); late readout (`L34→L26`) carries novel `1`-token words (`57.5 %`, Swap `52.5 %` vs. `0 %` blind) but `0 %` on 2-digit numbers. **Convex-Hull Law (`H51`):** `0 %` exact-name in-domain interpolation holds (`56–79 %`, Swap `65–72 %`); out-of-domain collapses (`3.5–5.5 %`). **Earlier Tokens (`H53`):** Full-Span beats `1`-Token by **`+31–33 pp`** (`L1+L8` hurts). **Low-Rank Bus (`H54`):** `r = 64–256` retains `91–100 %`; PCA denoising peaks at `81.0 %` (`r = 128`) & `60.0 %` 2-hop (`r = 1024`). | **Corroborated + Bounded** |
| **Abstract Behavioral Schemas & 60-Token Steering Boundary** | **`H55`, `H56`, `H56b`** | Across `4 × 2` indirect behavioral schemas (`0` keyword leaks, `EN` + zero-shot `DE`), **`H55`** shows **`97.9–100.0 %`** cross-model/cross-lingual `1-NN`, **`87.5–89.1 %`** blind `1`-token steering (baseline `12.5 %`), and **`0.980–0.997`** out-of-pattern anomaly AUROC (`Qwen3-14B` & pure SSM `Falcon-Mamba-7B`). Testing free **60-token (2-sentence)** generation in blind `Mistral-7B` (**`H56`/`H56b`**) exposes the single-vector boundary: late `L26` collapses (`0.0–4.2 %`); persistent mid-layer `L16` climbs monotonically to an optimal knee at **`α = 1.0`** (**`44.8 %`** for both donors at `99–100 %` fluency vs. `76.0 %` native ceiling), then hits a sharp **coherence cliff at `α = 1.5`** (`77.1 %` fluency; loops/word fractures), while counterfactual prompt hijacking remains weak (`15.6–25.0 %` vs. `43.8–62.5 %` old-prompt leak). | **Corroborated + Bounded** |
| **Hard Boundaries & Null Results** | **`H35`, `H40`, `H48`** | Zero-shot unseen identifiers (`0 %` overlap) fail across all methods (`4–8 %`, `H35`); narrow bottleneck `4096 → 2048 → 3072` drops to `14.5 %` (`H40`); dark-memory recovery fails when `n_train = 88 << d = 5120` (`H48`, `0/5`, confirming `n > d` requirement—and recovers at `14–34 %` once `n_train > 2,500` in `H57`). | **Falsified / Bounded** |

> **Methodological Erratum & Independent Audit Update (`v10`, Dec 23, 2026):** An independent external replication on `SmolLM2 → Qwen3` (`99` tasks) confirmed the core binding result (`val_cCos = 0.825`, `Drop-PC1 = 75/99`, Swap `62/99`, `0` old answers) and exposed four real methodological flaws in earlier `H34`–`H54` claims that are explicitly corrected here:
> 1. **Anchor duplicates in `val_cCos` (`H34`–`H47`):** Only `2,280` of the `3,488` synthetic vocabulary anchors were unique (`48 %` train/val overlap in `val_cCos`; downstream task accuracy is unaffected).
> 2. **Scope of `Drop-PC1` vs. Stanford's full preprocessing:** `H34`–`H54` used Stanford's **Eq. (1)** without Stanford's preprocessing (`"Fact: "` prefix, deduplication, `drop_outlier_rows`). Dropping the `135` unprefixed `1`-token (`pos 0`) anchors removes the collapse on `SmolLM2 → Qwen3` without `Drop-PC1` (`77/99`, Swap `67/99`), and **`H57`** confirms that under Stanford's `"Fact: "` prefix all four models (`Mistral`, `Phi-3.5`, `OLMoE`, `Falcon-Mamba`) have `r90 = 781–1,082` and `0` outliers, where raw `PlatosKey` works directly and `Drop-PC1` gives no consistent gain (`-3.3` to `+1.7 pp`).
> 3. **Lexical component in `H34`:** Because `H34` repeats variable names in plaintext in the question, raw donor Layer-0 word embeddings already reach `61–69/99` (vs. `75–77/99` from `L16`), and removing subword overlap drops accuracy to `20/99`. **`H57`** therefore directly tests **Stanford's official `8,800`-fact Wikidata benchmark**, where target answers never appear in the prompt.
> 4. **Scoped phrasing on `H52` & `H49b`:** `H52` shows `0/64` `r90 = 1` variance layers in `Falcon-Mamba-7B` under our spectral metric (not a general causal proof of a "Softmax artifact"; see `arXiv:2611.08303` for first-token attraction in Mamba under a different measure). The four Lean 4 lemmas in `proofs/PlatosKeyRegeneration.lean` are elementary metric/induction sanity checks whose strict `< Δ/2` ball condition holds for `0 %` of full `1536-D` states (`39.8–68 %` in `8-D`).

---

## The Idea in Plain Language

Imagine each language model keeps a **cloud of pins** inside its layers—one pin for each word, variable name, or operator. Two different models built their clouds independently and chop words into different pieces (different tokenizers). *Plato's Key* lifts Model A's cloud, rotates and scales it as one rigid object, and drops it into Model B.

Five concrete mechanical facts govern when that works and when it breaks:

1. **The hidden grounding wire (`H41`, `H44`):** Every tested model builds a massive 1-to-3-neuron spike on **token position `0`** early in pretraining (`L02`–`L08`). Inside the running model, that wire is a vital **attention sink**: cut it on token `0` alone and the model collapses into repetition loops (`98 % → 0 %`); cut the exact same wire on *every content token* (`pos > 0`) and nothing happens (`98 % → 97–98 %`). When even `~4 %` position-0 anchors enter a `PlatosKey` fit—or when residual spikes leak onto `pos > 0` in `Phi-3.5`/`Qwen3-1.7B`—that single axis blinds the global volume knob $s_{\text{rms}}$ and crushes the rest of the cloud into noise (`0–7.5 %`). Projecting out just `PC1` (**`Drop-PC1`**) disconnects the grounding wire while leaving all content intact.
2. **One central junction box instead of $N^2$ cables (`H47`):** Instead of building a separate cable for every pair $A \to B$, Generalized Procrustes Analysis (`GPA`) places **one `1536-D` hub** in the middle (`1` cable per model). Without `Drop-PC1`, the spikes of four models bend the shared hub and **poison even clean `Mistral`** (`-18 pp`). With `Drop-PC1`, averaging across 5 models cancels individual noise—making the hub route **more accurate than direct pairwise bridges** on 5 of 7 cross-model pairs.
3. **Not just labels, also switches and 2-step chains (`H43`, `H46`):** Injecting mapped operator vectors flips a recipient's active computation (`+` → `-` → `max`), and injecting two simultaneous switches steers a 2-step chain `OP2(OP1(x, y), z)` independently at Hop 1, Hop 2, or both.
4. **Shared drawers behind different languages (`H45`):** Multilingual donors (`Qwen3`, `Phi-3.5`) store *"zusammenzählen"* and *"addition"* in the same internal drawer—so a rigid rotation fit **purely on English** automatically carries non-cognate German commands straight into an English recipient.
5. **Where rigid geometry stops (`H35`, `H48`):** Brand-new unseen variable names (`0 %` overlap) fall between target pockets (`4–8 %`), and fitting a `5120-D` rotation on only `88` facts leaves `5,032` directions unconstrained. Linear hidden-state transfer therefore works best as a **calibrated domain-vocabulary (Data Dictionary / DDD) interface**, not an unconstrained free-text translator.

---

## Part 1 — Mechanistic Root Cause of the Rank-1 Collapse (`H41`, `H44`)

<p align="center">
  <img src="assets/h41_h44_pc1_anatomy_scale_ops.png" width="98%" alt="Pretraining PC1 Onset (H41a/H42), 14B Scale & Causal Operator Transfer (H42/H43), and Causal pos0 vs pos>0 Ablation (H44b)" />
</p>

### 1.1 Pretraining Onset & Persistence Across 8 Checkpoints (`H41a` / `H42`)

Full layer-by-layer scans (`L0..L_max`) across **8 Base, Instruct, and 14B checkpoints** show that **all four families—including `Mistral-7B`**—trigger the dynamic `r90 = 1` rank-1 spike at the **exact same single pretraining layer** in Base and Instruct variants. `Mistral-7B` only looked clean at `L16` because its spike decays after `L03/L04`, whereas `Phi-3.5`, `Qwen3`, and `SmolLM2` sustain `r90 = 1` across `67–84 %` of network depth (`results/h41_h44/`):

| Model (`d`) | Layers | `r90 = 1` Span | 1-Layer Onset Jump | `top1_var` Jump (`sv1` factor) | Final Layer |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Mistral-7B-v0.3` (Base, `4096`) | `L0..L32` | `L02..L04` (`3`) | `L01 → L02` | `20.93 % → 97.64 %` (`×19.8`) | `18.04 %` (`r90=171`) |
| `Mistral-7B-Instruct` (`4096`) | `L0..L32` | `L02..L03` (`2`) | `L01 → L02` | `20.73 % → 95.08 %` (`×14.5`) | `15.59 %` (`r90=210`) |
| `Phi-3.5-mini-instruct` (`3072`) | `L0..L32` | `L03..L29` (`27`) | `L02 → L03` | `8.23 % → 99.98 %` (`×347.4`) | `11.60 %` (`r90=225`) |
| `Qwen3-1.7B` (Base / Inst, `2048`) | `L0..L28` | `L03..L23` / `L03..L25` | `L02 → L03` | `54.5 / 60.2 % → 99.99 %` (`×97.1 / ×94.9`) | `18.8 / 20.8 %` (`r90=107/110`) |
| `SmolLM2-1.7B` (Base / Inst, `2048`) | `L0..L24` | `L08..L23` (`16`) | `L07 → L08` | `23.9 / 20.9 % → 99.96 %` (`×97.1 / ×99.6`) | `40.4 / 31.9 %` (`r90=28/62`) |
| `Qwen3-14B` (`8×` larger, `5120`) | `L0..L40` | `L07..L39` (`33`) | `L06 → L07` | `23.70 % → 99.96 %` (`×107.8`) | `20.90 %` (`r90=90`) |

In the **Top-$k$ deflation sweep (`H41b`, `N = 200`)**, held-out `val_cCos` peaks strictly at **`k = 1`** across all three pairs and drops monotonically for `k = 2, 5, 10`; downstream accuracy jumps `+60` to `+80 pp` at `k = 1`, fluctuates slightly at `k = 2..5` (`Phi-3.5 → Qwen3`: `62.5 → 71.5 → 58.5 %`; `SmolLM2 → Qwen3`: `83.5 → 77.5 → 86.0 %`; `Qwen3 → Mistral`: `75.5 → 79.0 → 77.0 %`), and degrades everywhere by `k = 10` (`44.5–59.0 %`).

### 1.2 Causal Proof of *Why* `PC1` Exists (`H44`: Position-0 Attention Sink, `N = 100`)

Extending **Reference `[62]`** (Sun et al., COLM 2024) cited on p. 3 of *Plato's Key*, `H44` shows that `PC1` is not a static mean offset removed by `z_A - μ_A`: it is a **`1–3`-neuron residual direction** persisting unrotated from onset to `L16` (`cos = 0.995–0.9999`), **`200×–7,300×` stronger on token `0`** than on content tokens. Just `~4 %` position-0 anchors (`132–149 / 3,488`) carry `94.2–96.1 %` of all `PC1` variance—and even after excluding all `pos 0` anchors, `Phi-3.5` (`92.5 %`, `r90 = 1`) and `Qwen3-1.7B` (`80.7 %`, `r90 = 17`) retain massive non-`pos0` spikes, whereas `SmolLM2` (`9.3 %`), `Mistral` (`8.1 %`), and `Qwen3-14B` (`13.3 %` in `H48` with `"Fact: "` prefix) become clean.

Ablating that single vector inside the live model produces a clean **causal double dissociation**:

| Model (`L_on` / `L16`) | `v1` Neurons (`90 %`) | `cos(v1_on, v1_16)` | Prompt `abs(h·v1)` `pos0` vs. Content | Baseline | `L_on` ablate `pos0` | `L_on` ablate `pos>0` | `L16` ablate `pos0` | `L16` ablate `pos>0` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3-1.7B`** (`L03`/`L16`) | `2` (`dim 1793`: `72.5 %`) | `0.99992` | `17,080` vs. `2.3` | **`98 %`** | **`0 %`** | **`98 %`** | **`0 %`** | **`97 %`** |
| **`Phi-3.5-mini`** (`L03`/`L16`) | `3` (`dim 525`: `51.6 %`) | `0.99519` | `3,127` vs. `9.2` | **`86 %`** | **`5 %`** | **`83 %`** | **`25 %`** | **`84 %`** |
| **`SmolLM2-1.7B`** (`L08`/`L16`) | `1` (`dim 227`: `98.4 %`) | `0.99993` | `20,125` vs. `53.1` | `42 %` | **`0 %`** | `79 %`* | **`0 %`** | `48 %`* |
| **`Mistral-7B`** (`L02`/`L16`) | `1` (`dim 2070`: `97.7 %`) | `0.41987` | `208.5` vs. `0.04` | **`85 %`** | **`20 %`** | **`84 %`** | `68 %` | **`85 %`** |

*(`*` Honest note on `SmolLM2` `pos>0` ablation: ablating `v1` on `pos>0` shifts `SmolLM2` from bare numbers to verbose sentences such as `"The result of the operation a=29, b=142 is 161."`, which triggers `match_number` operand-echo on `maximum` tasks rather than genuine arithmetic improvement. Crucially, `pos0` ablation still collapses `SmolLM2` to `0 %` at both `L08` and `L16`.)*

---

## Part 2 — One Shared 1536-D GPA Hub, 4-Family Matrix, 14B Scale & Chaining (`H39`, `H40`, `H42`, `H47`)

### 2.1 One Shared `1536-D` GPA Space for All 5 Instruct Models (`H47`, `O(N)` Maps)

Following Appendix A of *Plato's Key* (top-`1536` PCs, RMS normalization, 15 iterations of Generalized Procrustes Analysis in `float64`), all 5 models (`Mistral-7B`, `Phi-3.5-mini`, `Qwen3-1.7B`, `SmolLM2-1.7B`, `Qwen3-14B`) are aligned into **one shared consensus space $G$**. No pairwise $A \to B$ map is ever fit (`results/h47_h48/h47_gpa_shared_space.json`):

- **Consensus cosine to $G$ (`GPA + Drop-PC1`):** `Mistral 0.922`, `Phi-3.5 0.933`, `Qwen3-1.7B 0.927`, `SmolLM2 0.938`, **`Qwen3-14B 0.948`** (vs. `0.716–0.827` raw).
- **Consensus poisoning without `Drop-PC1`:** Raw GPA does not merely fail on the four `r90 = 1` models (`0.0–7.5 %`); it **poisons even clean `Mistral`** (`Mistral → G → Qwen3`: `-18.0 pp`; `Mistral → G → Mistral`: `-19.5 pp`).
- **Denoising gain with `Drop-PC1`:** Routing through the single hub $G$ beats direct pairwise bridges on **5 of 7 cross-model pairs** (`+4.0` to `+12.5 pp`), while within-model diagonals dip slightly (`-4.5` / `-9.5 pp`) as model-specific idiosyncrasies are averaged out.

| Route via One Shared Hub $G$ (`N = 200`) | `GPA Raw` (`Acc / Swap`) | **`GPA + Drop-PC1`** (`val_cCos`) | **`GPA + Drop-PC1`** (`Acc`) | Null | Swap | Direct (`H39`/`H42`) | Delta Hub vs. Direct |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Mistral-7B → G → Qwen3-1.7B`** | `61.0 %` / `53.5 %` | `0.7651` | **`79.0 %`** | `4.0 %` | **`84.0 %`** | `75.0 %` (`76.5 %`) | **`+4.0 pp`** *(Swap `+7.5 pp`)* |
| **`Phi-3.5 → G → Qwen3-1.7B`** | `4.0 %` / `9.0 %` | `0.8075` | **`75.0 %`** | **`0.5 %`** | **`67.0 %`** | `62.5 %` (`67.0 %`) | **`+12.5 pp`** |
| **`SmolLM2 → G → Qwen3-1.7B`** | `4.5 %` / `9.0 %` | `0.8198` | **`78.0 %`** | **`0.5 %`** | **`66.5 %`** | `83.5 %` (`68.0 %`) | `-5.5 pp` |
| **`Qwen3-14B → G → Qwen3-1.7B`** | `7.5 %` / `6.5 %` | `0.7994` | **`78.0 %`** | `1.0 %` | **`63.5 %`** | `73.0 %` (`67.5 %`) | **`+5.0 pp`** |
| **`Qwen3-1.7B → G → Mistral-7B`** *(`BPE→SP`)* | `0.5 %` / `0.0 %` | `0.7499` | **`79.5 %`** | `2.0 %` | `25.0 %` | `75.5 %` (`32.5 %`) | **`+4.0 pp`** |
| **`Qwen3-14B → G → Mistral-7B`** *(`14B→7B`)* | `0.0 %` / `0.0 %` | `0.7743` | **`75.0 %`** | `1.5 %` | `28.0 %` | `68.0 %` (`34.5 %`) | **`+7.0 pp`** |
| **`Phi-3.5 → G → Mistral-7B`** *(`SP→SP`)* | `1.0 %` / `0.0 %` | `0.7848` | **`66.0 %`** | `1.0 %` | `27.5 %` | `69.5 %` (`33.0 %`) | `-3.5 pp` |
| *`Qwen3 → G → Qwen3` (Within)* | `7.0 %` / `8.0 %` | `0.7667` | `59.0 %` | `1.5 %` | `59.0 %` | `63.5 %` (`56.5 %`) | `-4.5 pp` |
| *`Mistral → G → Mistral` (Within)* | `37.0 %` / `36.5 %` | `0.8001` | `56.5 %` | `1.5 %` | `30.0 %` | `66.0 %` (`31.5 %`) | `-9.5 pp` |

### 2.2 Pairwise 4-Family Matrix (`H39`), `8×` Scale (`H42`) & Transitive Chaining (`H40`)

<p align="center">
  <img src="assets/h39_h40_matrix_and_chaining.png" width="98%" alt="4-Family Retention Matrix (H39) and Transitive Chaining A->B->C (H40)" />
</p>

All pairwise JSONs live in [`results/h39_h40/`](results/h39_h40/) and [`results/h41_h44/`](results/h41_h44/) (`N = 200`, `seed = 42`, 3-variable binding with randomized numeric distractor):

| Donor → Recipient (`L16/L20 → L1`, `N = 200`) | Raw `PlatosKey` | **`+ Drop-PC1`** | **Retention** *(vs. Within)* | Null | Counterfactual Swap *(Swap Ret.)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3-1.7B → Qwen3-1.7B`** *(Within)* | `5.0 %` | **`63.5 %`** | `100.0 %` | `1.0 %` | `56.5 %` *(100 %)* |
| **`Mistral-7B → Mistral-7B`** *(Within)* | **`66.0 %`** | – | `100.0 %` | `3.5 %` | `31.5 %` *(100 %)* |
| **`Phi-3.5 → Phi-3.5`** *(Within)* | `7.5 %` | **`53.5 %`** | `100.0 %` | `3.0 %` | `16.0 %` *(100 %)* |
| **`SmolLM2 → Qwen3-1.7B`** *(BPE → BPE)* | `3.5 %` | **`83.5 %`** | **`131.5 %`** | **`0.5 %`** | **`68.0 %`** *(120.4 %)* |
| **`Mistral-7B → Qwen3-1.7B`** *(SP → BPE)* | **`75.0 %`** | – | **`118.1 %`** | `1.5 %` | **`76.5 %`** *(135.4 %)* |
| **`Qwen3-14B → Qwen3-1.7B`** *(`8×` scale, `H42`)* | `7.0 %` | **`73.0 %`** | **`115.0 %`** | **`0.5 %`** | **`67.5 %`** *(119.5 %)* |
| **`Phi-3.5 → Qwen3-1.7B`** *(SP → BPE)* | `2.0 %` | **`62.5 %`** | **`98.4 %`** | `1.0 %` | **`67.0 %`** *(118.6 %)* |
| **`Qwen3-1.7B → Mistral-7B`** *(BPE → SP)* | `0.0 %` | **`75.5 %`** | **`114.4 %`** | `5.0 %` | **`32.5 %`** *(103.2 %)* |
| **`Phi-3.5 → Mistral-7B`** *(SP → SP)* | `0.5 %` | **`69.5 %`** | **`105.3 %`** | **`0.5 %`** | **`33.0 %`** *(104.8 %)* |
| **`Qwen3-14B → Mistral-7B`** *(`14B` BPE→SP, `H42`)* | `0.0 %` | **`68.0 %`** | **`103.0 %`** | `3.0 %` | **`34.5 %`** *(109.5 %)* |
| **`Mistral-7B → Phi-3.5`** *(`Phi-3.5` tgt)* | **`39.0 %`** | – | **`72.9 %`** | `13.5 %` | **`19.0 %`** *(118.8 %)* |
| **`Qwen3-1.7B → Phi-3.5`** *(`Phi-3.5` tgt)* | – | **`27.0 %`** | **`50.5 %`** | `9.0 %` | `8.5 %` *(53.1 %)* |

**Transitive Chaining $A \to B \to C$ without running $B$ (`H40`, all 6 ordered triples):** Composing $W_{ABC} = W_{AB} W_{BC}$ analytically in `float64` preserves **`96.7–122.2 %`** of direct $A \to C$ accuracy on **5 of 6 triples** (`Phi-3.5 → Mistral → Qwen3`: `67.5 %` = `108.0 %`; `Mistral → Phi-3.5 (--mid-drop-pc1) → Qwen3`: `72.5 %`, Swap **`70.5 %`** = `+14.5 pp` over raw mid `56.0 %`; `Qwen3 → Phi-3.5 → Mistral`: `75.0 %` = `99.3 %`; `Phi-3.5 → Qwen3 → Mistral`: `67.5 %` = `97.1 %`; `Qwen3 → Mistral → Phi-3.5`: `33.0 %` = `122.2 %`), while cleanly falsifying the narrow-bottleneck path `Mistral (4096) → Qwen3 (2048) → Phi-3.5 (3072)` (`14.5 %` = `37.2 %` of direct).

---

## Part 3 — Beyond Single-Hop Factual Recall: Operators, 2-Hop Reasoning & Cross-Lingual (`H43`, `H45`, `H46`)

### 3.1 True 2-Hop Compositional Reasoning (`H46`: `t = OP1(x, y); result = OP2(t, z)`, `N = 200`)

<p align="center">
  <img src="assets/h46_multihop_reasoning.png" width="98%" alt="2-Hop Compositional Reasoning with Independent Hop-1, Hop-2, and Dual Swaps (H46)" />
</p>

Two independent operator spans (`OP1`, `OP2`) are injected simultaneously from donor $A$ into recipient $B$'s `L1` with `(x, y, z)` chosen so all 4 outcomes (original, swap Hop 1 only, swap Hop 2 only, swap both) are **pairwise distinct** (`0 %` accidental overlap; strict final-number grading; [`results/h46_multihop/`](results/h46_multihop/)):

| Donor → Recipient (`N = 200`) | Method | `val_cCos` | Native Baseline | **2-Hop Transfer** *(Ret.)* | **Swap Hop 1** *(`old`)* | **Swap Hop 2** *(`old`)* | **Swap Both** *(`old`)* |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Mistral-7B → Qwen3-1.7B`** (`SP→BPE`) | Raw `PlatosKey` | `0.7490` | `44.5 %` | **`53.5 %`** *(`120.2 %`)* | **`45.5 %`** (`9.5 %`) | **`47.5 %`** (`0.0 %`) | **`48.5 %`** (`0.0 %`) |
| **`Phi-3.5 → Qwen3-1.7B`** (`SP→BPE`) | Raw `PlatosKey` | `0.1428` | `44.5 %` | `5.0 %` *(`11.2 %`)* | `6.0 %` (`8.5 %`) | `6.0 %` (`5.0 %`) | `3.5 %` (`11.5 %`) |
| **`Phi-3.5 → Qwen3-1.7B`** (`SP→BPE`) | **`+ Drop-PC1`** | **`0.7792`** | `44.5 %` | **`53.0 %`** *(`119.1 %`)* | **`48.0 %`** (`8.0 %`) | **`45.5 %`** (`0.0 %`) | **`47.5 %`** (`0.0 %`) |
| **`SmolLM2-1.7B → Qwen3-1.7B`** (`BPE→BPE`) | **`+ Drop-PC1`** | **`0.8277`** | `44.5 %` | **`48.0 %`** *(`107.9 %`)* | **`43.0 %`** (`6.0 %`) | **`40.5 %`** (`0.5 %`) | **`43.5 %`** (`0.0 %`) |
| **`Qwen3-1.7B → Mistral-7B`** (`BPE→SP`) | **`+ Drop-PC1`** | **`0.7601`** | `29.0 %` | **`35.0 %`** *(`120.7 %`)* | **`32.5 %`** (`9.0 %`) | **`32.0 %`** (`0.5 %`) | **`31.0 %`** (`5.0 %`) |
| **`Qwen3-14B → Qwen3-1.7B`** (`14B→1.7B`) | **`+ Drop-PC1`** | **`0.7842`** | `44.5 %` | **`49.0 %`** *(`110.1 %`)* | **`46.0 %`** (`7.0 %`) | **`44.0 %`** (`0.0 %`) | **`47.5 %`** (`0.0 %`) |

*(Honest note: Under concise prompting, the frozen recipients often skip Step 1 in text-only mode (`44.5 %` / `29.0 %`); injected operator vectors more frequently elicit short `Step 1 ... Step 2 ...` outputs, yielding `> 100 %` retention relative to text-only baseline. Single-hop operator transfer (`H43`, [`results/h41_h44/`](results/h41_h44/)) reaches **`80.5–99.0 %`** counterfactual swap across all 4 families, while raw `Phi-3.5 → Qwen3` collapses to `28.5 %` → `93.5 %` with `Drop-PC1`.)*

### 3.2 Cross-Lingual Non-Cognate Transfer (`H45`: German → English, `0 %` German in Fit, `N = 200`)

<p align="center">
  <img src="assets/h45_cross_lingual_de_to_en.png" width="96%" alt="Cross-Lingual German to English Non-Cognate Operator Transfer (H45)" />
</p>

Donor $A$ reads a full German prompt containing **strictly non-cognate German operators** (`zusammenzählen` → `+`, `abziehen` → `-`, `größte Zahl` → `max`, `0 %` lexical overlap with English) and injects the mapped span into recipient $B$'s English prompt (strict final-number grading; [`results/h45_cross_lingual/`](results/h45_cross_lingual/)):

| Donor (DE) → Recipient (EN) (`N = 200`) | Donor Native `DE` | Recip. Native `EN` | **`EN-only` (`0 %` DE in Fit)** `Transfer / Swap` (`old`) | `Bilingual Held-Out` `Transfer / Swap` | `Bilingual Calibrated` `Transfer / Swap` (`old`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3-1.7B → Mistral-7B`** (`Drop-PC1`, `BPE→SP`) | **`99.0 %`** | `78.0 %` | **`75.5 %` / `75.5 %`** (`0.0 %`) | `5.5 %` / `5.5 %` | `72.5 %` / `72.5 %` (`0.5 %`) |
| **`Qwen3-14B → Mistral-7B`** (`Drop-PC1`, `14B→7B`) | **`92.5 %`** | `78.0 %` | **`68.5 %` / `65.5 %`** (`1.0 %`) | `27.5 %` / `31.5 %` | `72.5 %` / `67.5 %` (`0.5 %`) |
| **`Phi-3.5 → Qwen3-1.7B`** (`Drop-PC1`, `SP→BPE`) | `82.0 %` | `94.5 %` | **`63.0 %` / `57.5 %`** (`2.0 %`) | `3.0 %` / `5.0 %` | **`80.0 %` / `78.5 %`** (`0.0 %`) |
| **`Mistral-7B → Qwen3-1.7B`** (raw, `SP→BPE`) | `76.0 %` | `94.5 %` | `26.0 %` / `24.0 %` (`9.0 %`) | `10.5 %` / `13.0 %` | **`86.5 %` / `82.5 %`** (`0.0 %`) |
| **`SmolLM2-1.7B → Qwen3-1.7B`** (`Drop-PC1`, EN ctrl) | `52.5 %` | `94.5 %` | `16.0 %` / `12.5 %` (`16.5 %`) | `24.5 %` / `21.0 %` | **`81.0 %` / `78.5 %`** (`0.0 %`) |

- Multilingual donors (`Qwen3`, `Phi-3.5`) succeed under a **pure English-only fit** (`Qwen3 → Mistral`: `75.5 %` = `96.8 %` of Mistral's native English ceiling), whereas weaker German donors (`Mistral`, `SmolLM2`) fail `EN-only` (`26 %` / `16 %`) until calibrated with a bilingual Data Dictionary (`72.5–86.5 %`). Small held-out bilingual dictionaries (`64` pairs excluding test ops) skew the rotation and underperform `EN-only` (`3–27.5 %`).

---

## Part 4 — Why Linear Transfer Stops Short of 100 %: Nonlinear Parallax, Receiver Error Budget & Real Transformer-Loop Collapse (`H49`)

<p align="center">
  <img src="assets/h49_parallax_budget_neural_loop.png" width="98%" alt="Nonlinear Parallax (H49a), H34 Receiver Error Budget (H49a), and Real Nonlinear Transformer Loop Collapse vs. Discrete Regeneration (H49b)" />
</p>

To answer why `PlatosKey + Drop-PC1` plateaus around `63–84 %` instead of `100 %`—and whether continuous latent states can sustain multi-agent loops (*Plato's Key*, Sec. 5, p. 8)—`H49a` and `H49b` ([`results/h49_parallax_regen/`](results/h49_parallax_regen/)) measure three hard quantities strictly on held-out anchors (`3,139` train / `349` val) and `N = 200` `H34` tasks:

1. **Irreducible Nonlinear Parallax (`H49a`):** Comparing rotation-invariant pairwise Euclidean distances across all 5 models (`60,726` held-out anchor pairs after `Drop-PC1`) yields **`Kruskal Stress-1 = 0.0981–0.2120`** (`Mantel r = 0.270–0.745`, `P90` distance distortion `15.4–25.2 %`; `Phi-3.5` diverges most strongly at `0.180–0.212`). Even unconstrained linear `Ridge` reduces relative L2 error only from `0.558–0.653` (`Procrustes`) to **`0.407–0.454`**—leaving **`65–77 %`** of the residual as genuinely nonlinear geometric distortion.
2. **Receiver Error Budget (`H49a`, `N = 200`):** Comparing frozen recipients on clean native text (`Qwen3-1.7B` `134/200 = 67.0 %`, `Mistral-7B` `110/200 = 55.0 %`) against `GPA + Drop-PC1` (`147–164/200` and `126–144/200`) shows that **`55.6–75.5 %`** of all remaining analog failures already fail natively in the recipient on plain text. Pure bridge-only failures account for only **`5.5–14.5 %`** of tasks (`11–29/200`), while the bridge rescues **`+26` to `+54`** native receiver failures per pair.
3. **Linear 10-Hop Matrix Ring vs. Real Nonlinear Transformer Loop (`H49b`):**
   - **8-D Concept Subspace vs. Orthogonal Context Noise:** In the full `1536-D` GPA space, `0.0 %` of `600` real in-context task spans fall inside the naive `< Δ/2 = 0.2538` separation ball (mean error `0.556–0.705`), yet `1-NN` concept accuracy is **`90.3–96.2 %`**. Projecting onto the `8-D` span of the 9 concept prototypes reveals why: **`77.7–87.4 %`** of squared error is orthogonal context noise in the remaining `1,528` dimensions; in `8-D`, error drops to `0.202–0.339`, `< Δ/2` ball coverage jumps from `0.0 %` to **`39.8–68.0 %`**, and `1-NN` accuracy is identically preserved (`90.3 % == 90.3 %`, ..., `96.2 % == 96.2 %`).
   - **Linear 10-Hop Ring (`Mistral → Phi-3.5 → Qwen3 → SmolLM2 → Qwen3-14B → ...`):** Despite measurable 5-model ring holonomy (`||Q_loop - I||_F / sqrt(d) = 0.8718`, `val_cCos = 0.9294`), purely linear orthogonal matrix composition remains stable across 10 hops (`1-NN: 89.5 % → 88.7 %`, `Qwen3 H34: 86.0 % → 73.0 %`)—consistent with Stanford's 11-hop linear chaining.
   - **Real Nonlinear Transformer Loop (`L1..L16` at every hop):** Passing the latent state through **actual nonlinear transformer layers** collapses the analog channel in just **3 hops**, whereas discrete nearest-prototype regeneration in $G$ holds drift at **`0.0 pp`**:

| Real Nonlinear Transformer Hops (`Mistral L16` → `k× Qwen3 L1..L16`) | Analog `1-NN` *(no snap)* | **Regenerated `1-NN`** *(discrete snap)* | Analog `Qwen3 H34` *(no snap)* | **Regenerated `Qwen3 H34`** *(discrete snap)* |
| :--- | :---: | :---: | :---: | :---: |
| **`k = 1`** *(1× through `L1..L16`)* | `82.3 %` | **`86.8 %`** | `60.0 %` (`120/200`) | `48.0 %` (`96/200`) |
| **`k = 2`** *(2× through `L1..L16`)* | `55.2 %` *(`-27.1 pp`)* | **`88.7 %`** | `19.0 %` (`38/200`) *(`-41.0 pp`)* | **`48.0 %`** (`96/200`, `0.0 pp` drift) |
| **`k = 3`** *(3× through `L1..L16`)* | **`21.8 %`** *(`-60.5 pp`, near `11.1 %` chance)* | **`88.7 %`** *(`0.0 pp` drift)* | **`17.0 %`** (`34/200`) | **`48.0 %`** (`96/200`, **`0.0 pp` drift**) |

*(Honest trade-off: At `k = 1`, collapsing a multi-token variable span onto a single mean prototype costs resolution (`48.0 %` vs. `60.0 %` in the neural loop; `40.5 %` vs. `86.0 %` in the ring, while deterministic execution on snapped IDs stays flat at `70.5 %`). From **`k ≥ 2`** real nonlinear hops onward, continuous states collapse while discrete regeneration eliminates cumulative drift.)*

---

## Part 5 — Official Stanford `8,800`-Fact Check (`H57`), Architecture Independence (Pure SSM & Sparse MoE), Pointer vs. Payload, Convex-Hull Law & Low-Rank Bus (`H50`–`H54`, `H57`)

<p align="center">
  <img src="assets/h57_stanford_8800_bidirectional.png" width="98%" alt="Official Stanford 8,800-Fact Wikidata Bidirectional Transfer and Missed-Fact Recovery across Pure Mamba SSM, 64-Expert Sparse MoE, Phi-3.5 and Mistral-7B-v0.3 (H57)" />
</p>

### 5.1 Direct Validation on Stanford's Official `8,800`-Fact Wikidata Benchmark (`H57`, `HazyResearch/platos-key`)

To eliminate every confounding factor of synthetic variable-binding tasks (no plaintext target in the prompt, no anchor duplicates, Stanford's exact `"Fact: "` prefix, official `70/15/15 %` entity-disjoint split `train = 6,149 / test = 1,325`, official `grade()` and `check_fit_rows()`), we evaluated `Mistral-7B-v0.3` (exact Stanford Table 1 anchor: **`71.0 %`** recall vs. `70.8 %` in Table 1), `Phi-3.5-mini-instruct` (`58.4 %`), `OLMoE-1B-7B-Instruct` (`64` experts, `53.7 %`), and **`Falcon-Mamba-7B-Instruct` (`64` pure SSM layers, `0` Softmax attention, `67.6 %`)** bidirectionally (`results/h57_stanford_8800_official/stanford_8800_check.json`, `n = 300` held-out pairs, `seed = 42`):

- **Spectral hygiene under Stanford's `"Fact: "` prefix:** All four models exhibit `r90 = 781–1,082` (`top1_var = 3.0–6.9 %`) and **`0` flagged outlier rows** under Stanford's `check_fit_rows()`. Raw `PlatosKey` runs directly without `Drop-PC1` (confirming the `v10` erratum).
- **Bidirectional Pure SSM (`0` Attention) ↔ Frozen Transformer & `64`-Expert Sparse MoE:**

| Donor → Recipient (`L_d → L_r`) | `n_train` | Raw `PlatosKey` | `+ Drop-PC1` | Shuffled Ctrl | Within-Model | **Retention** | Unseen Answers (`0 %` train) | **Missed-Fact Recovery** *(vs. Shuffled)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Falcon-Mamba-7B (0 Attn) → Mistral-7B-v0.3`** | `2,872` | **`29.3 %`** | `26.7 %` | `1.0 %` | `42.0 %` | **`69.8 %`** | `15.2 %` (`n=79`) | **`34.1 %`** vs. `11.8 %` (**`+22.4 pp`**, `n=85`) |
| **`Mistral-7B-v0.3 → Falcon-Mamba-7B (0 Attn)`** | `2,872` | **`48.3 %`** | **`50.0 %`** | `1.0 %` | `65.3 %` | **`76.5 %`** | **`36.7 %`** (`n=79`) | **`16.2 %`** vs. `4.5 %` (**`+11.7 pp`**, `n=111`) |
| **`OLMoE-1B-7B (64 Exp.) → Mistral-7B-v0.3`** | `2,503` | **`32.3 %`** | `29.3 %` | `1.7 %` | `42.0 %` | **`77.0 %`** | `16.7 %` (`n=84`) | **`25.0 %`** vs. `10.4 %` (**`+14.6 pp`**, `n=48`) |
| **`Mistral-7B-v0.3 → OLMoE-1B-7B (64 Exp.)`** | `2,503` | `29.3 %` | **`30.0 %`** | `0.7 %` | `62.7 %` | `47.9 %` | `17.9 %` (`n=84`) | `13.9 %` vs. `6.8 %` (`+7.1 pp`, `n=280`) |
| **`Phi-3.5-mini → Mistral-7B-v0.3`** | `2,632` | **`29.0 %`** | `25.7 %` | `0.7 %` | `42.0 %` | **`69.0 %`** | `14.5 %` (`n=76`) | `20.8 %` vs. `13.2 %` (`+7.5 pp`, `n=53`) |
| **`Mistral-7B-v0.3 → Phi-3.5-mini`** | `2,632` | **`36.3 %`** | **`36.3 %`** | `0.7 %` | `55.0 %` | **`66.1 %`** | **`22.4 %`** (`n=76`) | **`18.0 %`** vs. `2.4 %` (**`+15.5 pp`**, `n=206`) |

### 5.2 Controlled Mechanism Probes (`H50`–`H54`)

<p align="center">
  <img src="assets/h50_h54_architecture_and_boundaries.png" width="98%" alt="Architecture Independence (H52), Pointer vs. Payload (H50), Convex-Hull Law & Earlier-Tokens Test (H51/H53), and Low-Rank Data vs. Control Bus (H54)" />
</p>

All raw JSONs for these five targeted tests of *Plato's Key*'s remaining assumptions (pp. 5–8) live in [`results/h50_h54_arch_boundaries/`](results/h50_h54_arch_boundaries/):

1. **Unprefixed Spectral & Cross-Architecture Probe (`H52`, `N = 200`):**
   - **Pure State-Space Model (`tiiuae/falcon-mamba-7b-instruct`, `64` pure Mamba SSM layers, `0` Softmax attention layers):** Exhibits **`0 / 64` layers with `r90 = 1`** (`L32 top1_var = 12.38 %`, `r90 = 72`; note that `arXiv:2611.08303` reports first-token attraction in Mamba under a different dynamical measure). Because no `r90 = 1` variance spike appears on our unprefixed anchor set, **raw Eq. (1) works immediately** (`Falcon-Mamba-7B L32 → Qwen3-1.7B L1`: **`75.5 %`** raw / **`82.5 %`** `+Drop-PC1`, Null `1.0 %`, Swap **`71.5 %`**; `→ Mistral-7B`: **`71.5 %`** raw / `70.0 %` `+Drop-PC1`, Null `1.5 %`).
   - **`64`-Expert Sparse MoE (`allenai/OLMoE-1B-7B-0125-Instruct`, `16` layers, Softmax attention):** Exhibits **`13 / 16` layers with `r90 = 1`** on unprefixed anchors (`L03..L15`, `L04 max = 99.91 %`), collapses raw (`5.5 %` / `0.0 %`), and jumps **`+69.0` / `+61.5 pp`** with `Drop-PC1` (`→ Qwen3-1.7B`: **`74.5 %`**, Swap `60.5 %`; `→ Mistral-7B`: **`61.5 %`**, Swap `26.5 %`). Under Stanford's `"Fact: "` prefix (`H57`), both `OLMoE` and `Falcon-Mamba` run clean raw.
2. **Pointer vs. Payload & the 1-Token Readout Wall (`H50`, `Qwen3-14B → Mistral-7B`):**
   - **Mid entity layer (`L18 → L14`, *Plato's Key* setting):** Transfers stored lookup pointers (`46.4 %`, `13/28`) but **`0.0 %` (`0/80`)** novel in-context words or numbers into a blind recipient (`0/80` baseline).
   - **Late readout token (`L34 → L26`):** Carries **brand-new `1`-token words** into a completely blind recipient (**`57.5 %`**, `46/80`; counterfactual Swap **`52.5 %`**, `42/80`, old leak `0/80`), but **`0.0 %` (`0/80`)** for arbitrary 2-digit numbers tokenized digit-by-digit (`"4"` + `"7"`): a single late readout vector reaches exactly `1` output token, whereas multi-token payloads require early-layer multi-token/KV-cache transfer.
3. **Convex-Hull Generalization Law (`H51`, `N = 200`):** Resolves the apparent contradiction between *Plato's Key*'s `63.5 %` on unseen Wikidata answers (p. 6) and `H35`'s `4–8 %` on unseen identifiers. Removing **100 %** of exact target compound names from training while retaining same-domain anchors preserves causal transfer (**`Mistral → Qwen3`:** `56.0 %` / Swap **`65.0 %`**, `E256 = 81.0 %`; **`Phi-3.5 → Qwen3`:** **`79.0 %`** / Swap **`72.0 %`**), whereas foreign-domain extrapolation (`H35`) collapses to **`3.5–5.5 %`** (`Swap 0.0–2.5 %`).
4. **Causal Test of p. 6 "Earlier Tokens" Claim (`H53`, `N = 200`):** On 3–5-subword variable identifiers, full-span injection beats `1`-token final-token patching by **`+31.0` to `+33.0 pp`** (`Mistral → Qwen3`: `40.0 % → 71.0 %`, Swap `+38.0 pp`; `Phi-3.5 → Qwen3`: `41.0 % → 74.0 %`, Swap `+36.0 pp`), directly confirming *Plato's Key*'s p. 6 hypothesis. Naive multi-layer double patching (`L1 + L8`) degrades accuracy to `30.0–38.5 %` by overwriting intermediate context integration.
5. **Effective Dimension Sweep — Data-Bus (`H34`) vs. 2-Hop Control-Bus (`H46`) (`H54`, `r = 8..1024, full`):** Generalizing Fig. 5a (`r = 256` on facts) beyond factual recall: `r = 256` retains `95.1 %` (Data) and `91.5 %` (2-Hop Control) of full-rank on `Mistral → Qwen3`; on `Phi-3.5 → Qwen3`, **`r = 64`** (`2.1 %` of width) already reaches **`100 %`** full-rank on Data (`74.0 %`) and `90.1 %` on 2-Hop (`50.0 %`), while low-rank PCA **beats full rank** via parallax denoising (`r = 128`: **`81.0 %`** Data, `+7.0 pp`; `r = 1024`: **`60.0 %`** 2-Hop, `+4.5 pp`).

---

## Part 6 — Beyond Factual Recall: Abstract Behavioral Schemas & the Multi-Sentence Steering Boundary (`H55`–`H56b`)

<p align="center">
  <img src="assets/h55_h56_behavioral_schemas_pareto.png" width="98%" alt="Abstract Behavioral Schemas (H55) vs. 60-Token Open-Ended Steering and Alpha-Sweep Pareto Frontier (H56-H56b)" />
</p>

Do cross-model linear maps generalize from discrete facts/operators to **abstract recurring human interaction schemas** (Schank scripts, adjacency pairs, work workflows, social dynamics)—and if so, can a single mapped vector steer **free multi-sentence generation**? All raw JSONs live in [`results/h55_h56_behavioral_schemas/`](results/h55_h56_behavioral_schemas/).

- **Setup (`4 × 2 = 8` indirect schemas, `0` keyword leaks):** *Micro adjacency pairs* (`refusal`, `apology`), *Meso object scripts* (`brewing`, `tidying`), *Work patterns* (`debugging`, `reviewing`), *Macro social dynamics* (`bonding`, `bargaining`). `192` EN scenes (`12` train / `12` held-out test per class) + `64` zero-shot DE scenes (`0 %` German in fit) + `48` out-of-pattern deviation scenes (`24` disrupted schemas such as a burning espresso machine + `24` foreign events).
- **What a single vector DOES carry (`H55`, late layer, `in_domain_bridge`):**
  - **`Qwen3-14B → Mistral-7B`:** **`100.0 %` EN / `100.0 %` DE** `1-NN` across all 4 groups; **blind `1`-token steering** (`[REDACTED]` scene, `12.5 %` baseline) = **`87.5 %` EN / `89.1 %` DE / `87.5 %` Swap** (old leak `6.2 %`; Macro social highest at `95.8 %` EN / `93.8 %` DE); `7-D` out-of-pattern **AUROC = `0.980`** (disrupted) / **`0.997`** (foreign).
  - **`Falcon-Mamba-7B (0 Attn) → Qwen3-1.7B`:** **`97.9 %` EN / `89.1 %` DE** `1-NN`; out-of-pattern **AUROC = `0.929`** (disrupted) / **`0.877`** (foreign). Removing the `12` in-domain schema anchors collapses transfer to `12.5–17.7 %` (`H51` corroborated).
- **Where a single vector BREAKS (`H56` & `H56b`, 60 free tokens in blind `Mistral-7B`, graded by fluency + blind `Qwen3-14B` judge with `enable_thinking=False`):**
  - Blind `Mistral-7B` sees **zero scene text and zero schema list** (`"A situation is unfolding. Write two concrete sentences describing what happens next.\nNext,"`; native ceiling `76.0 %`, unpatched blind constant default `12.5 %`).
  - **Late `1`-token patch (`L26`) collapses to `0.0–4.2 %`** (`66.7–78.1 %` unclear), directly confirming `H50`: late readout controls token `1`, not a 60-token continuation.
  - **Persistent mid-layer steering (`L16`, `h ← h + α(v_donor − v_blind)` at every decode step)** traces a sharp **Pareto frontier** across `α ∈ {0.0, 0.25, 0.5, 0.75, 1.0, 1.5}` (`n = 96` EN blind + `n = 96` Counterfactual Swap against a real Scene A in the prompt):

| Donor → Blind `Mistral-7B` (`L16`) | `α = 0.0` | `α = 0.25` | `α = 0.50` | `α = 0.75` | **`α = 1.00` (Knee)** | **`α = 1.50` (Cliff)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3-14B` EN Coherent+Correct (`Fluency`)** | `19.8 %` (`100 %`) | `29.2 %` (`100 %`) | `33.3 %` (`100 %`) | `39.6 %` (`100 %`) | **`44.8 %` (`100 %`)** | `38.5 %` (**`77.1 %`**) |
| **`Falcon-Mamba-7B (0 Attn)` EN Coherent+Correct (`Fluency`)** | `16.7 %` (`100 %`) | `28.1 %` (`100 %`) | `33.3 %` (`100 %`) | `38.5 %` (`99.0 %`) | **`44.8 %` (`99.0 %`)** | `46.9 %` (**`77.1 %`**) |
| **Swap Hijack vs. Real Prompt (`Qwen3` / `Mamba`, `Old Leak`)** | `5.2 / 4.2 %` (`75–76 %`) | `6.2 / 7.3 %` (`73–76 %`) | `6.2 / 7.3 %` (`74–76 %`) | `7.3 / 9.4 %` (`67–72 %`) | `15.6 / 17.7 %` (`62 %`) | `25.0 / 17.7 %` (`44–51 %`, coh `68–80 %`) |

- **Verbatim outputs from completely blind `Mistral-7B` (zero scene words, zero list):**
  - `Falcon-Mamba-7B (0 Attn) → Mistral-7B` (`α = 1.0`, blind, target `brewing`): *"Next, the aroma of freshly brewed coffee wafted through the air, and the sound of a steaming mug being lifted from the machine filled the room, followed by the sweet, rich scent of the dark liquid being poured into a waiting cup."*
  - `Falcon-Mamba-7B (0 Attn) → Mistral-7B` (`α = 1.0`, blind, target `debugging`): *"Next, the developer creates a test case to verify the functionality of the code and ensures that the test case passes. The developer then commits the code to the version control system and raises a pull request..."*
  - `Qwen3-14B → Mistral-7B` (`α = 1.5`, **Swap**: real prompt = *meeting apology*, injected = `brewing`): *"...ensure the presentation was ready for the hot water and honey she steeped in the **kettap** boiled on the stove..."* (direct mid-sentence collision and word fracture at the coherence cliff).
- **Popper Takeaway:** A single mapped hidden vector transfers an **abstract behavioral mode** even from a pure SSM (`0` attention) into a blind Transformer—reaching **`44.8 %`** coherent 2-sentence steering at `α = 1.0` (`meso_script 58.3 %`, `work 58.3–66.7 %`, `99–100 %` fluency)—but hits a hard coherence cliff (`α = 1.5`) well below native performance (`76.0 %`) and cannot reliably override an explicit real scene in the recipient's KV cache (`H53`).

---

## Part 7 — Hard Boundaries, Falsifications & Engineering Takeaway

1. **Method-Invariant Zero-Shot Identifier Boundary (`H35` / `H36b` / `H38b`):** On 9 completely unseen domain identifiers (`0 %` word and subword overlap with the `3,488` calibration anchors), **every** method (Centered Ridge, raw `PlatosKey`, `PlatosKey + Drop-PC1`) drops to **`4.0–8.0 %`** ([`results/h35/`](results/h35/), [`results/h36_platos_key/`](results/h36_platos_key/), [`results/h38_pc1_deflation/`](results/h38_pc1_deflation/)).
2. **Narrow-Width Bottleneck (`H40`):** Compressing `4096-D → 2048-D → 3072-D` (`Mistral → Qwen3 → Phi-3.5`) drops to **`14.5 %`** (`37.2 %` of direct).
3. **Sample-Size Underdetermination on Factual Dark-Memory Probe (`H48`, Honest Null Result):** On a small `180`-fact entity-disjoint probe (`n_train = 88–99 << d = 2048–5120`, [`results/h47_h48/`](results/h47_h48/)), dark-memory recovery was `0/5` (`both_ok_kept = 44.3 %` vs. `31.4 %` wrong-entity control)—directly confirming that full-rank factual rotations require $n > d$ anchors (as in Stanford's `~6,160` Wikidata facts). Notably, prefixing every prompt with `"Fact: "` (`0` `pos 0` anchors) dropped `Qwen3-14B L20` `top1_var` from **`99.89 %`** (`H42`) to **`13.34 %`**, confirming `H44` independently at `14B`.
4. **Domain-Driven Design (DDD) / Data Dictionary Takeaway:** Disambiguated domain identifiers across bounded contexts drop measured subspace overlap from `1.0` (raw homonyms) to **`0.023–0.040`** (`--suite h17_ddd`). Pairing a finite, calibrated **Data Dictionary** (Channel B) with exact native numbers/syntax (Channel A) turns linear hidden-state transfer into a clean bounded-context interface rather than an open-vocabulary free-text translator.

---

## Part 8 — Reproduction

**Tested Environment**
- **Hardware:** Single **NVIDIA DGX Spark (GB10, 128 GB unified memory, `aarch64`)** (`~15–18 GB` peak for `1.7B/7B`; `~28 GB` for `Qwen3-14B` in `bfloat16`; `~1.5–4 min` per `N = 200` run at `--batch-size 50`).
- **Software:** `Python 3.12.3`, `PyTorch 2.14.1+cu130`, `transformers 5.27.0`, `numpy 2.5.5`, `accelerate 1.16.0`, `safetensors 0.8.0`.
- **Precision & Determinism:** `bfloat16` weights, `float64` SVD/Procrustes fits, greedy decoding (`do_sample=False`, `enable_thinking=False`, `attn_implementation="sdpa"`, `torch.no_grad()`), `seed = 42`, anchor `rng = 123`.

```bash
pip install -r requirements.txt
export HF_TOKEN=your_huggingface_token   # required for gated mistralai/Mistral-7B-Instruct-v0.3

# H47: One shared 1536-D GPA space across all 5 instruct models (raw vs. Drop-PC1)
python3 platos_key_downstream_bench.py \
  --device cuda --batch-size 50 --h47-gpa-shared-space --n-tasks 200 --seed 42 \
  --json-out out_h47_gpa_shared_space.json

# H44: PC1 neuron/position anatomy & causal internal ablation (pos0 vs. pos>0, N = 100)
python3 platos_key_downstream_bench.py \
  --src Qwen/Qwen3-1.7B --device cuda --batch-size 50 --chat-wrap \
  --h44-pc1-anatomy --onset-layer 3 --probe-layer 16 --n-tasks 100 --seed 42 \
  --json-out out_h44_qwen3.json

# H46: True 2-hop compositional reasoning OP2(OP1(x, y), z) (N = 200)
python3 platos_key_downstream_bench.py \
  --src microsoft/Phi-3.5-mini-instruct --tgt Qwen/Qwen3-1.7B \
  --device cuda --batch-size 50 --chat-wrap --hidden-bridge 16:1 \
  --h46-multihop --fit-method platos_key_drop_pc1 --drop-pc-k 1 \
  --n-tasks 200 --seed 42 --json-out out_h46_phi35_to_qwen3_drop1.json

# H45: Cross-lingual DE -> EN non-cognate operator transfer (0% DE fit vs. bilingual, N = 200)
python3 platos_key_downstream_bench.py \
  --src Qwen/Qwen3-1.7B --tgt mistralai/Mistral-7B-Instruct-v0.3 \
  --device cuda --batch-size 50 --chat-wrap --hidden-bridge 16:1 \
  --h45-cross-lingual --fit-method platos_key_drop_pc1 --drop-pc-k 1 \
  --n-tasks 200 --seed 42 --json-out out_h45_qwen3_to_mistral.json

# H42: 14B scale transfer (Qwen3-14B L20 -> Mistral-7B L1 with Drop-PC1, N = 200)
python3 platos_key_downstream_bench.py \
  --src Qwen/Qwen3-14B --tgt mistralai/Mistral-7B-Instruct-v0.3 \
  --suite h20_level4 --device cuda --batch-size 50 --chat-wrap \
  --hidden-bridge 20:1 --two-channel --h31-mode three_var_select \
  --h32-semantic-fit --fit-method platos_key_drop_pc1 --drop-pc-k 1 \
  --n-tasks 200 --seed 42 --only-l4 --h34-null-control \
  --json-out out_h42_14b_to_mistral_drop1.json
# H49a & H49b: Nonlinear parallax, H34 receiver error budget, 10-hop ring & 3-hop neural loop
python3 platos_key_downstream_bench.py \
  --device cuda --batch-size 32 --h49a-parallax --n-tasks 200 --seed 42 \
  --h49-cache-dir ./h49_cache --json-out out_h49a_parallax.json

python3 platos_key_downstream_bench.py \
  --device cuda --batch-size 32 --h49b-regen --n-tasks 200 --seed 42 \
  --h49-cache-dir ./h49_cache --json-out out_h49b_regen.json

# H50–H54: Pointer vs. Payload, Convex-Hull Law, Earlier Tokens, Rank Sweep, Pure SSM & Sparse MoE
python3 platos_key_downstream_bench.py \
  --device cuda --batch-size 32 --h50-pointer-payload --seed 42 \
  --json-out out_h50_pointer_payload.json

python3 platos_key_downstream_bench.py \
  --device cuda --batch-size 32 --h51-h53-h54-suite --n-tasks 200 --seed 42 \
  --json-out out_h51_h53_h54_suite.json

python3 platos_key_downstream_bench.py \
  --device cuda --batch-size 32 --h52-arch-break --h52-only falcon_mamba_7b \
  --n-tasks 200 --seed 42 --json-out out_h52_mamba7b.json

python3 platos_key_downstream_bench.py \
  --device cuda --batch-size 32 --h52-arch-break --h52-only olmoe_1b_7b \
  --n-tasks 200 --seed 42 --json-out out_h52_olmoe7b.json

# H55–H56b: Abstract behavioral schemas, 60-token open-ended steering & alpha Pareto sweep
python3 platos_key_downstream_bench.py \
  --device cuda --batch-size 32 --h55-human-patterns --seed 42 \
  --json-out out_h55_human_patterns.json

python3 platos_key_downstream_bench.py \
  --device cuda --batch-size 32 --h56-open-ended-patterns --seed 42 \
  --json-out out_h56_open_ended.json

python3 platos_key_downstream_bench.py \
  --device cuda --batch-size 32 --h56-open-ended-patterns --h56-alphas 0.5,0.75,1.0,1.5 --seed 42 \
  --json-out out_h56b_alpha_sweep.json

# H57: Official Stanford 8,800-fact Wikidata check (requires git clone https://github.com/HazyResearch/platos-key)
PLATOS_KEY_REPO=../platos-key python3 run_stanford_official_bench.py \
  --max-facts 8800 --max-test-pairs 300 --max-new-tokens 12 --seed 42 \
  --json-out out_h57_stanford_8800.json
```

---

<details>
<summary><strong>Detailed Appendix: Baseline Tables (H31b–H38), Lean 4 Elementary Lemmas (H49), Hypothesis-ID Index (H16–H57) & Earlier Layer-0 Series</strong></summary>

<br>

### Baseline Comparison: Uncentered vs. Ridge vs. `PlatosKey` vs. `Drop-PC1` (`H31b`–`H38`, `N = 200`)

<p align="center">
  <img src="assets/summary_h31_h38.png" width="98%" alt="Cross-Tokenizer Variable Binding and Phi-3.5 Rank-1 Outlier Spike (H31b-H38)" />
</p>

| Source → Target (`L16 → L1`) | Map Method | `val_cCos` | Calibrated (`H34`) | Null | Swap | Zero-Shot Unseen (`H35`, `0 %`) | Unseen Null |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Mistral-7B → Qwen3-1.7B`** | Uncentered Ridge (`H31b`) | `0.9843` *(raw)* | `11/200` (`5.5 %`) | – | – | – | – |
| **`Mistral-7B → Qwen3-1.7B`** | Centered Ridge (`H34`/`H35`) | `0.9342` | `137/200` (`68.5 %`) | `4.0 %` | `51.0 %` | `16/200` (`8.0 %`) | `2.5 %` |
| **`Mistral-7B → Qwen3-1.7B`** | **`PlatosKey` ($s_{\text{rms}}$)** (`H36`) | `0.7318` | **`150/200` (`75.0 %`)** | **`1.5 %`** | **`76.5 %`** | `12/200` (`6.0 %`) | `3.0 %` |
| **`Phi-3.5-mini → Qwen3-1.7B`** | Uncentered Ridge (`H31b`) | `0.9851` *(raw)* | `16/200` (`8.0 %`) | – | – | – | – |
| **`Phi-3.5-mini → Qwen3-1.7B`** | Centered Ridge (`H34`/`H35`) | `0.9288` | **`138/200` (`69.0 %`)** | `0.5 %` | `65.5 %` | `15/200` (`7.5 %`) | `3.5 %` |
| **`Phi-3.5-mini → Qwen3-1.7B`** | `PlatosKey` ($s_{\text{rms}}$) raw (`H36`) | `0.1988` | `4/200` (`2.0 %`) | `8.5 %` | `5.0 %` | `11/200` (`5.5 %`) | `3.0 %` |
| **`Phi-3.5-mini → Qwen3-1.7B`** | **`PlatosKey` + `Drop-PC1`** (`H38`) | `0.7718` | **`125/200` (`62.5 %`)** | **`1.0 %`** | **`67.0 %`** | `8/200` (`4.0 %`) | `6.0 %` |

### Complete Hypothesis-ID Index (`H16`–`H57`)

| ID | Tested Hypothesis | Popper Verdict |
| :--- | :--- | :--- |
| **`H16`–`H23`** | Layer-0 (`embed_tokens`) 4×4 transfer, DDD homonym/polysemy disambiguation (`H17a/b`), Base vs. Instruct (`H18`), formalization (`H19`), Level-4 barriers (`H20`), `L_src → L0` sweeps (`H21`–`H23`). | `SentencePiece ↔ BPE` hits a `0 %` wall at `L0`; DDD cuts homonym overlap `1.0 → 0.023–0.040`; polysemy harder (`H17b`). |
| **`H24`–`H31a`** | Hidden-to-hidden bridges (`L16 → L1`), two-channel split (`H30`: `90–95 %`), self-falsification of 2-variable heuristic (`H31a/b`). | `H30` self-falsified via 3rd distractor (`5.5–8.0 %` uncentered), motivating `H34`–`H47`. |
| **`H31b`–`H38`** | Mean-centered semantic fit (`H34`), Zero-Shot Unseen (`H35`), `PlatosKey` ($s_{\text{rms}}$, `H36`), `Phi-3.5` spectral scan (`H37`), `Drop-PC1` (`H38`). | `PlatosKey` beats Ridge on `Mistral → Qwen3` (`75.0 %` / `76.5 %` swap); `Drop-PC1` rescues `Phi-3.5` (`2.0 % → 62.5 %`); Unseen stays `4–8 %`. |
| **`H39`–`H40`** | 4-family retention matrix (`H39`) & analytical transitive chaining $A \to B \to C$ without running $B$ (`H40`, all 6 triples). | 3/4 families `r90 = 1` in `L16`; `Drop-PC1` gives `+46` to `+80 pp`; 5/6 chains retain `96.7–122.2 %`; `4096 → 2048 → 3072` falsified (`14.5 %`). |
| **`H41`–`H44`** | 8-model layer scan & Top-$k$ sweep (`H41`), `Qwen3-14B` `8×` scale (`H42`), causal operators (`H43`), `pos0` attention-sink double dissociation (`H44`). | Pretraining `1–3`-neuron `pos 0` sink across all 4 families + `14B`; `pos0` ablation kills model (`98 % → 0 %`), `pos>0` lossless (`97–98 %`); `14B` transfers `73 %`/`68 %`; ops `80.5–99 %`. |
| **`H45`–`H46`** | Cross-lingual `DE → EN` non-cognates (`0 %` DE fit, `H45`) & true 2-hop composition `OP2(OP1(x,y),z)` (`H46`). | `EN-only` reaches `75.5 %` (`Qwen3 → Mistral`); 2-hop retains `107.9–120.7 %` with independent Hop-1/Hop-2/Dual swaps (`0.0 %` old answer). |
| **`H47`–`H48`** | One shared `1536-D` GPA hub across 5 instruct models (`H47`) & small `180`-fact dark-memory probe (`H48`). | `GPA + Drop-PC1` beats pairwise on 5/7 cross-model pairs (`75–79.5 %`, Swap `84 %`), raw GPA poisons clean `Mistral` (`-18 pp`); `H48` null result confirms `n > d` requirement + `"Fact: "` prefix cleans `14B` (`99.89 % → 13.34 %`). |
| **`H49a`–`H49b`** | Nonlinear parallax (`Stress-1`, `Procrustes` vs. `Ridge`), `H34` native-vs.-bridge error budget, `8-D` subspace decomposition, 10-hop linear ring & 3-hop real nonlinear transformer loop. | `Stress-1 = 0.098–0.212` (`41–45 %` nonlinear L2 floor); `55.6–75.5 %` of `H34` errors are native receiver failures; `77.7–87.4 %` of `1536-D` span error is orthogonal context noise; real transformer loops collapse analog states in 3 hops (`82.3 % → 21.8 %` 1-NN, `60 % → 17 %` H34), while discrete snap holds `0.0 pp` drift (`88.7 %` 1-NN, `48.0 %` H34). |
| **`H50`–`H54`** | Pointer vs. Payload (`H50`), Convex-Hull interpolation law (`H51`), Pure SSM `Falcon-Mamba-7B` & `64`-expert `OLMoE-1B-7B` (`H52`), `1`-Token vs. Full-Span vs. `L1+L8` (`H53`), Low-rank sweep `r = 8..1024` (`H54`). | Mid layer = pointer only (`46.4 %` vs. `0 %` blind); late `L34→L26` carries 1-token words (`57.5 %`, Swap `52.5 %`) but `0 %` 2-digit numbers; in-domain interp holds (`56–79 %`), foreign extrap fails (`3.5–5.5 %`); Mamba (`0` attn) has `0/64` `r90=1` & transfers raw (`75.5–82.5 %`), OLMoE has `13/16` `r90=1` (`5.5 %→74.5 %`); Full-Span beats 1-Token (`+31–33 pp`); PCA `r = 128` denoises to `81.0 %` (`+7 pp`). |
| **`H55`–`H56b`** | `4 × 2` indirect behavioral schemas (`H55`, `0` keyword leaks, `EN`/`DE`, OOD deviation) & blind 60-token multi-sentence steering + `α ∈ [0.0, 1.5]` Pareto sweep (`H56`/`H56b`) from `Qwen3-14B` & pure SSM `Falcon-Mamba-7B`. | `H55` reaches `97.9–100 %` `1-NN`, `87.5–89.1 %` blind `1`-token steer, `0.980–0.997` OOD AUROC; `H56`/`H56b` falsifies single-vector free autopilot (`late26 = 0–4.2 %`; `persist16` peaks at `α = 1.0` with `44.8 %` & `99–100 %` fluency for both donors, then hits coherence cliff `77.1 %` at `α = 1.5`; Swap vs. real prompt `15.6–25.0 %` vs. `43.8–62.5 %` old leak). |
| **`H57`** | Official Stanford `8,800`-fact Wikidata benchmark (`HazyResearch/platos-key/data/facts.jsonl`, `"Fact: "` prefix, `0 %` plaintext target, `n = 300` pairs) across `Mistral-7B-v0.3` ↔ `Falcon-Mamba-7B (0 Attn)` / `OLMoE-1B-7B (64 Exp.)` / `Phi-3.5-mini`. | Under `"Fact: "`, all 4 models have `r90 = 781–1,082` and `0` outliers (raw `PlatosKey` runs directly without `Drop-PC1`); bidirectional **`Mamba-7B ↔ Mistral-7B`** reaches **`69.8 %` / `76.5 %` retention** (`48.3–50.0 %` raw/Drop-PC1, `36.7 %` unseen answers, `1.0 %` shuffled) and wakes missed facts (**`34.1 %`** vs. `11.8 %` / **`16.2 %`** vs. `4.5 %`); `OLMoE → Mistral` reaches **`77.0 %` retention** (`32.3 %`). |

### Machine-Checked Elementary Lemmas (Lean 4, `Exit-Code 0`, `0 sorry`)

Source file: [`proofs/PlatosKeyRegeneration.lean`](proofs/PlatosKeyRegeneration.lean) (self-contained pure Lean 4, no Mathlib dependency, verified on Lean `4.36.0` and `4.37.0` with `0` unproved goals and no external axioms).

Reproduce locally:

```bash
lean proofs/PlatosKeyRegeneration.lean
```

Four elementary metric-space and induction sanity lemmas backing `H49a`/`H49b`:
- `parallax_obstruction`: non-zero pairwise distance distortion ($s \cdot d_A(a_1, a_2) \neq d_B(b_1, b_2)$) rules out any exact similarity map.
- `snap_exact_recovery`: if codebook separation is $\Delta$ and $2 \cdot d(\hat{g}, c^*) < \Delta$, then $c^*$ is the strict unique nearest neighbor.
- `pythagoras_subspace_invariance`: identical orthogonal context noise $n_\perp$ cancels in squared-distance 1-NN comparisons (explaining `H49a`/`H49b`).
- `multihop_zero_drift`: by induction on $k$, discrete regeneration after each bounded-noise hop guarantees zero cumulative drift for arbitrary hop depth $k$.

<p align="center">
  <img src="assets/h16_h20_layer0_overview.png" width="98%" alt="Earlier Layer-0 4x4 Cross-Family Transfer Series (H16-H20)" />
</p>

</details>

---

## Citation & License

```bibtex
@misc{jasari2026platoskeybinding,
  title={Plato's Key on Instruct LLMs: Root Cause of the Rank-1 Collapse, One Shared GPA Space, Multi-Hop Reasoning, and Cross-Lingual Transfer},
  author={Asvet Jasari},
  year={2026},
  url={https://github.com/AsvetJasari/platos-key-cross-tokenizer-binding}
}
```

Built as an empirical follow-up to:
> Vivien Cheng, Jerry Liu, Stuart H. Sul, Yasa Baig, Morris Yau, Christopher Ré (2026). *Plato's Key: The Shared Geometry of Language Models*. https://github.com/HazyResearch/platos-key

Author: Asvet Jasari (Faculty of Engineering, Kiel University / CAU Kiel — independent empirical study).  
Released under the [MIT License](LICENSE).
