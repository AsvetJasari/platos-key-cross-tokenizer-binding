<p align="right"><strong>English</strong> | <a href="README.de.md">Deutsch</a></p>

# Plato's Key Beyond Factual Recall: Cross-Tokenizer Variable Binding, Rank-1 Outlier Deflation, and the Zero-Shot Boundary

<p align="center">
  <img src="assets/summary_h31_h38.png" width="98%" alt="Cross-Tokenizer Variable Binding and Phi-3.5 Rank-1 Outlier Spike (H31b-H38)" />
</p>

Independent empirical follow-up (Nov 28 – Dec 22, 2026; falsification series `H1`–`H46`) to Stanford Hazy Research's [Plato's Key: The Shared Geometry of Language Models](https://github.com/HazyResearch/platos-key) (Cheng, Liu, Sul, Baig, Yau, and Ré, 2026).

Starting from an initial question on applying closed-form hidden-state transfer *beyond single-entity factual recall* to structured computation, this repository tests **cross-tokenizer multi-variable binding** (`SentencePiece L16 → BPE L1`) under strict causal counterfactual controls (`N = 200`, `seed = 42`), directly comparing centered Ridge regression against Stanford's exact gradient-free **`PlatosKey`** map (Eq. 1, semi-orthogonal Procrustes in `float64` with Frobenius RMS scale $s_{\text{rms}} = \|Y_c\|_F / \|X_c\|_F$).

---

## The Idea in Plain Language

Imagine each language model keeps a **3D cloud of pins** in its head—one pin for each word or variable name (`power_limit_w`, `config_slot`, `quorum_seats`). Two different models built their own pin clouds from scratch and even chop words into different pieces (different tokenizers).

The question here is simple: **Can you lift the pin cloud out of Model A, rotate and resize it as a single rigid object, drop it into Model B's head, and have Model B solve a 3-variable arithmetic task with a distractor number?**

Four concrete mechanical things happen when you actually try it:

1. **Mistral-7B → Qwen3 works like two rigid wireframes (`75.0 %`):** The pin clouds of `Mistral-7B` and `Qwen3` have almost the same rigid shape—just turned and scaled differently. Stanford's rigid rotation (`PlatosKey`) aligns them cleanly without bending individual wires, beating Ridge regression (`68.5 %`) and following swapped variable names **`76.5 %`** of the time (vs. `1.5 %` null control).
2. **Phi-3.5 is blinded by one giant needle (`2.0 %` → `62.5 %`):** In `Phi-3.5`, **`99.82 %`** of all centered energy sits along **one single outlier axis** (`PC1`, `91.6×` larger than every other direction). That single spike blinds `PlatosKey`'s global size knob ($s_{\text{rms}}$), crushing all real word directions into noise (`2.0 %`). Cut away **only that one axis** out of `3,072`, apply Stanford's exact rigid rotation unchanged, and accuracy jumps straight to **`62.5 %`** (`67.0 %` when variables are swapped).
3. **Why unseen words still fail (`4.0–8.0 %`):** For known domain terms in a shared vocabulary, the rotated word pieces land neatly inside `Qwen3`'s target pockets. For brand-new words never seen during calibration (`0 %` overlap), incompatible word splits land *between* the pockets—turning into noise regardless of whether you use Ridge or rigid rotation.
4. **The engineering takeaway:** Don't push unbounded free text through a linear bridge. Separate exact numbers/operators (**Value Objects**) from a finite, unambiguous **Data Dictionary** of domain terms (**Domain-Driven Design**) whose anchors act like a clean, near-orthogonal coordinate grid between models.

---

## Key Findings

1. **Anisotropy Trap (`H31b` vs. `H34` / `H36`):**
   An uncentered linear `L16 → L1` bridge yields deceptively high raw cosine similarity (`0.985`), yet collapses to **`5.5–8.0 %`** on 3-variable binding with numeric distractors. Removing the mean offset (mean-centering) and calibrating on word/identifier-end anchors raises causal binding by **`+61` to `+69` percentage points**.
2. **Rigid Rotation (`PlatosKey` $s_{\text{rms}}$) Outperforms Ridge on Well-Conditioned Geometries (`H36`):**
   On `Mistral-7B-Instruct-v0.3 (L16) → Qwen3-1.7B (L1)` (`SentencePiece → BPE`), Stanford's unmodified **`PlatosKey`** (`s_rms`, `float64`) achieves **`75.0 %`** (`150/200`) exact binding accuracy, **`1.5 %`** (`3/200`) cyclic-shifted null control, and **`76.5 %`** (`153/200`) causal counterfactual swap accuracy—exceeding centered Ridge (`68.5 %` accuracy, `51.0 %` swap) despite a lower held-out centered cosine (`0.7318` vs. `0.9342`).
3. **Surgical Rank-1 Outlier Deflation Recovers `Phi-3.5` from `2.0 %` to `62.5 %` (`H37` + `H38`):**
   Raw `PlatosKey` collapses on `Phi-3.5-mini-instruct → Qwen3-1.7B` (`2.0 %` at `L16`, `0/20` across `L8/L10/L12`, and `0/20` with `PCAProcrustes(rank=256)`). Spectral diagnostics show that `Phi-3.5` concentrates **`99.82–99.94 %`** of centered variance into a **single outlier direction** (`PC1`: $\sigma_1 = 60{,}835.7$ vs. $\sigma_2 = 664.4$, a `91.6×` gap; effective 90%-variance rank `r90 = 1` vs. `Mistral-7B` `r90 = 249`), which overwhelms the global Frobenius scalar $s_{\text{rms}}$ (directly connecting to `OutlierRowsError` in `HazyResearch/platos-key/src/platos_key/maps.py`).
   Projecting out **only that single dimension** ($X_{\text{defl}} = X_c(I - v_1^T v_1)$) prior to unmodified `PlatosKey` ($s_{\text{rms}}$) restores `Phi-3.5 → Qwen3` from **`2.0 %` to `62.5 %`** (`+60.5 pp`), drops null control to **`1.0 %`**, and lifts counterfactual swap accuracy from **`5.0 %` to `67.0 %`** (`+62.0 pp`, matching centered Ridge at `65.5 %`).
4. **Method-Invariant Zero-Shot Identifier Boundary (`H35` / `H36b` / `H38b`):**
   On 9 completely unseen variable names across 3 new domains (`0 %` word and subword overlap with the `3,488` calibration anchors, holding numbers and permutations identical via `seed = 42`), **all** methods and **both** source models drop to **`4.0–8.0 %`**. Linear/orthogonal cross-tokenizer bridges therefore act as a **calibrated domain-vocabulary (data-dictionary) interface**, not a free open-vocabulary translator.
5. **4-Family Generality of the Rank-1 Outlier Spike, Bidirectional Symmetry & Transitive Chaining (`H39`–`H40`):**
   Extending to **4 instruct model families** (`Mistral-7B`, `Phi-3.5-mini`, `Qwen3-1.7B`, `SmolLM2-1.7B`), **3 of 4 families** (`Phi-3.5` `99.82 %`, `Qwen3` `99.77 %`, `SmolLM2` `99.87 %`) exhibit the exact same `r90 = 1` `PC1` outlier in `L16`—collapsing even **within-model** (`Qwen3 → Qwen3`: `5.0 % → 63.5 %`; `Phi-3.5 → Phi-3.5`: `7.5 % → 53.5 %`) under raw `PlatosKey` and jumping **`+46` to `+80 pp`** with `Drop-PC1` (`SmolLM2 → Qwen3`: `3.5 % → 83.5 %` = `131.5 %` within-model retention; reverse `BPE → SentencePiece` `Qwen3 → Mistral`: `0.0 % → 75.5 %` = `114.4 %` retention). Analytically composing $f_{BC} \circ f_{AB}$ without running $B$ preserves **`96.7–122.2 %`** of direct $A \to C$ accuracy on **5 of 6** ordered triples, while cleanly falsifying the narrow-bottleneck path `Mistral (4096) → Qwen3 (2048) → Phi-3.5 (3072)` (`14.5 %`).

---

## Experiment / Hypothesis IDs (`H31b`–`H38`)

The labels `H31b`–`H38` are sequential falsification hypothesis IDs retained verbatim from the full experimental log so they match the filenames in [`results/`](results/) and the CLI flags in [`platos_key_downstream_bench.py`](platos_key_downstream_bench.py) 1:1 (earlier runs `H1`–`H30` covered Layer-0 embeddings, 4×4 cross-family baselines, and the falsification of 2-variable magnitude heuristics):

- **`H31b`** — Uncentered `L16 → L1` bridge (anisotropy control: high raw cosine `0.985`, low real binding).
- **`H33`** — Last-subword 1-token pooling on Channel B (`Centered Ridge`, `results/h34_fixed/`).
- **`H34`** — Mean-centered semantic bridge (`Centered Ridge`) with randomized 3-variable distractor regimes and cyclic-shifted causal counterfactual swap (`N = 200`).
- **`H35`** — Zero-shot unseen identifier holdout (`0 %` word/subword overlap with the `3,488` calibration anchors, `Centered Ridge`, `N = 200`).
- **`H36`** — Direct benchmark against Stanford's exact `PlatosKey` ($s_{\text{rms}}$, `float64`) on `H34` (`H36a`) and `H35` (`H36b`).
- **`H37`** — Layer sweep (`L8`, `L10`, `L12`, `L16`), `PCAProcrustes(rank=256)`, and singular-value spectrum diagnostics explaining the `Phi-3.5` collapse.
- **`H38`** — Surgical 1-dimension outlier deflation (`Drop-PC1`) prior to unmodified `PlatosKey` ($s_{\text{rms}}$) on `H34` (`H38a`) and `H35` (`H38b`).
- **`H39`** — Full 3×3 within-model-normalized retention matrix (`Mistral-7B`, `Phi-3.5-mini`, `Qwen3-1.7B`, including reverse `BPE → SentencePiece`) plus 4th instruct family `SmolLM2-1.7B-Instruct` (`results/h39_h40/`).
- **`H40`** — Transitive chaining $f_{BC} \circ f_{AB}$ (`--mid-model` / `--mid-drop-pc1`) across all 6 ordered triples without executing intermediate model $B$ (`results/h39_h40/`).
- **`H41`** — Layer-by-layer spectrum scan `L0..L_max` across Base & Instruct models (`H41a`) + Top-$k$ deflation sweep `k = 2, 5, 10` (`H41b`, `results/h41_h44/`).
- **`H42`** — `8×` scale check on `Qwen/Qwen3-14B` (`d = 5120`, `L20 → L1` into `Qwen3-1.7B` and `Mistral-7B`, `N = 200`, `results/h41_h44/`).
- **`H43`** — Causal operator/verb transfer (`addition` / `subtraction` / `maximum`, `N = 200`, `results/h41_h44/`).
- **`H44`** — Mechanistic anatomy of `PC1` (neuron coordinates, position-0 concentration, residual persistence) + causal internal ablation (`pos0` vs. `pos>0` at `L_onset` and `L16`, `N = 100`, `results/h41_h44/`).
- **`H45`** — Cross-lingual `German → English` causal transfer on strictly non-cognate operators (`zusammenzählen`, `abziehen`, `größte Zahl`) comparing `EN-only` (`0 %` German in fit) vs. `Bilingual Held-Out` vs. `Bilingual Calibrated` (`N = 200`, strict final-number grading, `results/h45_cross_lingual/`).
- **`H46`** — True 2-hop compositional reasoning `t = OP1(x, y); result = OP2(t, z)` injecting two simultaneous operator spans with independent Hop-1, Hop-2, and Both-Hop causal interventions (`0 %` pairwise answer overlap, `N = 200`, `results/h46_multihop/`).

---

## Main Results (`N = 200`, `seed = 42`, `SentencePiece L16 → BPE L1`)

All models run in `bfloat16` (`enable_thinking=False`, `attn_implementation="sdpa"`, `torch.no_grad()`); all SVD/Procrustes fits run in `float64` on `3,488` identifier/word-end anchors. Raw JSON outputs are stored in [`results/`](results/).

| Source → Target (`L16 → L1`) | Map Method | `val_cCos` | Calibrated Acc (`H34`) | Null Control | Counterfactual Swap | Zero-Shot Unseen (`H35`, `0 %` overlap) | Unseen Null |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Mistral-7B → Qwen3-1.7B`** | Uncentered Ridge (`H31b`) | `0.9843` *(raw)* | `11/200` (`5.5 %`) | – | – | – | – |
| **`Mistral-7B → Qwen3-1.7B`** | Centered Ridge (`H34`/`H35`) | `0.9342` | `137/200` (`68.5 %`) | `8/200` (`4.0 %`) | `102/200` (`51.0 %`) | `16/200` (`8.0 %`) | `5/200` (`2.5 %`) |
| **`Mistral-7B → Qwen3-1.7B`** | **`PlatosKey` ($s_{\text{rms}}$)** (`H36`) | `0.7318` | **`150/200` (`75.0 %`)**<br>`[68.6 %, 80.5 %]` | **`3/200` (`1.5 %`)**<br>`[0.5 %, 4.3 %]` | **`153/200` (`76.5 %`)**<br>`[70.2 %, 81.8 %]` | **`12/200` (`6.0 %`)**<br>`[3.5 %, 10.2 %]` | `6/200` (`3.0 %`) |
| **`Phi-3.5-mini → Qwen3-1.7B`** | Uncentered Ridge (`H31b`) | `0.9851` *(raw)* | `16/200` (`8.0 %`) | – | – | – | – |
| **`Phi-3.5-mini → Qwen3-1.7B`** | Centered Ridge (`H34`/`H35`) | `0.9288` | **`138/200` (`69.0 %`)** | `1/200` (`0.5 %`) | `131/200` (`65.5 %`) | `15/200` (`7.5 %`) | `7/200` (`3.5 %`) |
| **`Phi-3.5-mini → Qwen3-1.7B`** | `PlatosKey` ($s_{\text{rms}}$) raw (`H36`) | `0.1988` | `4/200` (`2.0 %`) | `17/200` (`8.5 %`) | `10/200` (`5.0 %`) | `11/200` (`5.5 %`) | `6/200` (`3.0 %`) |
| **`Phi-3.5-mini → Qwen3-1.7B`** | **`PlatosKey` + `Drop-PC1`** (`H38`) | `0.7718` | **`125/200` (`62.5 %`)**<br>`[55.6 %, 68.9 %]` | **`2/200` (`1.0 %`)**<br>`[0.3 %, 3.6 %]` | **`134/200` (`67.0 %`)**<br>`[60.2 %, 73.1 %]` | **`8/200` (`4.0 %`)**<br>`[2.0 %, 7.7 %]` | `12/200` (`6.0 %`) |

*(Brackets denote 95% Wilson confidence intervals. On `H33` 1-token last-subword pooling with Centered Ridge, a single final token per identifier already carries `56.0 %` on `Phi-3.5 → Qwen3` and `62.5 %` on `Mistral-7B → Qwen3`; see [`results/h34_fixed/`](results/h34_fixed/).)*

### Spectral Contrast Explaining `Phi-3.5` Collapse (`H37`, `N = 20` diagnostic sweep)

| Model, Layer & Method (`X_c`, `3,488` anchors) | `top1_var` | `r90` *(90% var. rank)* | $\sigma_1 / \sigma_{50}$ | $\sigma_1 / \sigma_{256}$ | `val_cCos` | `L4` (`N = 20`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Phi-3.5` `L8 → L1` (`platos_key`) | `99.94 %` | `1` | `725.4` | `2,147.9` | `0.1329` | `0/20` (`0 %`) |
| `Phi-3.5` `L10 → L1` (`platos_key`) | `99.92 %` | `1` | `587.6` | `1,723.0` | `0.1494` | `0/20` (`0 %`) |
| `Phi-3.5` `L12 → L1` (`platos_key`) | `99.89 %` | `1` | `499.8` | `1,477.6` | `0.1637` | `0/20` (`0 %`) |
| `Phi-3.5` `L10 → L1` (`platos_key_pca256`) | `99.92 %` | `1` | `587.6` | `1,723.0` | `0.1421` | `0/20` (`0 %`) |
| `Phi-3.5` `L16 → L1` (`platos_key_pca256`) | `99.82 %` | `1` | `378.9` | `1,209.4` | `0.1890` | `0/20` (`0 %`) |
| **`Phi-3.5` `L16 → L1` (`platos_key_drop_pc1`)** | *(PC1 dropped)* | – | – | – | **`0.7718`** | **`13/20` (`65 %`)** |
| **`Mistral-7B` `L16 → L1` (`platos_key`)** | **`10.59 %`** | **`249`** | **`5.54`** | **`17.80`** | **`0.7318`** | **`10/20` (`50 %`)** |

---

## Follow-Up Expansion (`H39`–`H40`): 4-Family Retention Matrix & Transitive Chaining (`N = 200`, `seed = 42`)

<p align="center">
  <img src="assets/h39_h40_matrix_and_chaining.png" width="98%" alt="4-Family Rank-1 Outlier Generality, Retention Matrix (H39), and Transitive Chaining A->B->C (H40)" />
</p>

Directly paralleling **Figure 7** (within-model-normalized retention) and **Section 4.2 / Table 5** (multi-hop composition without running $B$) of *Plato's Key*, all 20 raw JSONs are in [`results/h39_h40/`](results/h39_h40/).

### 1. 4-Family `r90 = 1` Generality & Bidirectional Retention (`H39`, `L16 → L1`)

Three of four tested instruct families (`Phi-3.5` SP `99.82 %`, `Qwen3` BPE `99.77 %`, `SmolLM2` BPE `99.87 %`) exhibit a rank-1 `PC1` outlier in `L16` (`r90 = 1`), whereas all recipient `L1` layers are clean (`top1_var = 5.2–20.7 %`, `r90 = 60–122`). Even **within-model** (`L16 → L1`) transfer collapses under raw `PlatosKey` until `Drop-PC1` removes that single axis:

| Donor → Recipient (`L16 → L1`, `N = 200`) | Raw `PlatosKey` | **`+ Drop-PC1`** | **Retention** *(vs. Within)* | Null | Counterfactual Swap *(Swap Ret.)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3 → Qwen3`** *(Within-Model)* | `5.0 %` | **`63.5 %`** | `100.0 %` | `1.0 %` | `56.5 %` *(100 %)* |
| **`Mistral → Mistral`** *(Within-Model)* | **`66.0 %`** | – | `100.0 %` | `3.5 %` | `31.5 %` *(100 %)* |
| **`Phi-3.5 → Phi-3.5`** *(Within-Model)* | `7.5 %` | **`53.5 %`** | `100.0 %` | `3.0 %` | `16.0 %` *(100 %)* |
| **`SmolLM2 → Qwen3`** *(BPE → BPE, `r90=1`)* | `3.5 %` | **`83.5 %`** | **`131.5 %`** | **`0.5 %`** | **`68.0 %`** *(120.4 %)* |
| **`Mistral → Qwen3`** *(SP → BPE, `r90=249`)* | **`75.0 %`** | – | **`118.1 %`** | `1.5 %` | **`76.5 %`** *(135.4 %)* |
| **`Phi-3.5 → Qwen3`** *(SP → BPE, `r90=1`)* | `2.0 %` | **`62.5 %`** | **`98.4 %`** | `1.0 %` | **`67.0 %`** *(118.6 %)* |
| **`Qwen3 → Mistral`** *(BPE → SP, reverse)* | `0.0 %` | **`75.5 %`** | **`114.4 %`** | `5.0 %` | **`32.5 %`** *(103.2 %)* |
| **`Phi-3.5 → Mistral`** *(SP → SP, `r90=1`)* | `0.5 %` | **`69.5 %`** | **`105.3 %`** | **`0.5 %`** | **`33.0 %`** *(104.8 %)* |
| **`Mistral → Phi-3.5`** *(SP → SP, `Phi-3.5` tgt)* | **`39.0 %`** | – | **`72.9 %`** | `13.5 %` | **`19.0 %`** *(118.8 %)* |
| **`Qwen3 → Phi-3.5`** *(BPE → SP, `Phi-3.5` tgt)* | – | **`27.0 %`** | **`50.5 %`** | `9.0 %` | `8.5 %` *(53.1 %)* |

*(Note: `Mistral-7B-Instruct` frequently takes the absolute value of negative physical quantities during swaps, capping its own within-model swap ceiling at `31.5 %`; relative to that diagonal, both `Qwen3 → Mistral` (`103.2 %`) and `Phi-3.5 → Mistral` (`104.8 %`) achieve full within-model swap parity.)*

### 2. Transitive Chaining $A \to B \to C$ Without Running $B$ (`H40`, all 6 ordered triples)

Composing $W_{ABC} = W_{AB} W_{BC}$ analytically in `float64` (so $\mu_B$ cancels identically and intermediate model $B$ is never executed at inference) preserves **`96.7–122.2 %`** of direct $A \to C$ accuracy on **5 of 6** triples:

| Triple $A \to B \to C$ (`L16 → L16 → L1`, `N = 200`) | `val_cCos` | Composed | Direct $A{\to}C$ | **% of Direct** | Null | Swap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Phi-3.5 (Drop-PC1) → Mistral → Qwen3`** | `0.7633` | **`67.5 %`** | `62.5 %` | **`108.0 %`** | **`1.5 %`** | **`67.5 %`** |
| **`Mistral → Phi-3.5 (raw) → Qwen3`** | `0.7234` | **`75.5 %`** | `75.0 %` | **`100.7 %`** | `5.5 %` | `56.0 %` |
| **`Mistral → Phi-3.5 (--mid-drop-pc1) → Qwen3`** | `0.7154` | **`72.5 %`** | `75.0 %` | **`96.7 %`** | `6.5 %` | **`70.5 %`** *(+14.5 pp)* |
| **`Qwen3 (Drop-PC1) → Phi-3.5 (--mid-drop-pc1) → Mistral`** | `0.7045` | **`75.0 %`** | `75.5 %` | **`99.3 %`** | `3.5 %` | **`30.5 %`** |
| **`Phi-3.5 (Drop-PC1) → Qwen3 (--mid-drop-pc1) → Mistral`** | `0.7554` | **`67.5 %`** | `69.5 %` | **`97.1 %`** | **`0.5 %`** | **`31.0 %`** |
| **`Qwen3 (Drop-PC1) → Mistral → Phi-3.5`** | `0.6203` | **`33.0 %`** | `27.0 %` | **`122.2 %`** | `11.0 %` | **`18.0 %`** |
| **`Mistral (4096) → Qwen3 (2048) → Phi-3.5 (3072)`** *(falsified)* | `0.6403` | `14.5 %` | `39.0 %` | **`37.2 %`** | `15.0 %` | `16.0 %` |

*(Notice the clean scale-cancellation mechanism in `Mistral → Phi-3.5 (raw) → Qwen3`: $s_{AB} = \|M_c\|_F / \|X_c\|_F$ and $s_{BC} = \|Y_c\|_F / \|M_c\|_F$ cancel the global `PC1` scale mismatch, yet `--mid-drop-pc1` still raises causal counterfactual swap by **`+14.5 pp`** (`56.0 % → 70.5 %`). Conversely, compressing `4096-D → 2048-D → 3072-D` through `Qwen3` into the weaker `Phi-3.5` recipient cleanly falsifies that bottleneck path.)*

---

## Mechanistic Root Cause, 14B Scale & Operator Transfer (`H41`–`H44`)

<p align="center">
  <img src="assets/h41_h44_pc1_anatomy_scale_ops.png" width="98%" alt="Pretraining PC1 Onset (H41a/H42), 14B Scale & Causal Operator Transfer (H42/H43), and Causal pos0 vs pos>0 Ablation (H44b)" />
</p>

All 31 raw JSON outputs for `H41`–`H44` are stored in [`results/h41_h44/`](results/h41_h44/).

### 1. Pretraining Origin Across All 4 Families & Top-$k$ Deflation (`H41`)

Full layer-by-layer scans (`L0..L_max`) across **8 checkpoints** (Base + Instruct + `Qwen3-14B`) reveal that **all four families—including `Mistral-7B`**—generate the dynamic `r90 = 1` rank-1 spike at the **exact same single pretraining layer** in Base and Instruct variants. `Mistral-7B` only appeared clean at `L16` because its spike decays after `L03/L04`, whereas `Phi-3.5`, `Qwen3`, and `SmolLM2` sustain `r90 = 1` across `67–84 %` of network depth:

| Model (`d`) | Layers | `r90 = 1` Span | 1-Layer Onset Jump | `top1_var` Jump (`sv1` factor) | Final Layer |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Mistral-7B-v0.3` (Base, `4096`) | `L0..L32` | `L02..L04` (`3`) | `L01 → L02` | `20.93 % → 97.64 %` (`×19.8`) | `18.04 %` (`r90=171`) |
| `Mistral-7B-Instruct` (`4096`) | `L0..L32` | `L02..L03` (`2`) | `L01 → L02` | `20.73 % → 95.08 %` (`×14.5`) | `15.59 %` (`r90=210`) |
| `Phi-3.5-mini-instruct` (`3072`) | `L0..L32` | `L03..L29` (`27`) | `L02 → L03` | `8.23 % → 99.98 %` (`×347.4`) | `11.60 %` (`r90=225`) |
| `Qwen3-1.7B` (Base / Inst, `2048`) | `L0..L28` | `L03..L23` / `L03..L25` | `L02 → L03` | `54.5 / 60.2 % → 99.99 %` (`×97.1 / ×94.9`) | `18.8 / 20.8 %` (`r90=107/110`) |
| `SmolLM2-1.7B` (Base / Inst, `2048`) | `L0..L24` | `L08..L23` (`16`) | `L07 → L08` | `23.9 / 20.9 % → 99.96 %` (`×97.1 / ×99.6`) | `40.4 / 31.9 %` (`r90=28/62`) |
| `Qwen3-14B` (`8×` larger, `5120`) | `L0..L40` | `L07..L39` (`33`) | `L06 → L07` | `23.70 % → 99.96 %` (`×107.8`) | `20.90 %` (`r90=90`) |

In the **Top-$k$ deflation sweep (`H41b`, `N = 200`)**, held-out `val_cCos` peaks strictly at **`k = 1`** across all three pairs and decreases monotonically for `k = 2, 5, 10`; downstream accuracy jumps `+60` to `+80 pp` at `k = 1`, shows minor pair-specific fluctuation at `k = 2..5` (`Phi-3.5 → Qwen3`: `62.5 → 71.5 → 58.5 %`; `SmolLM2 → Qwen3`: `83.5 → 77.5 → 86.0 %`; `Qwen3 → Mistral`: `75.5 → 79.0 → 77.0 %`), and drops sharply everywhere by `k = 10` (`44.5–59.0 %`).

### 2. `8×` Scale Verification (`H42`: `Qwen3-14B`, `d = 5120`, `L20 → L1`, `N = 200`)

| Donor → Recipient (`L20 → L1`, `N = 200`) | Method | `val_cCos` | `Level 4` (`CI95`) | Retention *(vs. Recipient Diag.)* | Null | Swap |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3-14B → Qwen3-1.7B`** | Raw `PlatosKey` | `0.1650` | `7.0 %` `[4.2–11.4 %]` | `11.0 %` | `2.5 %` | `3.5 %` |
| **`Qwen3-14B → Qwen3-1.7B`** | **`+ Drop-PC1`** | **`0.7641`** | **`73.0 %`** `[66.5–78.7 %]` | **`115.0 %`** *(vs. `63.5 %`)* | **`0.5 %`** | **`67.5 %`** |
| **`Qwen3-14B → Mistral-7B`** *(BPE→SP)* | Raw `PlatosKey` | `0.2308` | `0.0 %` `[0.0–1.9 %]` | `0.0 %` | `0.0 %` | `0.0 %` |
| **`Qwen3-14B → Mistral-7B`** *(BPE→SP)* | **`+ Drop-PC1`** | **`0.7452`** | **`68.0 %`** `[61.3–74.1 %]` | **`103.0 %`** *(vs. `66.0 %`)* | `3.0 %` | **`34.5 %`** *(109.5 %)* |

### 3. Causal Operator / Verb Transfer (`H43`: `addition` / `subtraction` / `maximum`, `L16 → L1`, `N = 200`)

Holding the two numeric operands fixed (`a = 29; b = 142`) and injecting only the mapped operator span into recipient `L1`, swapping the donor's operator causally flips the recipient's computation across tokenizers and families:

| Donor → Recipient (`L16 → L1`, `N = 200`) | Method | `val_cCos` | Native Baseline | Operator Transfer | Counterfactual Swap |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`Mistral → Qwen3`** | Raw `PlatosKey` | `0.7416` | `97.5 %` | **`99.0 %`** | **`99.0 %`** |
| **`Phi-3.5 → Qwen3`** | Raw `PlatosKey` | `0.1559` | `97.5 %` | `28.0 %` | `28.5 %` |
| **`Phi-3.5 → Qwen3`** | **`+ Drop-PC1`** | **`0.7896`** | `97.5 %` | **`95.5 %`** | **`93.5 %`** |
| **`SmolLM2 → Qwen3`** | **`+ Drop-PC1`** | **`0.8147`** | `97.5 %` | **`98.5 %`** | **`95.5 %`** |
| **`Qwen3 → Qwen3`** | **`+ Drop-PC1`** | **`0.7471`** | `97.5 %` | **`98.0 %`** | **`94.5 %`** |
| **`Qwen3 → Mistral`** *(BPE → SP)* | **`+ Drop-PC1`** | **`0.7324`** | `84.5 %` | **`84.0 %`** | **`80.5 %`** |

*(Methodological note: In `op_cf_swap`, `cf_orig` sits at `15.5–17.0 %` solely due to operand-echo in the `maximum` subset—e.g. `86 + 156 = 242` contains both the swapped sum `242` and the literal operand `156` matched by substring `match_number`, symmetric to `sw = 16.5 %` in `native_baseline`. On `addition` and `subtraction`, old-operator matches are `0–1 / 67` (`0.0–1.5 %`).)*

### 4. Mechanistic Proof of *Why* `PC1` Exists (`H44`: Position-0 Attention Sink Double Dissociation, `N = 100`)

Directly connecting to **Reference `[62]`** (Sun et al., COLM 2024, *Massive activations in large language models*) cited on p. 3 of *Plato's Key*, `H44` shows that `PC1` is **not** a static mean offset removed by `z_A - μ_A`: it is a **1–3-neuron residual direction** (`|cos(v1[L_on], v1[L16])| = 0.995–0.9999`) concentrated **`200×–7,300×` higher on token position `0`** than on content tokens. Just `~4 %` position-0 anchors (`132–149 / 3,488`) account for **`94.2–96.1 %`** of all `PC1` variance. Causally ablating that single vector inside the live model yields a sharp double dissociation:

| Model (`L_on` / `L16`) | `v1` Neurons (`90 %`) | `|cos(v1_on, v1_16)|` | Full-Prompt `|h·v1|` `pos0` vs. Content | Baseline | `L_on` ablate `pos0` | `L_on` ablate `pos>0` | `L16` ablate `pos0` | `L16` ablate `pos>0` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3-1.7B`** (`L03`/`L16`) | `2` (`dim 1793`: `72.5 %`) | `0.99992` | `17,080` vs. `2.3` | **`98 %`** | **`0 %`** | **`98 %`** | **`0 %`** | **`97 %`** |
| **`Phi-3.5-mini`** (`L03`/`L16`) | `3` (`dim 525`: `51.6 %`) | `0.99519` | `3,127` vs. `9.2` | **`86 %`** | **`5 %`** | **`83 %`** | **`25 %`** | **`84 %`** |
| **`SmolLM2-1.7B`** (`L08`/`L16`) | `1` (`dim 227`: `98.4 %`) | `0.99993` | `20,125` vs. `53.1` | `42 %` | **`0 %`** | `79 %`* | **`0 %`** | `48 %`* |
| **`Mistral-7B`** (`L02`/`L16`) | `1` (`dim 2070`: `97.7 %`) | `0.41987` | `208.5` vs. `0.04` | **`85 %`** | **`20 %`** | **`84 %`** | `68 %` | **`85 %`** |

*(`*` Honest note on `SmolLM2` `pos>0` ablation: ablating `v1` on `pos>0` shifts `SmolLM2` from bare numbers to verbose sentences like `"The result of the operation a=29, b=142 is 161."`, which triggers `match_number` operand-echo on `maximum` tasks rather than genuine arithmetic improvement. Crucially, `pos0` ablation still collapses `SmolLM2` completely to `0 %` at both `L08` and `L16`.)*

Removing `PC1` on **token `0`** breaks the model's attention sink (`98 % → 0 %`, degenerate repetition loops), whereas removing the exact same direction on **all content tokens (`pos > 0`)** leaves computation virtually untouched (`98 % → 97–98 %`)—explaining both why raw `PlatosKey` fails when `pos0` anchors enter the fit and why `Drop-PC1` is semantically lossless on transferred `pos > 0` tokens.

---

## Cross-Lingual Non-Cognate Transfer (`H45`: German → English, `0 %` German in Fit, `N = 200`)

<p align="center">
  <img src="assets/h45_cross_lingual_de_to_en.png" width="96%" alt="Cross-Lingual German to English Non-Cognate Operator Transfer (H45)" />
</p>

Directly testing the p. 8 limitation of *Plato's Key* (*"Since we evaluate only English prompts..."*), donor model $A$ reads a full German prompt containing **strictly non-cognate German operators** (`zusammenzählen` → `+`, `abziehen` → `-`, `größte Zahl` → `max`, `0 %` lexical overlap with English) and injects the mapped span into recipient $B$'s English prompt (`Operation: [INJECTED DE VECTOR]`). Graded with a **strict final-number parser** (`0.0 %` operand-echo on counterfactual swaps); raw JSONs in [`results/h45_cross_lingual/`](results/h45_cross_lingual/).

| Donor (DE) → Recipient (EN) (`N = 200`) | Donor Native `DE` | Recip. Native `EN` | **`EN-only` (`0 %` DE in Fit)** `Transfer / Swap` (`orig` in Swap) | `Bilingual Held-Out` `Transfer / Swap` | `Bilingual Calibrated` `Transfer / Swap` (`orig` in Swap) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3-1.7B → Mistral-7B`** (`Drop-PC1`, `BPE→SP`) | **`99.0 %`** | `78.0 %` | **`75.5 %` / `75.5 %`** (`0.0 %`) | `5.5 %` / `5.5 %` | `72.5 %` / `72.5 %` (`0.5 %`) |
| **`Qwen3-14B → Mistral-7B`** (`Drop-PC1`, `14B→7B`) | **`92.5 %`** | `78.0 %` | **`68.5 %` / `65.5 %`** (`1.0 %`) | `27.5 %` / `31.5 %` | `72.5 %` / `67.5 %` (`0.5 %`) |
| **`Phi-3.5 → Qwen3-1.7B`** (`Drop-PC1`, `SP→BPE`) | `82.0 %` | `94.5 %` | **`63.0 %` / `57.5 %`** (`2.0 %`) | `3.0 %` / `5.0 %` | **`80.0 %` / `78.5 %`** (`0.0 %`) |
| **`Mistral-7B → Qwen3-1.7B`** (raw, `SP→BPE`) | `76.0 %` | `94.5 %` | `26.0 %` / `24.0 %` (`9.0 %`) | `10.5 %` / `13.0 %` | **`86.5 %` / `82.5 %`** (`0.0 %`) |
| **`SmolLM2-1.7B → Qwen3-1.7B`** (`Drop-PC1`, EN control) | `52.5 %` | `94.5 %` | `16.0 %` / `12.5 %` (`16.5 %`) | `24.5 %` / `21.0 %` | **`81.0 %` / `78.5 %`** (`0.0 %`) |

- **Zero-cross interlingual geometry (`EN-only`, `0 %` German in fit):** On strongly multilingual donors (`Qwen3-1.7B`, `Qwen3-14B`, `Phi-3.5`), an alignment fit **solely on English anchors** transfers non-cognate German operators directly into an English recipient across incompatible tokenizers (`Qwen3-1.7B → Mistral-7B`: **`75.5 %`** transfer / **`75.5 %`** counterfactual swap = `96.8 %` of Mistral's native English ceiling, `0.0 %` old operator).
- **Donor-competence control & bilingual dictionary recovery:** Donors with weaker native German (`Mistral-7B` `76 %`, `SmolLM2` `52.5 %`) fail `EN-only` (`26.0 %` / `16.0 %`), yet all 5 pairs jump to **`72.5–86.5 %`** (`67.5–82.5 %` swap, `0.0–0.5 %` old operator) once calibrated with a bilingual Data Dictionary (`bilingual_calibrated`).
- **Falsification of small bilingual held-out dictionaries (`3.0–27.5 %`):** Fitting on 64 general `DE → EN` word pairs *excluding* the test operators underperforms the clean monolingual `EN-only` rotation across every multilingual donor (skewing unseen terms toward nearby training pairs, e.g. `größte Zahl` pulled toward `kleinste Zahl → smallest`).

---

## True 2-Hop Compositional Reasoning (`H46`: `t = OP1(x, y); result = OP2(t, z)`, `N = 200`)

<p align="center">
  <img src="assets/h46_multihop_reasoning.png" width="98%" alt="2-Hop Compositional Reasoning with Independent Hop-1, Hop-2, and Both-Hop Causal Swaps (H46)" />
</p>

Directly addressing the p. 8 limitation of *Plato's Key* (*"single-hop factual recall at a single entity token, rather than multi-hop reasoning"*), two independent operator spans (`OP1` and `OP2`) are injected simultaneously from donor $A$ into recipient $B$'s `L1` (`x, y, z` chosen so all 4 outcomes—original, swap Hop 1 only, swap Hop 2 only, swap both—are **pairwise distinct**, guaranteeing `0 %` accidental overlap; strict final-number grading; raw JSONs in [`results/h46_multihop/`](results/h46_multihop/)).

| Donor → Recipient (`N = 200`) | Method | `val_cCos` | Native Baseline | **2-Hop Transfer** *(Ret.)* | **Swap Hop 1** *(`old`)* | **Swap Hop 2** *(`old`)* | **Swap Both** *(`old`)* |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Mistral-7B → Qwen3-1.7B`** (`SP→BPE`) | Raw `PlatosKey` | `0.7490` | `44.5 %` | **`53.5 %`** *(`120.2 %`)* | **`45.5 %`** (`9.5 %`) | **`47.5 %`** (`0.0 %`) | **`48.5 %`** (`0.0 %`) |
| **`Phi-3.5 → Qwen3-1.7B`** (`SP→BPE`) | Raw `PlatosKey` | `0.1428` | `44.5 %` | `5.0 %` *(`11.2 %`)* | `6.0 %` (`8.5 %`) | `6.0 %` (`5.0 %`) | `3.5 %` (`11.5 %`) |
| **`Phi-3.5 → Qwen3-1.7B`** (`SP→BPE`) | **`+ Drop-PC1`** | **`0.7792`** | `44.5 %` | **`53.0 %`** *(`119.1 %`)* | **`48.0 %`** (`8.0 %`) | **`45.5 %`** (`0.0 %`) | **`47.5 %`** (`0.0 %`) |
| **`SmolLM2-1.7B → Qwen3-1.7B`** (`BPE→BPE`) | **`+ Drop-PC1`** | **`0.8277`** | `44.5 %` | **`48.0 %`** *(`107.9 %`)* | **`43.0 %`** (`6.0 %`) | **`40.5 %`** (`0.5 %`) | **`43.5 %`** (`0.0 %`) |
| **`Qwen3-1.7B → Mistral-7B`** (`BPE→SP`) | **`+ Drop-PC1`** | **`0.7601`** | `29.0 %` | **`35.0 %`** *(`120.7 %`)* | **`32.5 %`** (`9.0 %`) | **`32.0 %`** (`0.5 %`) | **`31.0 %`** (`5.0 %`) |
| **`Qwen3-14B → Qwen3-1.7B`** (`14B→1.7B`) | **`+ Drop-PC1`** | **`0.7842`** | `44.5 %` | **`49.0 %`** *(`110.1 %`)* | **`46.0 %`** (`7.0 %`) | **`44.0 %`** (`0.0 %`) | **`47.5 %`** (`0.0 %`) |

- **Full compositional retention (`107.9–120.7 %`) across all 5 clean/deflated pairs:** Independent interventions on Hop 1 only, Hop 2 only, or both hops simultaneously steer the 2-step calculation deterministically (e.g. `35 - 104 = -69; -69 - 90 = -159`), collapsing old-answer accuracy to **`0.0 %`** on 4 of 5 pairs under dual swap.
- **`Drop-PC1` remains decisive in 2-hop composition:** Raw `Phi-3.5 → Qwen3` collapses to `5.0 %` (`3.5 %` dual swap) and jumps to **`53.0 %`** (`47.5 %` dual swap, `+44.0 pp`) with `Drop-PC1`.
- *(Honest baseline note: Under concise prompting, the frozen recipients themselves often skip Step 1 in text-only mode (`44.5 %` / `29.0 %` native); the slightly above-100 % transfer retention reflects injected states more frequently eliciting explicit `Step 1 ... Step 2 ...` scratchpad outputs rather than super-recipient arithmetic.)*

---

## Task & Causal Control Design

To eliminate positional and magnitude heuristics (which previously allowed 2-variable tasks to score `90–95 %` without reading variable names), each of the `N = 200` prompts contains **three variables with a numeric distractor** across 3 domains (`signal`, `textile`, `politics`), with randomized slot order and balanced distractor regimes (`largest = 67`, `middle = 67`, `smallest = 66`):

- **Two-Channel Injection:** Digits and syntax (`=18;`, `=145;`, `=1654.`) stay on the recipient's native embedding path (**Channel A**); only the semantic identifier spans (`config_slot`, `power_limit_w`, `sampling_rate_hz`, etc.) are extracted from donor layer `L16`, mapped into recipient layer `L1`, and injected via forward hook (**Channel B**).
- **Causal Counterfactual Swap (`--h34-null-control`):** Holding all numbers on Channel A and the question fixed, the 3 mapped identifier payloads on Channel B are **cyclically shifted** (`slot i-1 → slot i`). A model that truly reads the mapped variable names stops producing the original answer (**Null Control** drops to `0.5–1.5 %`) and instead computes the **new shifted difference** (e.g., `18 - 1654 = -1636` instead of `145 - 18 = 127`), verified by **Counterfactual Swap** accuracy (`67.0–76.5 %`).
- **Zero-Shot Unseen Holdout (`--h35-unseen-vars`):** Replaces all 9 calibrated identifiers with 9 unseen identifiers from 3 new domains (`aviation`, `botany`, `culinary`: `cabin_knot`, `wing_chord_mm`, `rudder_trim_deg`, `maple_trunk_mm`, `clover_stem_mm`, `acorn_yield_g`, `sourdough_crumb_g`, `kettle_brew_ml`, `skillet_roast_min`) verified to have `0 %` word and subword overlap with the `3,488` calibration anchors.
- **Implementation Note (SentencePiece Leading-Space Offset Pitfall):** SentencePiece (`Phi-3.5`, `Mistral-7B`) attaches leading spaces (`▁`) to the *following* word token. Naive sequential `str.find()` segmentation swallows the first token of subsequent variable slots and silently drops Variables 2 and 3. All `H34`–`H38` runs use exact `re.finditer()` character-span overlap (`max(t0, seg_start) < min(t1, seg_end)`), verified `3/3` on both tokenizers.

---

## Reproduction

**Tested Environment & Checkpoints**
- **Hardware:** Single **NVIDIA DGX Spark (GB10, 128 GB unified memory, `aarch64`)**. Peak memory is `~15–18 GB` (models are freed sequentially between donor/mid/recipient extraction in `bfloat16`), so all runs fit on a single `24 GB` GPU; with left-padded batched decoding (`--batch-size 50`), runtime is **`~1.5–4 min`** per `N = 200` run (including null control & counterfactual swap).
- **Software stack:** `Python 3.12.3`, `PyTorch 2.14.1+cu130`, `transformers 5.27.0`, `numpy 2.5.5`, `accelerate 1.16.0`, `safetensors 0.8.0`.
- **Models (HuggingFace IDs):** `mistralai/Mistral-7B-Instruct-v0.3`, `microsoft/Phi-3.5-mini-instruct`, `Qwen/Qwen3-1.7B`, `HuggingFaceTB/SmolLM2-1.7B-Instruct`.
- **Determinism & precision:** `bfloat16` model weights, `float64` SVD/Procrustes fits, greedy decoding (`do_sample=False`, `max_new_tokens=64`, `enable_thinking=False`, `attn_implementation="sdpa"`), task generation `seed = 42`, anchor construction & `90/10` validation split `rng = 123`.

```bash
pip install -r requirements.txt
export HF_TOKEN=your_huggingface_token   # required for gated mistralai/Mistral-7B-Instruct-v0.3
```

### 1. `Mistral-7B → Qwen3-1.7B` with Stanford's `PlatosKey` ($s_{\text{rms}}$) (`H36a` & `H36b`)
```bash
# Calibrated Data Dictionary (N = 200 + Counterfactual Swap)
python3 platos_key_downstream_bench.py \
  --src mistralai/Mistral-7B-Instruct-v0.3 --tgt Qwen/Qwen3-1.7B \
  --suite h20_level4 --device cuda --batch-size 50 --chat-wrap \
  --hidden-bridge 16:1 --two-channel --h31-mode three_var_select \
  --h32-semantic-fit --fit-method platos_key \
  --n-tasks 200 --seed 42 --only-l4 --h34-null-control \
  --json-out out_mistral_platos_key_calibrated.json

# Zero-Shot Unseen Identifiers (0% overlap, N = 200)
python3 platos_key_downstream_bench.py \
  --src mistralai/Mistral-7B-Instruct-v0.3 --tgt Qwen/Qwen3-1.7B \
  --suite h20_level4 --device cuda --batch-size 50 --chat-wrap \
  --hidden-bridge 16:1 --two-channel --h31-mode three_var_select \
  --h32-semantic-fit --fit-method platos_key \
  --n-tasks 200 --seed 42 --only-l4 --h34-null-control --h35-unseen-vars \
  --json-out out_mistral_platos_key_unseen.json
```

### 2. `Phi-3.5-mini → Qwen3-1.7B` with `PlatosKey + Drop-PC1` (`H38a` & `H38b`)
```bash
python3 platos_key_downstream_bench.py \
  --src microsoft/Phi-3.5-mini-instruct --tgt Qwen/Qwen3-1.7B \
  --suite h20_level4 --device cuda --batch-size 50 --chat-wrap \
  --hidden-bridge 16:1 --two-channel --h31-mode three_var_select \
  --h32-semantic-fit --fit-method platos_key_drop_pc1 \
  --n-tasks 200 --seed 42 --only-l4 --h34-null-control \
  --json-out out_phi35_drop_pc1_calibrated.json
```

Replace `--fit-method platos_key_drop_pc1` with `--fit-method ridge` or `--fit-method platos_key` (or `--fit-method platos_key_pca256`) to reproduce the remaining rows of the table.

### 3. Transitive Chaining $A \to B \to C$ Without Running $B$ (`H40`)
```bash
# Example: Mistral-7B -> Phi-3.5 (--mid-drop-pc1) -> Qwen3-1.7B (N = 200 + Counterfactual Swap)
python3 platos_key_downstream_bench.py \
  --src mistralai/Mistral-7B-Instruct-v0.3 \
  --mid-model microsoft/Phi-3.5-mini-instruct --mid-layer 16 --mid-drop-pc1 \
  --tgt Qwen/Qwen3-1.7B \
  --suite h20_level4 --device cuda --batch-size 50 --chat-wrap \
  --hidden-bridge 16:1 --two-channel --h31-mode three_var_select \
  --h32-semantic-fit --fit-method platos_key \
  --n-tasks 200 --seed 42 --only-l4 --h34-null-control \
  --json-out out_chain_mistral_phi35_qwen3.json
```

### 4. Layer Spectrum Scan, 14B Scale, Operator Transfer & Causal `PC1` Anatomy (`H41`–`H44`)
```bash
# H41a: Full layer spectrum scan (L0..L_max)
python3 platos_key_downstream_bench.py --device cuda --layer-spectrum-scan --src Qwen/Qwen3-1.7B --json-out out_scan_qwen3.json

# H42: 14B Scale Transfer (Qwen3-14B L20 -> Mistral-7B L1 with Drop-PC1, ~28 GB bfloat16)
python3 platos_key_downstream_bench.py \
  --src Qwen/Qwen3-14B --tgt mistralai/Mistral-7B-Instruct-v0.3 \
  --suite h20_level4 --device cuda --batch-size 50 --chat-wrap \
  --hidden-bridge 20:1 --two-channel --h31-mode three_var_select \
  --h32-semantic-fit --fit-method platos_key_drop_pc1 --drop-pc-k 1 \
  --n-tasks 200 --seed 42 --only-l4 --h34-null-control --json-out out_14b_to_mistral_drop1.json

# H43: Causal Operator Transfer (addition / subtraction / maximum, N = 200)
python3 platos_key_downstream_bench.py \
  --src microsoft/Phi-3.5-mini-instruct --tgt Qwen/Qwen3-1.7B \
  --device cuda --batch-size 50 --chat-wrap --hidden-bridge 16:1 \
  --h43-op-transfer --fit-method platos_key_drop_pc1 --drop-pc-k 1 \
  --n-tasks 200 --seed 42 --json-out out_h43_phi35_to_qwen3_drop1.json

# H44: PC1 Neuron/Position Anatomy & Causal Internal Ablation (pos0 vs. pos>0, N = 100)
python3 platos_key_downstream_bench.py \
  --src Qwen/Qwen3-1.7B --device cuda --batch-size 50 --chat-wrap \
  --h44-pc1-anatomy --onset-layer 3 --probe-layer 16 --n-tasks 100 --seed 42 \
  --json-out out_h44_qwen3.json

# H45: Cross-Lingual DE -> EN Non-Cognate Operator Transfer (0% German EN-only vs. Bilingual, N = 200)
python3 platos_key_downstream_bench.py \
  --src Qwen/Qwen3-1.7B --tgt mistralai/Mistral-7B-Instruct-v0.3 \
  --device cuda --batch-size 50 --chat-wrap --hidden-bridge 16:1 \
  --h45-cross-lingual --fit-method platos_key_drop_pc1 --drop-pc-k 1 \
  --n-tasks 200 --seed 42 --json-out out_h45_qwen3_to_mistral.json

# H46: True 2-Hop Compositional Reasoning OP2(OP1(x, y), z) (N = 200)
python3 platos_key_downstream_bench.py \
  --src microsoft/Phi-3.5-mini-instruct --tgt Qwen/Qwen3-1.7B \
  --device cuda --batch-size 50 --chat-wrap --hidden-bridge 16:1 \
  --h46-multihop --fit-method platos_key_drop_pc1 --drop-pc-k 1 \
  --n-tasks 200 --seed 42 --json-out out_h46_phi35_to_qwen3_drop1.json
```

---

## Architectural Takeaway: Domain-Driven Design (DDD), Data Dictionary & Near-Orthogonal Anchors

The sharp contrast between calibrated binding (`62.5–75.0 %`, counterfactual swap `67.0–76.5 %`) and zero-shot unseen identifiers (`4.0–8.0 %`) points to a concrete systems-engineering hypothesis borrowed from **Domain-Driven Design (DDD)**:

- **Unbounded natural language** forms an open subword event space where ambiguous surface forms collide (`subspace overlap = 1.0` for raw homonyms) and cross-tokenizer linear/orthogonal maps break down on unseen identifiers.
- **Disambiguated DDD identifiers as a coordinate frame:** Replacing ambiguous raw words with unambiguous **Data Dictionary / Ubiquitous Language** identifiers across distinct bounded contexts (`signal`, `textile`, `politics`) drops measured subspace overlap to **`0.023–0.040`** (`Qwen3-1.7B`, `--suite h17_ddd`), yielding a **near-orthogonal anchor basis** in the high-dimensional latent (Hilbert) representation space on which `PlatosKey` fits the rigid rotation $R = UV^T$.
- **Two-channel separation:** Pairing these calibrated domain-identifier anchors (Channel B) with exact typed **Value Objects** (numbers/operators on Channel A) turns linear hidden-state transfer into a fast, gradient-free **bounded-context interface** rather than an open-vocabulary free-text translator.

---

## Scope & Limitations

- Evaluated across four instruct model families (`Mistral-7B-Instruct-v0.3`, `Phi-3.5-mini-instruct`, `Qwen/Qwen3-1.7B`, `HuggingFaceTB/SmolLM2-1.7B-Instruct`) covering a full 3×3 matrix + 4th donor + all 6 ordered triples on 3-variable arithmetic binding (`N = 200`, `seed = 42`). `Phi-3.5` is noticeably noisier as a *recipient* (`53.5 %` within-model) than `Qwen3` or `Mistral`, and the narrow-width chain `Mistral (4096) → Qwen3 (2048) → Phi-3.5 (3072)` degrades to `14.5 %`.
- `Drop-PC1` removes the single leading variance direction of `X_c` (`W = s_rms * (I - v1^T v1) R`); models with multiple massive outlier axes may require general top-$k$ deflation or mild whitening.
- All experiments were executed on a single **NVIDIA DGX Spark (GB10)** (`bfloat16` weights, `float64` SVD).

---

<details>
<summary><strong>Earlier Exploratory Series (H16–H31a): Hypotheses Tested, Layer-0 Wall (4×4 Matrices), and Self-Falsification of H30</strong></summary>

<br>

Prior to the `N = 200` series (`H31b`–`H38`), explicit falsification hypotheses were tested first at **Layer 0** across full 4×4 cross-family matrices (`H16`–`H20`, `Qwen3-1.7B`, `SmolLM2-1.7B`, `Phi-3.5-mini`, `Mistral-7B`, NVIDIA GB10, `bfloat16`, `enable_thinking=False`) and then across the **Layer-0 → Hidden-Layer transition (`H21`–`H31a`)**. Both positive and falsified hypotheses are reported below:

| ID | Tested Hypothesis | Popper Verdict & Measured Result |
| :--- | :--- | :--- |
| **`H16`** | Linear Layer-0 (`embed_tokens`) transfer generalizes across all 16 directed model pairs (`50` Math/Physics/C + `50` Telemetry tasks). | **Falsified across incompatible tokenizers:** Strong diagonals (`68–92 %` MPC, `89.6–100 %` Tel) and partial `SmolLM2 → Qwen3` (`24 %` MPC), but `0–4 %` MPC / `0 %` Tel across all `SentencePiece ↔ BPE` pairs. |
| **`H17a`** | Renaming ambiguous homonyms into unambiguous **DDD + Data Dictionary** identifiers reduces subspace overlap and improves transfer. | **Corroborated (diagonals & compatible BPE):** Subspace overlap dropped `1.0 → 0.023–0.040`; diagonals rose `50.0 % → 71.7 %` (`+21.7 pp`); `SmolLM2 → Qwen3` jumped `0 % → 40.0 %` (`6/15`); `SentencePiece ↔ BPE` remained `0 %` at Layer 0. |
| **`H17b`** | Simple Data Dictionary renaming also resolves **systematic polysemy** (overlapping sense facets like spec vs. runtime instance). | **Falsified:** Diagonals dipped (`43.3 % → 38.3 %`, `-5.0 pp`); `SmolLM2 → Qwen3` reached only `26.7 %` (`4/15`), showing polysemy is structurally harder than homonymy. |
| **`H18`** | Post-training (`-Instruct` / RLHF) distorts Layer-0 geometry and explains the off-diagonal collapse (3×3 Base vs. Instruct matrix). | **Falsified for geometry:** Base vs. Instruct Layer-0 `fit_cos` differed by `< 0.005` (the wall comes from pretraining/tokenizer mismatch, not RLHF); without instruct tuning, structured context prompts dropped to `0/15`. |
| **`H19`** | Cross-model accuracy rises monotonically with interface formalization: `Prose (S0) < DDD + Data Dictionary (S1) < C-Code (S2)`. | **Strict monotonicity falsified (inverted U):** On `SmolLM2 → Qwen3`, accuracy peaked at **DDD (`46.7 %`)** and fell back to `13.3 %` on both prose and C-code (punctuation/subword fragmentation hurt C syntax). |
| **`H20`** | Adding deterministic **Level-4 Context-Map barriers** (slot/role invariants + loop-free topology) removes cross-context value leakage. | **Corroborated (within BPE & diagonals):** `SmolLM2 → Qwen3` doubled (`40 % → 80 %`), `Phi-3.5`/`Mistral` diagonals jumped `45 % → 95 %`, and **`64/64` (`100 %`)** trap tasks were blocked (vs. `35/64` hallucinated under `L1`). Still `0 %` across `SentencePiece ↔ BPE` at Layer 0. |
| **`H21`–`H23`** | Layer-0 mean-centering (`H21`), donor layer sweep `L0..L12 → L0` (`H22`), or `100×` digit/symbol weighting into `L0` (`H23`) overcomes the `SentencePiece ↔ BPE` wall. | **All three falsified (`0/20`):** No linear map targeting `L_tgt = 0` crosses the `SentencePiece ↔ BPE` boundary (`Phi-3.5` / `Mistral` → `Qwen3`). |
| **`H24`–`H29`** | Hidden-to-hidden bridges (`L16 → L14`, `L16 → L2`, `L16 → L1`, token interleaving `K = 2`, and `4,296` contextualized anchors) transfer full numeric + semantic prompts directly. | **Partially corroborated / ceiling mapped:** `L16 → L1` broke the `0/20` wall (`25–30 %`, real arithmetic), while `K = 2` interleaving failed (`0/20`, duplicated digits). Even at `Cos = 0.985` (`H29`), single-digit drift (`2594 → 2599`, `4 → 43`) capped single-channel accuracy at `25–30 %`. |
| **`H30` → `H31a/b`** | Two-channel separation (native digits/operators on Channel A, `L16 → L1` semantics on Channel B) solves 2-variable arithmetic (`H30`: **`90–95 %`**) — stress-tested by swapping variable order (`H31a`) and adding a 3rd distractor variable (`H31b`). | **`H30` self-falsified as a 2-number heuristic:** Swapping order (`H31a`) still scored `60–70 %` via *"large minus small"*, but adding a 3rd distractor (`H31b`) collapsed uncentered `L16 → L1` to **`0–20 %`** (`5.5–8.0 %` at `N = 200`), directly motivating the centered `H34`–`H38` causal counterfactual protocol. |

<p align="center">
  <img src="assets/h16_h20_layer0_overview.png" width="98%" alt="Earlier Layer-0 4x4 Cross-Family Transfer Series (H16-H20)" />
</p>

</details>

---

## Citation & License

If you reference these results or the `Drop-PC1` outlier-deflation ablation:

```bibtex
@misc{jasari2026platoskeybinding,
  title={Plato's Key Beyond Factual Recall: Cross-Tokenizer Variable Binding, Rank-1 Outlier Deflation, and the Zero-Shot Boundary},
  author={Asvet Jasari},
  year={2026},
  url={https://github.com/AsvetJasari/platos-key-cross-tokenizer-binding}
}
```

Built as an empirical follow-up to:
> Vivien Cheng, Jerry Liu, Stuart H. Sul, Yasa Baig, Morris Yau, Christopher Ré (2026). *Plato's Key: The Shared Geometry of Language Models*. https://github.com/HazyResearch/platos-key

Author: Asvet Jasari (Faculty of Engineering, Kiel University / CAU Kiel — independent empirical study).  
Released under the [MIT License](LICENSE).
