<p align="right"><a href="README.md">English</a> | <strong>Deutsch</strong></p>

# Plato's Key jenseits von Faktenabruf: Cross-Tokenizer-Variablenbindung, Rank-1-Ausreißer-Deflation und die Zero-Shot-Grenze

<p align="center">
  <img src="assets/summary_h31_h38.png" width="98%" alt="Cross-Tokenizer-Variablenbindung und Phi-3.5 Rank-1-Ausreißer-Spike (H31b–H38)" />
</p>

Unabhängige empirische Folgestudie (`28.11.–22.12.2026`; Falsifikationsreihe `H1`–`H46`) zu Stanford Hazy Researchs [Plato's Key: The Shared Geometry of Language Models](https://github.com/HazyResearch/platos-key) (Cheng, Liu, Sul, Baig, Yau und Ré, 2026).

Ausgehend von der Frage, wie weit sich gradientenfreier Hidden-State-Transfer *über einzelnen Faktenabruf hinaus* auf strukturierte Rechenaufgaben anwenden lässt, prüft dieses Repository **Cross-Tokenizer-Multi-Variable-Binding** (`SentencePiece L16 → BPE L1`) unter harten kausalen Counterfactual-Kontrollen (`N = 200`, `seed = 42`) — im direkten Vergleich zwischen zentrierter Ridge-Regression und Stanfords exakter **`PlatosKey`**-Abbildung (Gl. 1, semi-orthogonales Procrustes in `float64` mit Frobenius-RMS-Skala $s_{\text{rms}} = \|Y_c\|_F / \|X_c\|_F$).

---

## Die Idee in einfacher Sprache

Stell dir vor, jedes Sprachmodell trägt im Kopf eine **dreidimensionale Wolke aus Stecknadeln** — jede Stecknadel steht für ein Wort oder einen Variablennamen (`power_limit_w`, `config_slot`, `quorum_seats`). Zwei verschiedene Modelle haben ihre Stecknadel-Wolken völlig unabhängig voneinander aufgebaut und zerschneiden Wörter außerdem in unterschiedliche Stücke (fremde Tokenizer).

Die Frage ist schlicht: **Kann man die Stecknadel-Wolke aus Modell A herausnehmen, sie als Ganzes starr drehen und auf die passende Größe skalieren, sie direkt in den Kopf von Modell B einsetzen — und Modell B damit eine 3-Variablen-Rechenaufgabe mit Ablenkungszahl lösen lassen?**

Wenn man das tatsächlich misst, passieren vier konkrete mechanische Dinge:

1. **`Mistral-7B → Qwen3` verhält sich wie zwei starre Drahtmodelle (`75,0 %`):** Die Wolken von `Mistral-7B` und `Qwen3` haben nahezu dieselbe starre Form — nur verdreht und anders skaliert. Stanfords starre Drehung (`PlatosKey`) richtet sie sauber aufeinander aus, ohne einzelne Drähte zu verbiegen, schlägt Ridge-Regression (`68,5 %`) und folgt vertauschten Variablennamen sogar in **`76,5 %`** der Fälle (Null-Kontrolle `1,5 %`).
2. **`Phi-3.5` wird von einer einzigen riesigen Nadel geblendet (`2,0 %` → `62,5 %`):** In `Phi-3.5` stecken **`99,82 %`** der gesamten zentrierten Energie in **einer einzigen Ausreißer-Richtung** (`PC1`, `91,6×` größer als jede andere Achse). Diese einzelne Nadel übersteuert den globalen Größen-Regler ($s_{\text{rms}}$) von `PlatosKey` und drückt alle echten Wort-Richtungen ins Rauschen (`2,0 %`). Schneidet man **exakt diese eine Dimension** aus `3.072` heraus und wendet Stanfords starre Drehung unverändert an, springt die Genauigkeit auf **`62,5 %`** (`67,0 %` beim Vertauschungs-Test).
3. **Warum völlig ungesehene Wörter dennoch scheitern (`4,0–8,0 %`):** Für bekannte Fachbegriffe aus einem gemeinsamen kalibrierten Wörterbuch landen die gedrehten Wortteile sauber in den Ziel-Taschen von `Qwen3`. Bei völlig neuen Wörtern (`0 %` Überlappung) landen inkompatible Silbenzerlegungen *zwischen* den Taschen — und werden zu Rauschen, egal ob man Ridge oder starre Rotation nutzt.
4. **Die praktische Schlussfolgerung:** Man sollte keinen unbegrenzten Freitext durch eine lineare Brücke schieben. Trennt man exakte Zahlen/Operatoren (**Value Objects**) von einem endlich definierten, eindeutigen **Data Dictionary** (**Domain-Driven Design**), spannen diese Anker ein sauberes, nahezu orthogonales Koordinatensystem zwischen den Modellen auf.

---

## Zentrale Ergebnisse

1. **Anisotropie-Falle (`H31b` vs. `H34` / `H36`):** Eine unzentrierte lineare `L16 → L1`-Brücke liefert täuschend hohen Roh-Cosinus (`0,985`), fällt bei 3-Variablen-Bindung mit Distraktor aber auf **`5,5–8,0 %`** ein. Mean-Centering + Wort-/Bezeichner-End-Anker heben die kausale Bindung um **`+61` bis `+69` Prozentpunkte**.
2. **Starre Rotation (`PlatosKey` $s_{\text{rms}}$) schlägt Ridge bei wohlkonditionierter Geometrie (`H36`):** Auf `Mistral-7B-Instruct-v0.3 (L16) → Qwen3-1.7B (L1)` (`SentencePiece → BPE`) erreicht Stanfords unverändertes **`PlatosKey`** (`s_rms`, `float64`) **`75,0 %`** (`150/200`) Trefferquote, **`1,5 %`** (`3/200`) zyklisch verschobene Null-Kontrolle und **`76,5 %`** (`153/200`) kausalen Counterfactual-Swap — und übertrifft zentriertes Ridge (`68,5 %` / Swap `51,0 %`) trotz niedrigerem `val_cCos` (`0,7318` vs. `0,9342`).
3. **Chirurgische Rank-1-Deflation rettet `Phi-3.5` von `2,0 %` auf `62,5 %` (`H37` + `H38`):** Rohes `PlatosKey` kollabiert auf `Phi-3.5-mini-instruct → Qwen3-1.7B` (`2,0 %` auf `L16`, `0/20` über `L8/L10/L12` und `0/20` mit `PCAProcrustes(256)`). Die Spektrum-Diagnose lokalisiert eine einzelne Ausreißer-Achse (`PC1`: `99,82 %` Varianz, $\sigma_1 = 60.835{,}7$ vs. $\sigma_2 = 664{,}4$, Faktor `91,6×`; `r90 = 1` vs. `Mistral-7B` `r90 = 249` — direkter Bezug zu `OutlierRowsError` in `HazyResearch/platos-key/src/platos_key/maps.py`). Das Herausprojizieren von **nur `PC1`** ($X_{\text{defl}} = X_c(I - v_1^T v_1)$) vor unverändertem `PlatosKey` hebt `Phi-3.5 → Qwen3` auf **`62,5 %`** (`+60,5 pp`), senkt die Null-Kontrolle auf **`1,0 %`** und steigert den Counterfactual-Swap auf **`67,0 %`** (`+62,0 pp`).
4. **Methoden-invariante Zero-Shot-Grenze (`H35` / `H36b` / `H38b`):** Auf 9 komplett ungesehenen Bezeichnern aus 3 neuen Domänen (`0 %` Wort- und Teilwort-Überlappung zu den `3.488` Ankern, identische Zahlen/Permutationen via `seed = 42`) fallen **alle** Methoden und **beide** Modelle auf **`4,0–8,0 %`** zurück.
5. **4-Familien-Allgemeinheit des Rank-1-Ausreißers, Zwei-Wege-Symmetrie & Transitives Chaining (`H39`–`H40`):** Über **4 Instruct-Familien** (`Mistral-7B`, `Phi-3.5-mini`, `Qwen3-1.7B`, `SmolLM2-1.7B`) zeigen **3 von 4** (`Phi-3.5` `99,82 %`, `Qwen3` `99,77 %`, `SmolLM2` `99,87 %`) exakt denselben `r90 = 1`-`PC1`-Spike in `L16` — selbst **innerhalb desselben Modells** (`Qwen3 → Qwen3`: `5,0 % → 63,5 %`) — und springen mit `Drop-PC1` um **`+46` bis `+80 pp`** (`SmolLM2 → Qwen3`: `3,5 % → 83,5 %` = `131,5 %` Retention; Rückrichtung `Qwen3 → Mistral`: `0,0 % → 75,5 %` = `114,4 %` Retention). Analytisches Chaining $f_{BC} \circ f_{AB}$ ohne Ausführung von $B$ behält **`96,7–122,2 %`** auf **5 von 6** Tripeln (saubere Falsifikation beim Engpass `Mistral 4096 → Qwen3 2048 → Phi-3.5 3072`: `14,5 %`).

---

## Experiment- / Hypothesen-IDs (`H31b`–`H38`)

Die Kennungen `H31b`–`H38` sind fortlaufende Falsifikations-Hypothesen aus dem gesamten Labor-Protokoll, unverändert übernommen, damit sie 1:1 zu den Dateinamen in [`results/`](results/) und den CLI-Flags in [`platos_key_downstream_bench.py`](platos_key_downstream_bench.py) passen:

- **`H31b`** — Unzentrierte `L16 → L1`-Brücke (Anisotropie-Kontrolle: hoher Roh-Cosinus `0,985`, niedrige reale Bindung).
- **`H33`** — 1-Token-End-Pooling auf Kanal B (`Centered Ridge`, `results/h34_fixed/`).
- **`H34`** — Zentrierte semantische Brücke (`Centered Ridge`) mit randomisierten 3-Variablen-Distraktor-Regimes und zyklisch verschobenem Counterfactual-Swap (`N = 200`).
- **`H35`** — Zero-Shot-Unseen-Identifier-Holdout (`0 %` Überlappung zu den `3.488` Ankern, `Centered Ridge`, `N = 200`).
- **`H36`** — Direktvergleich mit Stanfords exaktem `PlatosKey` ($s_{\text{rms}}$, `float64`) auf `H34` (`H36a`) und `H35` (`H36b`).
- **`H37`** — Schicht-Sweep (`L8`, `L10`, `L12`, `L16`), `PCAProcrustes(rank=256)` und Singulärwert-Diagnose für den `Phi-3.5`-Kollaps.
- **`H38`** — Chirurgische 1-Dimensions-Deflation (`Drop-PC1`) vor unverändertem `PlatosKey` ($s_{\text{rms}}$) auf `H34` (`H38a`) und `H35` (`H38b`).
- **`H39`** — Volle 3×3-Retention-Matrix (`Mistral-7B`, `Phi-3.5-mini`, `Qwen3-1.7B`, inkl. Rückrichtung `BPE → SentencePiece`) plus 4. Instruct-Familie `SmolLM2-1.7B-Instruct` (`results/h39_h40/`).
- **`H40`** — Transitives Chaining $f_{BC} \circ f_{AB}$ (`--mid-model` / `--mid-drop-pc1`) über alle 6 geordneten Tripel ohne Ausführung von Modell $B$ (`results/h39_h40/`).
- **`H41`** — Schicht-Scan `L0..L_max` über Base- & Instruct-Modelle (`H41a`) + Top-$k$-Deflation-Sweep `k = 2, 5, 10` (`H41b`, `results/h41_h44/`).
- **`H42`** — `8×`-Skalierungstest auf `Qwen/Qwen3-14B` (`d = 5120`, `L20 → L1` in `Qwen3-1.7B` und `Mistral-7B`, `N = 200`, `results/h41_h44/`).
- **`H43`** — Kausaler Operator-/Verb-Transfer (`addition` / `subtraction` / `maximum`, `N = 200`, `results/h41_h44/`).
- **`H44`** — Mechanistische `PC1`-Anatomie (Neuron-Koordinaten, Position-0-Konzentration, Residual-Persistenz) + kausale interne Ablation (`pos0` vs. `pos>0` an `L_onset` und `L16`, `N = 100`, `results/h41_h44/`).
- **`H45`** — Cross-Lingual `Deutsch → Englisch` Transfer auf nicht-kognaten Operatoren (`zusammenzählen`, `abziehen`, `größte Zahl`): `EN-only` (`0 %` Deutsch im Fit) vs. `Bilingual Held-Out` vs. `Bilingual Calibrated` (`N = 200`, strenger Endzahl-Parser, `results/h45_cross_lingual/`).
- **`H46`** — Echtes 2-Hop-Compositional-Reasoning `t = OP1(x, y); result = OP2(t, z)` mit gleichzeitiger Injektion zweier Operator-Stecker und unabhängigen Hop-1-, Hop-2- und Doppel-Swaps (`0 %` Zufalls-Überlappung, `N = 200`, `results/h46_multihop/`).

---

## Hauptergebnisse (`N = 200`, `seed = 42`, `SentencePiece L16 → BPE L1`)

Alle Modelle liefen in `bfloat16` (`enable_thinking=False`, `attn_implementation="sdpa"`, `torch.no_grad()`); alle SVD-/Procrustes-Fits liefen in `float64` auf `3.488` Bezeichner-/Wort-End-Ankern. Sämtliche Roh-JSONs liegen in [`results/`](results/).

| Quelle → Ziel (`L16 → L1`) | Methode | `val_cCos` | Kalibriert (`H34`) | Null-Kontrolle | Counterfactual-Swap | Zero-Shot Unseen (`H35`, `0 %`) | Unseen Null |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Mistral-7B → Qwen3-1.7B`** | Unzentriertes Ridge (`H31b`) | `0,9843` *(roh)* | `11/200` (`5,5 %`) | – | – | – | – |
| **`Mistral-7B → Qwen3-1.7B`** | Zentriertes Ridge (`H34`/`H35`) | `0,9342` | `137/200` (`68,5 %`) | `8/200` (`4,0 %`) | `102/200` (`51,0 %`) | `16/200` (`8,0 %`) | `5/200` (`2,5 %`) |
| **`Mistral-7B → Qwen3-1.7B`** | **`PlatosKey` ($s_{\text{rms}}$)** (`H36`) | `0,7318` | **`150/200` (`75,0 %`)**<br>`[68,6 %, 80,5 %]` | **`3/200` (`1,5 %`)**<br>`[0,5 %, 4,3 %]` | **`153/200` (`76,5 %`)**<br>`[70,2 %, 81,8 %]` | **`12/200` (`6,0 %`)**<br>`[3,5 %, 10,2 %]` | `6/200` (`3,0 %`) |
| **`Phi-3.5-mini → Qwen3-1.7B`** | Unzentriertes Ridge (`H31b`) | `0,9851` *(roh)* | `16/200` (`8,0 %`) | – | – | – | – |
| **`Phi-3.5-mini → Qwen3-1.7B`** | Zentriertes Ridge (`H34`/`H35`) | `0,9288` | **`138/200` (`69,0 %`)** | `1/200` (`0,5 %`) | `131/200` (`65,5 %`) | `15/200` (`7,5 %`) | `7/200` (`3,5 %`) |
| **`Phi-3.5-mini → Qwen3-1.7B`** | `PlatosKey` ($s_{\text{rms}}$) roh (`H36`) | `0,1988` | `4/200` (`2,0 %`) | `17/200` (`8,5 %`) | `10/200` (`5,0 %`) | `11/200` (`5,5 %`) | `6/200` (`3,0 %`) |
| **`Phi-3.5-mini → Qwen3-1.7B`** | **`PlatosKey` + `Drop-PC1`** (`H38`) | `0,7718` | **`125/200` (`62,5 %`)**<br>`[55,6 %, 68,9 %]` | **`2/200` (`1,0 %`)**<br>`[0,3 %, 3,6 %]` | **`134/200` (`67,0 %`)**<br>`[60,2 %, 73,1 %]` | **`8/200` (`4,0 %`)**<br>`[2,0 %, 7,7 %]` | `12/200` (`6,0 %`) |

*(Klammern zeigen 95%-Wilson-Konfidenzintervalle. Unter `H33` 1-Token-End-Pooling trägt bereits ein einziger End-Token pro Bezeichner `56,0 %` auf `Phi-3.5 → Qwen3` und `62,5 %` auf `Mistral-7B → Qwen3`; siehe [`results/h34_fixed/`](results/h34_fixed/).)*

### Spektrum-Kontrast zur Ursache des `Phi-3.5`-Kollapses (`H37`, `N = 20`)

| Modell, Schicht & Methode (`X_c`, `3.488` Anker) | `top1_var` | `r90` *(Rang 90 %)* | $\sigma_1 / \sigma_{50}$ | $\sigma_1 / \sigma_{256}$ | `val_cCos` | `L4` (`N = 20`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Phi-3.5` `L8 → L1` (`platos_key`) | `99,94 %` | `1` | `725,4` | `2.147,9` | `0,1329` | `0/20` (`0 %`) |
| `Phi-3.5` `L10 → L1` (`platos_key`) | `99,92 %` | `1` | `587,6` | `1.723,0` | `0,1494` | `0/20` (`0 %`) |
| `Phi-3.5` `L12 → L1` (`platos_key`) | `99,89 %` | `1` | `499,8` | `1.477,6` | `0,1637` | `0/20` (`0 %`) |
| `Phi-3.5` `L10 → L1` (`platos_key_pca256`) | `99,92 %` | `1` | `587,6` | `1.723,0` | `0,1421` | `0/20` (`0 %`) |
| `Phi-3.5` `L16 → L1` (`platos_key_pca256`) | `99,82 %` | `1` | `378,9` | `1.209,4` | `0,1890` | `0/20` (`0 %`) |
| **`Phi-3.5` `L16 → L1` (`platos_key_drop_pc1`)** | *(PC1 entfernt)* | – | – | – | **`0,7718`** | **`13/20` (`65 %`)** |
| **`Mistral-7B` `L16 → L1` (`platos_key`)** | **`10,59 %`** | **`249`** | **`5,54`** | **`17,80`** | **`0,7318`** | **`10/20` (`50 %`)** |

---

## Erweiterung (`H39`–`H40`): 4-Familien-Retention-Matrix & Transitives Chaining (`N = 200`, `seed = 42`)

<p align="center">
  <img src="assets/h39_h40_matrix_and_chaining.png" width="98%" alt="4-Familien Rank-1-Deflation, Retention-Matrix (H39) und Transitives Chaining A->B->C (H40)" />
</p>

Direkt analog zu **Figure 7** (Retention gegen Within-Model) und **Abschnitt 4.2 / Tabelle 5** (Multi-Hop-Chaining ohne Ausführung von $B$) aus *Plato's Key* liegen alle 20 Roh-JSONs unter [`results/h39_h40/`](results/h39_h40/):

- **`H39` (4-Familien-Allgemeinheit & Zwei-Wege-Symmetrie):** `SmolLM2 → Qwen3` springt von **`3,5 %` auf `83,5 %`** (`131,5 %` Retention, Null `0,5 %`, Swap `68,0 %`), die Rückrichtung `Qwen3 → Mistral` (`BPE → SentencePiece`) von **`0,0 %` auf `75,5 %`** (`114,4 %` Retention, Swap-Retention `103,2 %` vs. `Mistral → Mistral` `66,0 %` / Swap `31,5 %`), `Phi-3.5 → Mistral` von **`0,5 %` auf `69,5 %`** (`105,3 %` Retention) — und selbst Within-Model bricht ohne `Drop-PC1` ein (`Qwen3 → Qwen3`: `5,0 % → 63,5 %`, `Phi-3.5 → Phi-3.5`: `7,5 % → 53,5 %`). Als Empfänger hat `Phi-3.5` ein sauberes `L1`-Spektrum (`r90 = 60`), aber eine niedrigere Gesamt-Obergrenze (`Mistral → Phi-3.5`: `39,0 %` = `72,9 %` Retention; `Qwen3 → Phi-3.5`: `27,0 %` = `50,5 %` Retention).
- **`H40` (alle 6 Tripel $A \to B \to C$ ohne $B$):** **5 von 6 Tripeln** halten **`96,7–122,2 %`** der direkten $A \to C$-Leistung (`Phi-3.5 → Mistral → Qwen3`: `67,5 %` = `108,0 %`; `Qwen3 → Phi-3.5 → Mistral`: `75,0 %` = `99,3 %`; `Phi-3.5 → Qwen3 → Mistral`: `67,5 %` = `97,1 %`; `Mistral → Phi-3.5 (--mid-drop-pc1) → Qwen3`: `72,5 %`, Swap **`70,5 %` = `+14,5 pp`** ggü. roh `56,0 %`). Nur das schmale Engpass-Tripel `Mistral (4096) → Qwen3 (2048) → Phi-3.5 (3072)` fällt als saubere Falsifikation auf **`14,5 %`** (`37,2 %` von direkt `39,0 %`).

---

## Mechanistische Ursache, 14B-Skala & Operator-Transfer (`H41`–`H44`)

<p align="center">
  <img src="assets/h41_h44_pc1_anatomy_scale_ops.png" width="98%" alt="Pretraining PC1-Ursprung (H41a/H42), 14B-Skala & kausaler Operator-Transfer (H42/H43) und kausale pos0 vs pos>0 Ablation (H44b)" />
</p>

Sämtliche `31` Roh-JSONs zu `H41`–`H44` liegen unter [`results/h41_h44/`](results/h41_h44/):

- **`H41a` (Pretraining-Ursprung über alle 4 Familien inkl. `Mistral`):** Alle 8 getesteten Modelle (Base, Instruct und `Qwen3-14B`) zünden den `r90 = 1`-Sprung in einer einzigen frühen Pretraining-Schicht — Base und Instruct jeweils auf **exakt derselben Schicht** (`Mistral L02`, `Phi-3.5 L03`, `Qwen3-1.7B L03`, `Qwen3-14B L07`, `SmolLM2 L08`). `Mistral` erschien in `L16` nur deshalb sauber, weil der Spike nach `L03/L04` abklingt, während er bei den anderen Familien über `67–84 %` der Netzwerktiefe bestehen bleibt. Im Top-$k$-Sweep (`H41b`) ist `val_cCos` bei exakt **`k = 1`** maximal; ab `k = 10` bricht die Genauigkeit überall um `16–31 pp` ein.
- **`H42` (`8×`-Skala `Qwen3-14B`, `d = 5120`, `L20 → L1`, `N = 200`):** Auch bei `14B` liegen `33` von `41` Schichten auf `r90 = 1` (`L07..L39`, `L20`: `top1_var = 99,89 %`). Roh bricht `14B → 1.7B` auf `7,0 %` und `14B → Mistral-7B` auf `0,0 %` zusammen; mit `Drop-PC1` springt `14B → 1.7B` auf **`73,0 %`** (`115,0 %` Retention, Null `0,5 %`, Swap `67,5 %`) und `14B → Mistral-7B` (`BPE → SP`) auf **`68,0 %`** (`103,0 %` Retention, Swap `34,5 %`).
- **`H43` (Kausaler Operator-Transfer: `addition` / `subtraction` / `maximum`, `N = 200`):** Bei fixierten Zahlen (`a = 29; b = 142`) schaltet die Counterfactual-Injektion des Operator-Vektors den Empfänger in **`80,5–99,0 %`** der Fälle kausal um (`Mistral → Qwen3` roh `99,0 %`; `Phi-3.5 → Qwen3` roh `28,5 %` → **`Drop-PC1` `93,5 %`**; `SmolLM2 → Qwen3` `95,5 %`; `Qwen3 → Mistral` `BPE → SP` `80,5 %`). *(Methoden-Hinweis: `cf_orig = 15,5–17,0 %` stammt aus Operanden-Echo bei `maximum` im Substring-Matcher `match_number`, z. B. `156` in `86 + 156 = 242`; auf `addition`/`subtraction` liegt der alte Operator bei `0–1 / 67`.)*
- **`H44` (Das „Weshalb“ — kausale Doppel-Dissoziation als Position-0-Attention-Sink, `N = 100`):** Direkt anknüpfend an **Referenz `[62]`** (Sun et al., COLM 2024) in *Plato's Key* zeigt `H44`, dass `PC1` auf **`1–3` festen Neuronen** liegt (`SmolLM2 dim 227`: `98,4 %`; `Qwen3 dim 1793`: `72,5 %`; `Phi-3.5 dim 525`: `51,6 %`; `Mistral L02 dim 2070`: `97,7 %`), ungedreht durch den Residual-Stream läuft (`|cos(v1_on, v1_16)| = 0,995–0,9999`) und auf **Token Position `0`** um Faktor `200×–7.300×` stärker ausschlägt als auf Inhaltstokens (`~4 %` `pos0`-Anker tragen `94,2–96,1 %` der `PC1`-Varianz). Kausale Ablation im laufenden Modell:
  - **Nur `pos 0` kappen:** Totalabsturz in Wiederholungsschleifen (`Qwen3 L03/L16`: **`98 % → 0 %`**; `SmolLM2 L08/L16`: **`42 % → 0 %`**; `Phi-3.5 L03/L16`: **`86 % → 5 % / 25 %`**; `Mistral L02`: **`85 % → 20 %`**).
  - **Alle `pos > 0` kappen:** Praktisch verlustfrei (`Qwen3`: **`98 % / 97 %`**; `Phi-3.5`: **`83 % / 84 %`**; `Mistral`: **`84 % / 85 %`**; bei `SmolLM2` Formatwechsel zu ganzen Sätzen mit Operanden-Echo `79 % / 48 %`). Damit ist sowohl die Ursache des `s_rms`-Kollapses als auch die Verlustfreiheit von `Drop-PC1` auf übertragenen `pos > 0`-Tokens direkt bewiesen.

---

## Cross-Lingual Transfer (`H45`: Deutsch → Englisch, `0 %` Deutsch im Fit, `N = 200`)

<p align="center">
  <img src="assets/h45_cross_lingual_de_to_en.png" width="96%" alt="Cross-Lingual Deutsch nach Englisch Nicht-Kognaten-Transfer (H45)" />
</p>

Direkt zur Seite-8-Grenze von *Plato's Key* (*„Since we evaluate only English prompts...“*, Roh-JSONs unter [`results/h45_cross_lingual/`](results/h45_cross_lingual/), strenger Endzahl-Parser ohne Operanden-Echo):

- **Zero-Shot Cross-Lingual ohne ein einziges deutsches Trainingswort (`EN-only`, `0 %` DE im Fit):** Bei gut mehrsprachigen Spendern überträgt eine **rein auf Englisch** gefittete `PlatosKey + Drop-PC1`-Drehung echte deutsche Nicht-Kognaten (`zusammenzählen`, `abziehen`, `größte Zahl`) direkt in einen englischen Empfänger über fremde Tokenizer hinweg (`Qwen3-1.7B → Mistral-7B`: **`75,5 %`** Transfer / **`75,5 %`** Swap, `0,0 %` alter Operator = `96,8 %` von Mistrals englischer Baseline `78,0 %`; `Qwen3-14B → Mistral-7B`: **`68,5 %` / `65,5 %`**; `Phi-3.5 → Qwen3`: **`63,0 %` / `57,5 %`**).
- **Gegenprobe & Data-Dictionary-Rettung:** Schwächer deutschsprechende Spender fallen unter `EN-only` ab (`Mistral` `76 % → 26,0 %`, `SmolLM2` `52,5 % → 16,0 %`); mit zweisprachigem Data Dictionary (`bilingual_calibrated`) springen **alle 5 Paare** auf **`72,5–86,5 %`** (Swap **`67,5–82,5 %`**, alter Operator **`0,0–0,5 %`**).
- **Falsifikation von `Bilingual Held-Out` (`3,0–27,5 %`):** Ein allgemeines 64-Wort-DE→EN-Wörterbuch *ohne* die Test-Operatoren verzerrt die Rotation und schneidet durchweg schlechter ab als die starre einsprachige Raum-Ausrichtung (`EN-only`).

---

## Echtes 2-Hop-Compositional-Reasoning (`H46`: `t = OP1(x, y); result = OP2(t, z)`, `N = 200`)

<p align="center">
  <img src="assets/h46_multihop_reasoning.png" width="98%" alt="2-Hop-Compositional-Reasoning mit unabhängigen Hop-1-, Hop-2- und Doppel-Swaps (H46)" />
</p>

Direkt zur Seite-8-Grenze von *Plato's Key* (*„single-hop factual recall... rather than multi-hop reasoning“*, `6` Roh-JSONs unter [`results/h46_multihop/`](results/h46_multihop/), alle 4 Zielwerte pro Aufgabe strikt paarweise verschieden, strenger Endzahl-Parser):

- **Volle 2-Hop-Retention (`107,9–120,7 %`) über alle 5 bereinigten Paare:** `Mistral → Qwen3` (`53,5 %` vs. `44,5 %` nativ; Hop-1-Swap `45,5 %`, Hop-2-Swap `47,5 %`, Doppel-Swap **`48,5 %`**, alter Zielwert **`0,0 %`**), `Phi-3.5 → Qwen3` (**roh `5,0 %` → `Drop-PC1` `53,0 %`**, Doppel-Swap **`47,5 %`**, alter Wert **`0,0 %`**), `SmolLM2 → Qwen3` (`48,0 %` / Doppel-Swap `43,5 %`, `0,0 %` alt), `Qwen3-14B → Qwen3-1.7B` (`49,0 %` / Doppel-Swap `47,5 %`, `0,0 %` alt) und `Qwen3 → Mistral` (`BPE → SP`, `35,0 %` vs. `29,0 %` nativ = `120,7 %` Retention).
- *(Ehrlicher Hinweis zur absoluten Decke: Im knappen Antwortformat überspringen die Empfänger selbst bei reinem Text oft Schritt 1 (`44,5 %` / `29,0 %` nativ); die leicht über `100 %` liegende Retention entsteht dadurch, dass injizierte Operator-Zustände häufiger eine kurze `Step 1 ... Step 2 ...`-Notiz auslösen.)*

---

## Aufgaben- & Kausalkontroll-Design

Um Positions- und Größenheuristiken auszuschließen (die bei 2-Variablen-Aufgaben in `H30` noch `90–95 %` vortäuschten, ohne Variablennamen zu lesen), enthält jede der `N = 200` Aufgaben **drei Variablen mit einer numerischen Ablenkung** über 3 Domänen (`signal`, `textil`, `politik`) mit randomisierter Reihenfolge und balancierten Distraktor-Regimes (`largest = 67`, `middle = 67`, `smallest = 66`):

- **Zwei-Kanal-Injektion:** Ziffern und Operatoren (`=18;`, `=145;`, `=1654.`) bleiben nativ beim Empfänger (**Kanal A**); nur die semantischen Bezeichner (`config_slot`, `power_limit_w`, `sampling_rate_hz` usw.) werden aus Donor-Layer `L16` extrahiert, nach Recipient-Layer `L1` abgebildet und per Forward-Hook injiziert (**Kanal B**).
- **Kausaler Counterfactual-Swap (`--h34-null-control`):** Bei unveränderten Zahlen auf Kanal A und identischer Frage werden die 3 projizierten Bezeichner auf Kanal B **zyklisch verschoben** (`Slot i-1 → Slot i`). Liest das Modell wirklich die projizierten Variablennamen, bricht die Original-Antwort ein (**Null-Kontrolle** `0,5–1,5 %`), und stattdessen berechnet es die **neue verschobene Differenz** (z. B. `18 - 1654 = -1636` statt `145 - 18 = 127` → **Counterfactual-Swap** `67,0–76,5 %`).
- **Zero-Shot-Unseen-Holdout (`--h35-unseen-vars`):** Ersetzt alle 9 kalibrierten Bezeichner durch 9 völlig ungesehene Bezeichner aus 3 neuen Domänen (`aviation`, `botany`, `culinary`) mit `0 %` Wort- und Teilwort-Überlappung zu den `3.488` Ankern.
- **Implementierungshinweis (SentencePiece-`▁`-Offset-Falle):** SentencePiece (`Phi-3.5`, `Mistral-7B`) klebt das führende Leerzeichen (`▁`) an das *folgende* Wort-Token. Naive sequenzielle `str.find()`-Segmentierung verschluckt dadurch das erste Token der nachfolgenden Variable und lässt Variable 2 und 3 unbemerkt weg. Alle `H34`–`H38`-Läufe nutzen exakten `re.finditer()`-Zeichen-Span-Overlap (`max(t0, seg_start) < min(t1, seg_end)`), verifiziert `3/3` auf beiden Tokenizern.

---

## Reproduktion

**Getestete Umgebung & Checkpoints**
- **Hardware:** Einzelner **NVIDIA DGX Spark (GB10, 128 GB Unified Memory, `aarch64`)**. Speicherbedarf ca. `15–18 GB` VRAM (Modelle werden sequenziell freigegeben) — läuft somit auf jeder einzelnen `24 GB`-GPU; Laufzeit mit gebatchtem Decoding (`--batch-size 50`) ca. **`1,5–4 min`** pro `N = 200`-Lauf (inkl. Null-Kontrolle & Counterfactual-Swap).
- **Software-Stack:** `Python 3.12.3`, `PyTorch 2.14.1+cu130`, `transformers 5.27.0`, `numpy 2.5.5`, `accelerate 1.16.0`, `safetensors 0.8.0`.
- **Modelle (HuggingFace-IDs):** `mistralai/Mistral-7B-Instruct-v0.3`, `microsoft/Phi-3.5-mini-instruct`, `Qwen/Qwen3-1.7B`, `HuggingFaceTB/SmolLM2-1.7B-Instruct`.
- **Determinismus & Präzision:** Modellgewichte in `bfloat16`, SVD/Procrustes in `float64`, deterministisches Greedy-Decoding (`do_sample=False`, `max_new_tokens=64`, `enable_thinking=False`, `attn_implementation="sdpa"`), Aufgaben-Generator `seed = 42`, Anker-Erzeugung & `90/10`-Split `rng = 123`.

```bash
pip install -r requirements.txt
export HF_TOKEN=dein_huggingface_token   # erforderlich für gated mistralai/Mistral-7B-Instruct-v0.3
```

```bash
# Mistral-7B -> Qwen3-1.7B mit Stanfords PlatosKey (s_rms), kalibriert (H36a)
python3 platos_key_downstream_bench.py \
  --src mistralai/Mistral-7B-Instruct-v0.3 --tgt Qwen/Qwen3-1.7B \
  --suite h20_level4 --device cuda --batch-size 50 --chat-wrap \
  --hidden-bridge 16:1 --two-channel --h31-mode three_var_select \
  --h32-semantic-fit --fit-method platos_key \
  --n-tasks 200 --seed 42 --only-l4 --h34-null-control \
  --json-out out_mistral_platos_key_calibrated.json

# Phi-3.5-mini -> Qwen3-1.7B mit PlatosKey + Drop-PC1, kalibriert (H38a)
python3 platos_key_downstream_bench.py \
  --src microsoft/Phi-3.5-mini-instruct --tgt Qwen/Qwen3-1.7B \
  --suite h20_level4 --device cuda --batch-size 50 --chat-wrap \
  --hidden-bridge 16:1 --two-channel --h31-mode three_var_select \
  --h32-semantic-fit --fit-method platos_key_drop_pc1 \
  --n-tasks 200 --seed 42 --only-l4 --h34-null-control \
  --json-out out_phi35_drop_pc1_calibrated.json
```

*(Für Zero-Shot Unseen `--h35-unseen-vars` anhängen; für Transitives Chaining `--mid-model <HF-ID> --mid-layer 16 [--mid-drop-pc1]`; für die weiteren Tabellenzeilen `--fit-method` auf `ridge`, `platos_key` oder `platos_key_pca256` setzen.)*

---

## Architektur-Folgerung: Domain-Driven Design (DDD), Data Dictionary & nahezu orthogonale Anker

Der scharfe Kontrast zwischen kalibrierter Bindung (`62,5–75,0 %`, Counterfactual-Swap `67,0–76,5 %`) und ungesehenen Bezeichnern (`4,0–8,0 %`) stützt eine konkrete Systemarchitektur-Hypothese aus dem **Domain-Driven Design (DDD)**:

- **Unbegrenzte Alltagssprache** bildet einen offenen Subword-Ereignisraum, in dem mehrdeutige Begriffe kollidieren (`Subraum-Überlappung = 1,0` bei rohen Homonymen) und lineare/orthogonale Cross-Tokenizer-Karten auf ungesehenen Wörtern zusammenbrechen.
- **Eindeutige DDD-Bezeichner als Koordinatensystem:** Werden mehrdeutige Rohbegriffe über getrennte Bounded Contexts (`signal`, `textil`, `politik`) durch eindeutige **Data-Dictionary- / Ubiquitous-Language-Bezeichner** ersetzt, fällt die gemessene Subraum-Überlappung auf **`0,023–0,040`** (`Qwen3-1.7B`, `--suite h17_ddd`). Die kalibrierten Anker bilden damit eine **nahezu orthogonale Basis** im hochdimensionalen latenten (Hilbert-)Repräsentationsraum, auf der `PlatosKey` die starre Drehung $R = UV^T$ bestimmt.
- **Zwei-Kanal-Trennung:** Kombiniert man diese kalibrierten Domänen-Anker (Kanal B) mit exakten typisierten **Value Objects** (Zahlen/Operatoren auf Kanal A), entsteht kein universeller Freitext-Übersetzer, sondern eine schnelle, gradientenfreie **Bounded-Context-Schnittstelle** über einem klar definierten Fachvokabular.

---

## Grenzen & Einordnung

- Vermessen über vier Instruct-Modellfamilien (`Mistral-7B-Instruct-v0.3`, `Phi-3.5-mini-instruct`, `Qwen/Qwen3-1.7B`, `HuggingFaceTB/SmolLM2-1.7B-Instruct`) auf einer vollen 3×3-Matrix + 4. Spender + allen 6 geordneten Tripeln (`N = 200`, `seed = 42`). `Phi-3.5` ist als Empfänger störanfälliger (`53,5 %` Within-Model), und die schmale Engpass-Kette `Mistral (4096) → Qwen3 (2048) → Phi-3.5 (3072)` fällt auf `14,5 %`.
- `Drop-PC1` entfernt die führende einzelne Varianzrichtung von `X_c` (`W = s_rms * (I - v1^T v1) R`); Modelle mit mehreren massiven Ausreißer-Achsen erfordern ggf. allgemeine Top-$k$-Deflation oder leichtes Whitening.
- Alle Läufe erfolgten auf einem einzelnen **NVIDIA DGX Spark (GB10)** (`bfloat16`-Gewichte, `float64`-SVD).

---

<details>
<summary><strong>Frühere Vorstudien (H16–H31a): Getestete Hypothesen, Layer-0-Wand (4×4-Matrizen) und Selbst-Falsifikation von H30</strong></summary>

<br>

Vor der `N = 200`-Reihe (`H31b`–`H38`) wurden explizite Falsifikations-Hypothesen zunächst auf **Layer 0** über vollständige 4×4-Cross-Family-Matrizen (`H16`–`H20`, NVIDIA GB10, `bfloat16`, `enable_thinking=False`) und anschließend beim Übergang zu **inneren Schichten (`H21`–`H31a`)** geprüft — positive wie falsifizierte Hypothesen gleichermaßen:

| ID | Getestete Hypothese | Popper-Urteil & Messergebnis |
| :--- | :--- | :--- |
| **`H16`** | Lineare Layer-0-Projektion (`embed_tokens`) verallgemeinert über alle 16 gerichteten Paare (`50` Mathe/Physik/C + `50` Telemetrie). | **Über fremde Tokenizer falsifiziert:** Saubere Diagonalen (`68–92 %` MPC, `89,6–100 %` Tel) und teilweiser BPE-Transfer (`SmolLM2 → Qwen3`: `24 %` MPC), aber `0–4 %` MPC / `0 %` Tel über alle `SentencePiece ↔ BPE`-Paare. |
| **`H17a`** | Umbenennen homonymer Begriffe in eindeutige **DDD + Data-Dictionary**-Bezeichner senkt Subraum-Überlappung und erhöht Transfer. | **Bestätigt (Diagonalen & kompatibles BPE):** Subraum-Überlappung fällt von `1,0` auf `0,023–0,040`; Diagonalen steigen `50,0 % → 71,7 %` (`+21,7 pp`); `SmolLM2 → Qwen3` springt `0 % → 40,0 %` (`6/15`); `SentencePiece ↔ BPE` bleibt auf Layer 0 bei `0 %`. |
| **`H17b`** | Einfaches Data-Dictionary-Umbenennen löst auch **systematische Polysemie** (überlappende Bedeutungsfacetten). | **Falsifiziert:** Diagonalen sinken (`43,3 % → 38,3 %`, `-5,0 pp`); `SmolLM2 → Qwen3` erreicht nur `26,7 %` (`4/15`). |
| **`H18`** | Nachträgliches Instruct-/RLHF-Training verzerrt die Layer-0-Geometrie (3×3 Base- vs. Instruct-Matrix). | **Für Geometrie falsifiziert:** `fit_cos` zwischen Base und Instruct weicht um `< 0,005` ab (Ursache ist Pretraining/Tokenizer, nicht RLHF); ohne Instruct-Tuning brechen strukturierte `[Bounded Context]`-Prompts auf `0/15` ein. |
| **`H19`** | Transfer steigt monoton mit dem Formalisierungsgrad: `Prosa (S0) < DDD + Data Dictionary (S1) < C-Code (S2)`. | **Strenge Monotonie falsifiziert (umgekehrtes U):** Auf `SmolLM2 → Qwen3` liegt das klare Optimum bei **DDD (`46,7 %`)**, während Prosa und C-Code auf je `13,3 %` fallen. |
| **`H20`** | Deterministische **Level-4-Context-Map-Barrieren** (Slot-/Rollen-Invarianten + schleifenfreie Topologie) verhindern Kontext-Leckagen. | **Bestätigt (BPE & Diagonalen):** `SmolLM2 → Qwen3` verdoppelt sich (`40 % → 80 %`), `Phi-3.5`/`Mistral`-Diagonalen steigen `45 % → 95 %`, und **`64/64` (`100 %`)** ungültige Fallen werden geblockt (vs. `35/64` halluziniert unter `L1`). Auf Layer 0 weiter `0 %` über `SentencePiece ↔ BPE`. |
| **`H21`–`H23`** | Layer-0-Mean-Centering (`H21`), Donor-Layer-Sweep `L0..L12 → L0` (`H22`) oder `100×` Ziffern-Gewichtung nach `L0` (`H23`) brechen `SentencePiece ↔ BPE`. | **Alle drei falsifiziert (`0/20`):** Keine lineare Projektion auf `L_tgt = 0` überwindet die `SentencePiece ↔ BPE`-Grenze. |
| **`H24`–`H29`** | Hidden-to-Hidden-Brücken (`L16 → L14`, `L16 → L2`, `L16 → L1`, Token-Interleaving `K = 2` und `4.296` Anker) übertragen Zahlen + Semantik direkt. | **Teilbestätigt / Decke kartiert:** `L16 → L1` bricht die `0/20`-Wand (`25–30 %`, echte Arithmetik), `K = 2` scheitert (`0/20`, Ziffernverdopplung). Selbst bei `Cos = 0,985` (`H29`) begrenzen Ziffern-Drifts (`2594 → 2599`) Einkanal-Transfer auf `25–30 %`. |
| **`H30` → `H31a/b`** | Zwei-Kanal-Trennung (Zahlen nativ Kanal A, `L16 → L1` Kanal B) löst 2-Variablen-Rechnen (`H30`: **`90–95 %`**) — Gegenprobe mit vertauschter Reihenfolge (`H31a`) und 3. Distraktor-Variable (`H31b`). | **`H30` selbst als Zwei-Zahlen-Heuristik falsifiziert:** Reihenfolge-Tausch (`H31a`) hält noch `60–70 %` (*groß minus klein*), doch die 3. Distraktor-Zahl (`H31b`) lässt unzentriertes `L16 → L1` auf **`0–20 %`** (`5,5–8,0 %` bei `N = 200`) kollabieren — direkter Auslöser für das zentrierte `H34`–`H38`-Protokoll. |

<p align="center">
  <img src="assets/h16_h20_layer0_overview.png" width="98%" alt="Frühere Layer-0 4x4 Cross-Family-Transfer-Serie (H16–H20)" />
</p>

</details>

---

## Zitation & Lizenz

```bibtex
@misc{jasari2026platoskeybinding,
  title={Plato's Key Beyond Factual Recall: Cross-Tokenizer Variable Binding, Rank-1 Outlier Deflation, and the Zero-Shot Boundary},
  author={Asvet Jasari},
  year={2026},
  url={https://github.com/AsvetJasari/platos-key-cross-tokenizer-binding}
}
```

Empirische Folgestudie zu:
> Vivien Cheng, Jerry Liu, Stuart H. Sul, Yasa Baig, Morris Yau, Christopher Ré (2026). *Plato's Key: The Shared Geometry of Language Models*. https://github.com/HazyResearch/platos-key

Autor: Asvet Jasari (Technische Fakultät, Christian-Albrechts-Universität zu Kiel / CAU Kiel — unabhängige empirische Studie).  
Veröffentlicht unter der [MIT-Lizenz](LICENSE).
