<p align="right"><a href="README.md">English</a> | <strong>Deutsch</strong></p>

# Plato's Key auf Instruct-LLMs: Ursache des Rank-1-Kollapses, gemeinsamer GPA-Raum, 2-Hop-Reasoning & Cross-Lingual-Transfer

<p align="center">
  <img src="assets/h47_gpa_shared_space.png" width="98%" alt="Ein gemeinsamer 1536-D GPA-Raum über 5 Instruct-Modelle (H47)" />
</p>

Unabhängige empirische Folgestudie (`28.11.–23.12.2026`; Falsifikationsreihe `H1`–`H57`) zu Stanford Hazy Researchs [Plato's Key: The Shared Geometry of Language Models](https://github.com/HazyResearch/platos-key) (Cheng, Liu, Sul, Baig, Yau und Ré, 2026).

Vermessen über **7 offene Instruct-/Base-Familien / 3 Architektur-Paradigmen (`1.7B`–`14B`, dichte Transformer + `64`-Experten-Sparse-MoE + reines Mamba-SSM mit `0` Attention-Schichten, `BPE ↔ SentencePiece`)** mit Stanfords geschlossener **`PlatosKey`**-Gleichung (1) auf kontrollierten Aufgaben (`H16`–`H56b`) sowie direkt auf **Stanfords offiziellem `8.800`-Fakten-Wikidata-Datensatz (`H57`, `HazyResearch/platos-key/data/facts.jsonl`, `seed = 42`)**.

---

## Auf einen Blick: Ergebnisse im direkten Abgleich zu *Plato's Key*

| Thema in *Plato's Key* | Experiment | Gemessenes Kernergebnis (`N = 200`, `seed = 42`) | Befund |
| :--- | :--- | :--- | :---: |
| **Quelle `[62]` / Unpräfixierte `pos 0`-Anker vs. `"Fact: "`-Präfix** | **`H37`, `H38`, `H41`, `H44`, `H57`** | Auf unpräfixierten Fit-Mengen mit `~4 %` Ein-Token-Ankern auf Position `0` kollabiert rohes Gl. (1) durch `1–3`-Neuronen-Sinks (`0–7,5 %`). Entweder Stanfords `"Fact: "`-Präfix (**`H57`**: alle 4 Modelle spike-frei, `r90 = 781–1.082`, `0` Ausreißer) oder **`Drop-PC1`** behebt den Kollaps (`+46–80 pp`). | **Begrenzt + Korrigiert (`v10`)** |
| **Ein gemeinsamer Raum (Abschn. 4.2)** | **`H47`** | Alle 5 Instruct-Modelle (`1.7B`–`14B`) in **einem `1536-D` GPA-Hub** (`O(N)` Karten): rohes GPA **vergiftet selbst sauberes `Mistral`** (`-18 pp`), während **`GPA + Drop-PC1`** auf `cos = 0,92–0,95` konvergiert und direkte Paarkarten auf **5 von 7** Fremd-Paaren schlägt (`75–79,5 %`, Swap bis **`84,0 %`**). | **Bewährt** |
| **4-Familien-Matrix, `14B` & Chaining** | **`H39`, `H40`, `H42`** | Zwei-Wege `BPE ↔ SP` (`Qwen3 → Mistral` `75,5 %`, `SmolLM2 → Qwen3` `83,5 %`), `8×`-Skala (`Qwen3-14B → 1.7B` `73,0 %`, `14B → Mistral` `68,0 %`) und transitives Chaining $A \to B \to C$ ohne Ausführung von $B$ (`96,7–122,2 %` auf **5/6** Tripeln). | **Bewährt** |
| **Jenseits von 1-Hop-Fakten (S. 8)** | **`H43`, `H46`** | Kausaler Transfer diskreter Operatoren (`+`/`-`/`max`: `80,5–99,0 %` Swap) und **echtes 2-Hop-Reasoning** `t = OP1(x, y); result = OP2(t, z)` (`107,9–120,7 %` Retention; unabhängige Hop-1-, Hop-2- und Doppel-Swaps mit **`0,0 %`** altem Zielwert auf 4/5 Paaren). | **Bewährt** |
| **Nicht-Englische Prompts (S. 8)** | **`H45`** | Reiner **`EN-only`-Fit (`0 %` Deutsch)** überträgt echte deutsche Nicht-Kognaten (`zusammenzählen`, `abziehen`, `größte Zahl`) direkt in englische Empfänger (`Qwen3 → Mistral`: **`75,5 %`**, Swap **`75,5 %`**, alt **`0,0 %`**). Kleine zweisprachige Held-Out-Wörterbücher verschlechtern (`3–27,5 %`). | **Bewährt** |
| **Warum < 100 % & Multi-Hop-Kanal (S. 8)** | **`H49a`, `H49b`** | Rotationsinvariante Parallaxe (`Kruskal Stress-1 = 0,098–0,212`, `Ridge` lässt `41–45 %` nicht-linearen L2-Rest); **`55,6–75,5 %`** der `H34`-Fehler sind Eigenfehler des Empfängers (nur `5,5–14,5 %` reine Brückenfehler). Ein **linearer 10-Hop-Ring** hält (`89,5 % → 88,7 %` 1-NN), aber **echte nicht-lineare Transformer-Durchläufe (`L1..L16`)** lassen analoge Zustände in 3 Hops kollabieren (`1-NN: 82,3 % → 21,8 %`, `H34: 60 % → 17 %`), während **diskretes Einrasten** den Drift auf **`0,0 pp`** hält (`1-NN: 88,7 %`, `H34: 48,0 %`). | **Begrenzt + Fix** |
| **Jenseits dichter Transformer: Offizieller Stanford-`8.800`-Fakten-Benchmark (`Mamba` & `OLMoE`)** | **`H52`, `H57`** | Direkt auf **Stanfords `8.800` Wikidata-Fakten (`H57`, `"Fact: "`-Präfix, `0` Klartext-Zielwörter, `n = 300`)**: **Reines Mamba-SSM (`0` Attn) ↔ `Mistral-7B-v0.3`** erreicht **`29,3 %`** (`69,8 %` Retention, Missed-Fact **`34,1 %`** vs. `11,8 %`) und rückwärts **`Mistral → Mamba` `48,3–50,0 %`** (**`76,5 %` Retention**, **Unseen `36,7 %`**, Shuffled `1,0 %`). **`OLMoE` (`64` Exp.) → `Mistral`** erreicht **`32,3 %`** (**`77,0 %` Retention**). | **Bewährt (Offizieller Benchmark)** |
| **Pointer vs. Payload, Konvexe Hülle, Span & Low-Rank-Bus (S. 6–8)** | **`H50`, `H51`, `H53`, `H54`** | **Pointer ≠ Payload (`H50`):** Mittlere Entity-Schicht = nur Pointer (`46,4 %` gespeichert vs. `0 %` blind); späte Schicht (`L34→L26`) trägt neue `1`-Token-Wörter (`57,5 %`, Swap `52,5 %` vs. `0 %` blind), aber `0 %` bei 2-stelligen Zahlen. **Konvexe Hülle (`H51`):** Domänen-Interpolation hält bei `0 %` exakten Begriffen (`56–79 %`, Swap `65–72 %`); Fremddomäne bricht ein (`3,5–5,5 %`). **Frühere Tokens (`H53`):** Full-Span schlägt `1`-Token um **`+31–33 pp`** (`L1+L8` schadet). **Low-Rank-Bus (`H54`):** `r = 64–256` trägt `91–100 %`; PCA-Entrauschen erreicht Peak `81,0 %` (`r = 128`) & `60,0 %` 2-Hop (`r = 1024`). | **Bewährt + Begrenzt** |
| **Abstrakte Verhaltens-Schemas & 60-Token-Steuerungsgrenze** | **`H55`, `H56`, `H56b`** | Über `4 × 2` indirekte Handlungsmuster (`0` Zielwort-Leaks, `EN` + Zero-Shot `DE`) zeigt **`H55`** **`97,9–100,0 %`** `1-NN`, **`87,5–89,1 %`** blinde `1`-Token-Weichenstellung (Baseline `12,5 %`) und **`0,980–0,997`** Out-of-Pattern-AUROC (`Qwen3-14B` & reines SSM `Falcon-Mamba-7B`). Freie **60-Token-Folgesätze** im blinden `Mistral-7B` (**`H56`/`H56b`**) zeigen die exakte Grenze eines einzelnen Vektors: spätes `L26` kollabiert (`0,0–4,2 %`); persistentes `L16` steigt monoton bis zum Knie **`α = 1,0`** (**`44,8 %`** für beide Geber bei `99–100 %` Kohärenz vs. `76,0 %` nativ) und bricht bei **`α = 1,5`** in eine **Kohärenz-Klippe** (`77,1 %`, Schleifen/Wortbrüche); Swap gegen realen Prompt bleibt schwach (`15,6–25,0 %` vs. `43,8–62,5 %` Old-Leak). | **Bewährt + Begrenzt** |
| **Harte Grenzen & Nullbefunde** | **`H35`, `H40`, `H48`** | Ungesehene Bezeichner (`0 %` Überlappung) scheitern bei allen Methoden (`4–8 %`, `H35`); schmaler Engpass `4096 → 2048 → 3072` fällt auf `14,5 %` (`H40`); Dark-Memory scheitert bei `n_train = 88 << d = 5120` (`H48`, `0/5`, bestätigt `n > d` – und springt bei `n_train > 2.500` in `H57` auf `14–34 %` an). | **Falsifiziert / Begrenzt** |

> **Methoden-Erratum & unabhängiger Prüfbericht (`v10`, `23.12.2026`):** Eine unabhängige Replikation auf `SmolLM2 → Qwen3` (`99` Aufgaben) bestätigte die Kern-Replikation (`val_cCos = 0,825`, `Drop-PC1 = 75/99`, Swap `62/99`, `0` alte Antworten) und deckte vier echte Schwächen früherer `H34`–`H54`-Aussagen auf, die hier offen korrigiert werden: (1) Unter den `3.488` Ankern waren nur `2.280` eindeutig (`48 %` Train/Val-Überlappung in `val_cCos`; Testaufgaben unberührt). (2) Ohne die `135` unpräfixierten Ein-Token-Anker (`pos 0`) entfällt der Kollaps bereits ohne `Drop-PC1` (`77/99`), und unter Stanfords `"Fact: "`-Präfix (`H57`) sind alle vier Modelle spike-frei (`r90 = 781–1.082`, `0` Ausreißer). (3) Weil `H34` Variablennamen in der Frage wiederholt, erreichen bloße Layer-0-Wort-Embeddings bereits `61–69/99`; deshalb prüft `H57` direkt Stanfords `8.800` Wikidata-Fakten ohne Klartext-Zielwort. (4) `H52` belegt `0/64` `r90 = 1`-Schichten in `Falcon-Mamba-7B` unter unserem Varianzmaß (kein allgemeiner Beweis eines „Softmax-Artefakts“, vgl. `arXiv:2611.08303`).

---

## Die Idee in einfacher Sprache

Stell dir vor, jedes Sprachmodell trägt im Inneren eine **Wolke aus Stecknadeln** — eine Nadel für jedes Wort, jeden Variablennamen und jeden Operator. Zwei verschiedene Modelle haben ihre Wolken unabhängig aufgebaut und zerschneiden Wörter unterschiedlich (fremde Tokenizer). *Plato's Key* hebt die Wolke von Modell A heraus, dreht und skaliert sie als ein einziges starres Objekt und setzt sie in Modell B ein.

Fünf konkrete mechanische Befunde bestimmen, wann das gelingt und wo es bricht:

1. **Der versteckte Erdungsdraht (`H41`, `H44`):** Jedes getestete Modell baut früh im Pretraining (`L02`–`L08`) einen gigantischen `1–3`-Neuronen-Ausschlag auf **Token Position `0`** auf. Im laufenden Modell dient dieser Draht als lebenswichtiger **Attention-Parkplatz**: Schneidet man ihn allein auf Token `0` durch, stürzt das Modell in Stotter-Schleifen ab (`98 % → 0 %`); schneidet man exakt denselben Draht auf *allen Inhaltstokens* (`pos > 0`) durch, passiert praktisch nichts (`98 % → 97–98 %`). Sobald auch nur `~4 %` `pos 0`-Anker im Fit liegen — oder bei `Phi-3.5`/`Qwen3-1.7B` Rest-Ausschläge auf `pos > 0` auftreten — blendet diese eine Achse den globalen Lautstärkeregler $s_{\text{rms}}$ und drückt alle echten Bedeutungsachsen ins Rauschen (`0–7,5 %`). Das Herausprojizieren von genau `PC1` (**`Drop-PC1`**) klemmt diesen Erdungsdraht sauber ab.
2. **Ein zentraler Verteilerkasten statt $N^2$ Einzelkabel (`H47`):** Statt für jedes Modellpaar ein eigenes Kabel zu legen, stellt *Generalized Procrustes Analysis* (`GPA`) **einen einzigen `1536-D`-Verteilerkasten** in die Mitte (`1` Kabel pro Modell). Ohne `Drop-PC1` verbiegen die Hämmer der vier betroffenen Modelle den gemeinsamen Kasten und **vergiften selbst sauberes `Mistral`** (`-18 pp`). Mit `Drop-PC1` mittelt der Kasten das Eigenwackeln der 5 Modelle gegenseitig heraus — der Umweg über den zentralen Hub wird bei **5 von 7** Fremd-Paaren sogar **genauer als direkte Paarkarten**.
3. **Nicht nur Etiketten, sondern auch Weichen und 2-Schritt-Ketten (`H43`, `H46`):** Injizierte Operator-Vektoren legen im Empfänger die Rechenweiche um (`+` → `-` → `max`), und zwei gleichzeitige Stecker steuern eine echte 2-Schritt-Kette `OP2(OP1(x, y), z)` unabhängig an Hop 1, Hop 2 oder beiden.
4. **Gemeinsame Schubladen hinter verschiedenen Sprachen (`H45`):** Gute mehrsprachige Spender (`Qwen3`, `Phi-3.5`) legen *„zusammenzählen“* und *„addition“* intern bereits im selben Fach ab — eine **rein auf Englisch** vermessene Drehung reicht deshalb deutsche Nicht-Kognaten automatisch in den englischen Empfänger durch.
5. **Wo starre Geometrie endet (`H35`, `H48`):** Völlig ungesehene neue Bezeichner (`0 %` Überlappung) landen zwischen den Ziel-Taschen (`4–8 %`), und eine `5120-D`-Drehung lässt sich nicht an nur `88` Trainingsfakten festnageln. Lineare Brücken funktionieren deshalb als **kalibrierte Fachvokabular-Schnittstelle (Data Dictionary / DDD)**, nicht als offener Freitext-Übersetzer.

---

## Teil 1 — Mechanistische Ursache des Rank-1-Kollapses (`H41`, `H44`)

<p align="center">
  <img src="assets/h41_h44_pc1_anatomy_scale_ops.png" width="98%" alt="Pretraining PC1-Ursprung (H41a/H42), 14B-Skala & kausaler Operator-Transfer (H42/H43) und kausale pos0 vs pos>0 Ablation (H44b)" />
</p>

- **Pretraining-Ursprung über alle 8 Modelle (`H41a` / `H42`, [`results/h41_h44/`](results/h41_h44/)):** Alle 4 Familien — **auch `Mistral-7B`** (`L02..L04`, klingt vor `L16` wieder ab) — erzeugen den `r90 = 1`-Sprung in einer einzigen frühen Pretraining-Schicht, bei Base und Instruct jeweils auf **exakt derselben Schicht** (`Mistral L02`, `Phi-3.5 L03`, `Qwen3-1.7B L03`, `Qwen3-14B L07`, `SmolLM2 L08`). Im Top-$k$-Sweep (`H41b`) ist `val_cCos` bei exakt **`k = 1`** maximal; ab `k = 10` bricht die Genauigkeit überall um `16–31 pp` ein.
- **Kausale Doppel-Dissoziation im laufenden Modell (`H44`, `N = 100`):** `PC1` sitzt auf `1–3` festen Neuronen (`SmolLM2 dim 227`: `98,4 %`; `Qwen3 dim 1793`: `72,5 %`; `Phi-3.5 dim 525`: `51,6 %`; `Mistral L02 dim 2070`: `97,7 %`), läuft ungedreht durch das Netz (`cos = 0,995–0,9999`) und schlägt auf `pos 0` `200×–7.300×` stärker aus als auf Inhaltstokens:

| Modell (`L_on` / `L16`) | `v1`-Drähte (`90 %`) | `cos(v1_on, v1_16)` | Prompt `abs(h·v1)` `pos0` vs. Inhalt | Baseline | `L_on` kappen `pos0` | `L_on` kappen `pos>0` | `L16` kappen `pos0` | `L16` kappen `pos>0` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3-1.7B`** (`L03`/`L16`) | `2` (`dim 1793`: `72,5 %`) | `0,99992` | `17.080` vs. `2,3` | **`98 %`** | **`0 %`** | **`98 %`** | **`0 %`** | **`97 %`** |
| **`Phi-3.5-mini`** (`L03`/`L16`) | `3` (`dim 525`: `51,6 %`) | `0,99519` | `3.127` vs. `9,2` | **`86 %`** | **`5 %`** | **`83 %`** | **`25 %`** | **`84 %`** |
| **`SmolLM2-1.7B`** (`L08`/`L16`) | `1` (`dim 227`: `98,4 %`) | `0,99993` | `20.125` vs. `53,1` | `42 %` | **`0 %`** | `79 %`* | **`0 %`** | `48 %`* |
| **`Mistral-7B`** (`L02`/`L16`) | `1` (`dim 2070`: `97,7 %`) | `0,41987` | `208,5` vs. `0,04` | **`85 %`** | **`20 %`** | **`84 %`** | `68 %` | **`85 %`** |

*(`*` Hinweis zu `SmolLM2 pos>0`: Formatwechsel zu ganzen Sätzen mit Operanden-Echo im Substring-Matcher; `pos0`-Ablation stürzt auch dort an `L08` und `L16` vollständig auf `0 %` ab.)*

---

## Teil 2 — Ein gemeinsamer `1536-D` GPA-Hub, 4-Familien-Matrix, `14B`-Skala & Chaining (`H39`, `H40`, `H42`, `H47`)

- **Ein gemeinsamer `1536-D` GPA-Raum $G$ für alle 5 Instruct-Modelle (`H47`, [`results/h47_h48/`](results/h47_h48/)):**
  - Konsens-Kosinus mit `Drop-PC1`: `Mistral 0,922`, `Phi-3.5 0,933`, `Qwen3-1.7B 0,927`, `SmolLM2 0,938`, **`Qwen3-14B 0,948`** (roh nur `0,716–0,827`).
  - **Vergiftung ohne `Drop-PC1`:** `Phi-3.5`, `SmolLM2`, `Qwen3-1.7B` und `Qwen3-14B` fallen auf `0,0–7,5 %`, und selbst das saubere `Mistral → G → Qwen3` verliert `-18,0 pp` (`79,0 % → 61,0 %`).
  - **Rauschfilter-Gewinn mit `Drop-PC1`:** **5 von 7 Cross-Model-Paaren schlagen über den Hub sogar die direkte paarweise Brücke** (`Mistral → G → Qwen3`: **`79,0 %` / Swap `84,0 %`**; `Phi-3.5 → G → Qwen3`: **`75,0 %`** = `+12,5 pp`; `Qwen3-14B → G → Qwen3`: **`78,0 %`** = `+5,0 pp`; `Qwen3 → G → Mistral`: **`79,5 %`** = `+4,0 pp`; `Qwen3-14B → G → Mistral`: **`75,0 %`** = `+7,0 pp`).

<p align="center">
  <img src="assets/h39_h40_matrix_and_chaining.png" width="98%" alt="4-Familien-Matrix (H39) und Transitives Chaining A->B->C (H40)" />
</p>

- **4-Familien-Matrix (`H39`), `14B`-Skala (`H42`) & Transitives Chaining (`H40`):** `SmolLM2 → Qwen3` `3,5 % → 83,5 %` (`131,5 %` Retention), Rückrichtung `Qwen3 → Mistral` (`BPE→SP`) `0,0 % → 75,5 %`, `Qwen3-14B → Qwen3-1.7B` `7,0 % → 73,0 %` (`115,0 %` Retention), `Qwen3-14B → Mistral-7B` `0,0 % → 68,0 %` (`103,0 %` Retention). Analytisches Chaining $A \to B \to C$ ohne Ausführung von $B$ behält **`96,7–122,2 %`** auf **5 von 6** Tripeln (saubere Falsifikation beim Engpass `Mistral 4096 → Qwen3 2048 → Phi-3.5 3072`: `14,5 %`).

---

## Teil 3 — Jenseits von 1-Hop-Faktenabruf: Operatoren, 2-Hop-Reasoning & Cross-Lingual (`H43`, `H45`, `H46`)

<p align="center">
  <img src="assets/h46_multihop_reasoning.png" width="98%" alt="2-Hop-Compositional-Reasoning mit unabhängigen Hop-1-, Hop-2- und Doppel-Swaps (H46)" />
</p>

- **2-Hop-Compositional-Reasoning (`H46`, [`results/h46_multihop/`](results/h46_multihop/)):** Gleichzeitige Injektion von `OP1` (`t = OP1(x, y)`) und `OP2` (`result = OP2(t, z)`), alle 4 Zielwerte paarweise strikt verschieden, strenger Endzahl-Parser. Alle 5 bereinigten Paare erreichen **`107,9–120,7 %`** Retention (`Mistral → Qwen3`: `53,5 %` vs. `44,5 %` nativ, Doppel-Swap `48,5 %`, alt `0,0 %`; `Phi-3.5 → Qwen3`: **roh `5,0 %` → `Drop-PC1` `53,0 %`**, Doppel-Swap `47,5 %`, alt `0,0 %`; `Qwen3-14B → 1.7B`: `49,0 %` / Doppel-Swap `47,5 %`, alt `0,0 %`; `Qwen3 → Mistral`: `35,0 %` vs. `29,0 %` nativ). Einzel-Operatoren (`H43`): `80,5–99,0 %` Counterfactual-Swap.

<p align="center">
  <img src="assets/h45_cross_lingual_de_to_en.png" width="96%" alt="Cross-Lingual Deutsch nach Englisch Nicht-Kognaten-Transfer (H45)" />
</p>

- **Cross-Lingual `Deutsch → Englisch` (`H45`, [`results/h45_cross_lingual/`](results/h45_cross_lingual/)):** Drei echte deutsche Nicht-Kognaten (`zusammenzählen`, `abziehen`, `größte Zahl`) mit strengem Endzahl-Parser. Ein **rein auf Englisch** gefittetes `PlatosKey + Drop-PC1` (`0 %` Deutsch im Fit) erreicht `75,5 %` Transfer / `75,5 %` Swap (`0,0 %` alt) auf `Qwen3-1.7B → Mistral-7B`, `68,5 %` / `65,5 %` auf `Qwen3-14B → Mistral-7B` und `63,0 %` / `57,5 %` auf `Phi-3.5 → Qwen3`. Schwächer deutschsprechende Spender (`Mistral`, `SmolLM2`) fallen unter `EN-only` ab (`26 %` / `16 %`), springen mit zweisprachigem Data Dictionary (`bilingual_calibrated`) aber alle auf **`72,5–86,5 %`**. Kleine zweisprachige Held-Out-Wörterbücher (`64` Paare ohne Test-Operatoren) verzerren die Rotation (`3,0–27,5 %`).

---

## Teil 4 — Warum linearer Transfer unter 100 % bleibt: Parallaxe, Fehlerbudget & Kollaps im echten Transformer-Loop (`H49`)

<p align="center">
  <img src="assets/h49_parallax_budget_neural_loop.png" width="98%" alt="Nicht-lineare Parallaxe (H49a), H34-Fehlerbudget (H49a) und Transformer-Loop-Kollaps vs. diskrete Regeneration (H49b)" />
</p>

1. **Nicht-lineare Parallaxe (`H49a`, [`results/h49_parallax_regen/`](results/h49_parallax_regen/)):** Auf `349` Held-Out-Ankern (`60.726` Paar-Abstände, `Drop-PC1`) beträgt der rotationsinvariante `Kruskal Stress-1` **`0,0981–0,2120`** (`Mantel r = 0,270–0,745`, `P90` Abstands-Verzerrung `15,4–25,2 %`). Selbst unbeschränktes lineares `Ridge` senkt den relativen L2-Fehler nur von `0,558–0,653` (`Procrustes`) auf **`0,407–0,454`** — rund `65–77 %` des Restfehlers sind rein nicht-linear.
2. **Ehrliches `H34`-Fehlerbudget (`H49a`, `N = 200`):** **`55,6–75,5 %`** aller verbleibenden Fehler bei `GPA + Drop-PC1` macht das Empfängermodell bereits nativ auf reinem Klartext (`Qwen3-1.7B` nativ `67,0 %`, `Mistral-7B` nativ `55,0 %`). Nur **`5,5–14,5 %`** aller Aufgaben (`11–29/200`) sind reine Brückenfehler; gleichzeitig rettet die Brücke `+26` bis `+54` native Fehler je Paar.
3. **Linearer 10-Hop-Ring vs. echter Transformer-Loop (`H49b`):**
   - Im vollen `1536-D`-Raum sind `77,7–87,4 %` der quadrierten Span-Abweichung orthogonales Kontext-Rauschen (`0,0 %` in der naiven `< Δ/2`-Kugel, aber **`90,3–96,2 %`** `1-NN`); im `8-D`-Konzept-Subraum springt der Anteil in `< Δ/2` auf **`39,8–68,0 %`** bei identischer `1-NN`-Trefferquote.
   - Ein **linearer 10-Hop-Ring** (`Mistral → Phi-3.5 → Qwen3 → SmolLM2 → 14B → ...`) bleibt trotz Ring-Holonomie (`0,8718`) stabil (`1-NN: 89,5 % → 88,7 %`, `H34: 86,0 % → 73,0 %`).
   - Sobald der Zustand aber durch **echte nicht-lineare Transformer-Schichten (`L1..L16`)** läuft, **kollabiert der analoge Kanal in 3 Hops** (`1-NN: 82,3 % → 55,2 % → 21,8 %`; `H34: 60,0 % → 19,0 % → 17,0 %`), während **diskretes Einrasten** im GPA-Raum den Drift bei **`0,0 pp`** hält (`1-NN: 86,8 % → 88,7 % → 88,7 %`; `H34: 48,0 %` konstant). *(Ehrlicher Trade-off: Bei `k = 1` kostet die 1-Token-Prototyp-Kompression Auflösung gegenüber dem vollen Analog-Span; ab `k ≥ 2` verhindert nur Regeneration den Kollaps. Elementare Lean-4-Lemmas direkt unter [`proofs/PlatosKeyRegeneration.lean`](proofs/PlatosKeyRegeneration.lean), reproduzierbar via `lean proofs/PlatosKeyRegeneration.lean`.)*

---

## Teil 5 — Offizieller Stanford-`8.800`-Fakten-Check (`H57`), Architektur-Unabhängigkeit (Mamba/SSM & Sparse MoE), Pointer vs. Payload, Konvexe Hülle & Low-Rank-Bus (`H50`–`H54`, `H57`)

<p align="center">
  <img src="assets/h57_stanford_8800_bidirectional.png" width="98%" alt="Offizieller Stanford-8800-Fakten-Benchmark: bidirektionaler Transfer und Missed-Fact-Rettung über Mamba-SSM, OLMoE, Phi-3.5 und Mistral-7B-v0.3 (H57)" />
</p>

- **Direkte Validierung auf Stanfords `8.800` Wikidata-Fakten (`H57`, [`results/h57_stanford_8800_official/`](results/h57_stanford_8800_official/), `train = 6.149`, `test = 1.325`, `"Fact: "`-Präfix, `0` Klartext-Zielwörter, `n = 300` Paare):**
  - Unter Stanfords `"Fact: "`-Präfix sind alle 4 Modelle spike-frei (`r90 = 781–1.082`, `0` Ausreißer; `Mistral-7B-v0.3` Zero-Shot-Recall `71,0 %` vs. `70,8 %` in Stanford Tab. 1). Rohes `PlatosKey` läuft direkt ohne `Drop-PC1`.
  - **Bidirektional `Falcon-Mamba-7B (0 Attn)` ↔ `Mistral-7B-v0.3`:** `Mamba → Mistral` erreicht **`29,3 %`** (`69,8 %` Retention, Shuffled `1,0 %`, Unseen `15,2 %`, Missed-Fact-Rettung **`34,1 %`** vs. `11,8 %`); rückwärts **`Mistral → Mamba`** erreicht **`48,3 %` roh / `50,0 %` Drop-PC1** (**`76,5 %` Retention** vs. `65,3 %` Within-Model, **Unseen `36,7 %`**, Shuffled `1,0 %`, Missed-Fact `16,2 %` vs. `4,5 %`).
  - **`OLMoE-1B-7B (64 Experten)` ↔ `Mistral-7B-v0.3`:** `OLMoE → Mistral` **`32,3 %`** (**`77,0 %` Retention**, Missed-Fact `25,0 %` vs. `10,4 %`); rückwärts `29,3–30,0 %` (`47,9 %` Retention). `Phi-3.5 ↔ Mistral`: `29,0 %` (`69,0 %` Ret.) / `36,3 %` (`66,1 %` Ret., Unseen `22,4 %`, Missed-Fact `18,0 %` vs. `2,4 %`).

<p align="center">
  <img src="assets/h50_h54_architecture_and_boundaries.png" width="98%" alt="Architektur-Unabhängigkeit (H52), Pointer vs. Payload (H50), Konvexe-Hülle-Gesetz & Frühere Tokens (H51/H53) und Low-Rank-Bus (H54)" />
</p>

Alle Rohdaten der kontrollierten `H50`–`H54`-Tests liegen unter [`results/h50_h54_arch_boundaries/`](results/h50_h54_arch_boundaries/):

1. **Unpräfixierte Spektral- & Architektur-Probe (`H52`, `N = 200`):**
   - **Reines State-Space-Modell (`Falcon-Mamba-7B-Instruct`, `64` SSM-Schichten, `0` Attention):** **`0 / 64` Schichten mit `r90 = 1`** (`L32 top1_var = 12,38 %`, `r90 = 72`; unter anderem Maß zeigt `arXiv:2611.08303` ebenfalls Erst-Token-Anziehung in Mamba). Auf den unpräfixierten Ankern trägt bereits **rohes Gl. (1)** (`Mamba-7B → Qwen3-1.7B`: **`75,5 %`** roh → **`82,5 %`** `+Drop-PC1`, Swap **`71,5 %`**; `→ Mistral-7B`: **`71,5 %`** roh).
   - **`64`-Experten-Sparse-MoE (`OLMoE-1B-7B-Instruct`):** **`13 / 16` Schichten mit `r90 = 1`** auf unpräfixierten Ankern (`5,5 % / 0,0 %` roh → **`74,5 % / 61,5 %`** mit `Drop-PC1`); unter Stanfords `"Fact: "`-Präfix (`H57`) läuft es direkt roh.
2. **Pointer vs. Payload (`H50`, `Qwen3-14B → Mistral-7B`):** Mittlere Entity-Schicht (`L18→L14`) überträgt gespeicherte Suchschlüssel (`46,4 %`), aber **`0,0 %` (`0/80`)** neue Payloads in blinde Empfänger. Die späte Readout-Schicht (`L34→L26`) überträgt echte neue **`1`-Token-Wörter** in einen blinden Empfänger (**`57,5 %`**, Swap **`52,5 %`** vs. `0,0 %` blind), scheitert aber bei `2`-stelligen Ziffern-Zahlen (`0,0 %` — 1-Token-Readout-Mauer).
3. **Konvexe-Hülle-Gesetz (`H51`, `N = 200`):** Bei `0 %` exakter Begriffs-Überlappung innerhalb derselben Domäne hält der Transfer (`Mistral → Qwen3`: **`56,0 %`**, Swap **`65,0 %`**; `Phi-3.5 → Qwen3`: **`79,0 %`**, Swap **`72,0 %`** — löst den Widerspruch zwischen Viviens `63,5 %` und `H35` auf); außerhalb der Domäne bricht er auf **`3,5–5,5 %`** ein.
4. **Kausaler Test von S. 6 „earlier tokens“ (`H53`, `N = 200`):** Voller Multi-Token-Span schlägt `1`-Token-End-Patching um **`+31,0` bis `+33,0 pp`** (`40–41 % → 71–74 %`, Swap `+36` bis `+38 pp`); doppeltes `L1 + L8`-Patching schadet (`30,0–38,5 %`).
5. **Effektive Dimension (`H54`, `r = 8..1024, full`):** `r = 256` trägt `91,5–95,1 %` auf `Mistral → Qwen3`; bei `Phi-3.5 → Qwen3` reichen schon **`r = 64`** (`2,1 %` Breite) für `100 %` Full-Rank auf Data (`74,0 %`), und Low-Rank-PCA übertrifft Full-Rank durch Parallaxe-Entrauschen (`r = 128`: **`81,0 %`** Data, `+7,0 pp`; `r = 1024`: **`60,0 %`** 2-Hop, `+4,5 pp`).

---

## Teil 6 — Jenseits von Faktenabruf: Abstrakte Verhaltens-Schemas & die 60-Token-Steuerungsgrenze (`H55`–`H56b`)

<p align="center">
  <img src="assets/h55_h56_behavioral_schemas_pareto.png" width="98%" alt="Abstrakte Verhaltens-Schemas (H55) vs. 60-Token-Steuerung und Alpha-Pareto-Grenze (H56-H56b)" />
</p>

Alle Rohdaten liegen unter [`results/h55_h56_behavioral_schemas/`](results/h55_h56_behavioral_schemas/). Getestet über `4 × 2 = 8` indirekte menschliche Interaktions-Schemas ohne jedes Zielwort im Text (`0` Leaks; Mikro `refusal`/`apology`, Meso `brewing`/`tidying`, Arbeit `debugging`/`reviewing`, Makro `bonding`/`bargaining`; `192` EN + `64` Zero-Shot-DE + `48` Out-of-Pattern-Szenen):

1. **Was ein einzelner Vektor zuverlässig trägt (`H55`, späte Schicht):** `Qwen3-14B → Mistral-7B` erreicht **`100,0 %` EN / `100,0 %` DE** `1-NN`, **`87,5 %` EN / `89,1 %` DE / `87,5 %` Swap** blinde `1`-Token-Weichenstellung (Baseline `12,5 %`) und **AUROC `0,980–0,997`** bei gestörten/fremden Szenen; `Falcon-Mamba-7B (0 Attn) → Qwen3-1.7B` erreicht **`97,9 %` EN / `89,1 %` DE** `1-NN` und **AUROC `0,929`** (gebrochen).
2. **Wo derselbe einzelne Vektor bricht (`H56` & `H56b`, 60 freie Tokens im völlig blinden `Mistral-7B` ohne Szene/Liste):**
   - Spätes `1`-Token-Patching (`L26`) kollabiert auf **`0,0–4,2 %`** (bestätigt `H50`: `L26` kippt nur Token `1`).
   - Persistente Mittel-Schicht-Steuerung (`L16`, `α ∈ {0.0, 0.25, 0.5, 0.75, 1.0, 1.5}`) steigt für **beide Geber (`Qwen3-14B` und reines SSM `Falcon-Mamba-7B`)** monoton auf **`44,8 %`** beim stabilen Knie **`α = 1,0`** (`99–100 %` Kohärenz vs. `76,0 %` nativ; z. B. schreibt das blinde `Mistral-7B` aus einem Mamba-Vektor spontan über *„the aroma of freshly brewed coffee... pouring dark liquid into a waiting cup“* bzw. *„developer creates a test case... raises a pull request“*).
   - Ab **`α = 1,5`** fällt die Kohärenz abrupt auf **`77,1 %`** (Wiederholungsschleifen und Satz-Kollisionen wie *„hot water and honey she steeped in the kettap“*), und beim Counterfactual-Swap überstimmt der reale Prompt im KV-Cache den Einzelvektor (`43,8–62,5 %` Old-Leak vs. `15,6–25,0 %` Übernahme — bestätigt `H53`).

---

## Teil 7 — Ehrliche Grenzen, Falsifikationen & DDD-Architektur

1. **Zero-Shot-Grenze (`H35` / `H36b` / `H38b`):** Auf 9 ungesehenen Bezeichnern (`0 %` Überlappung) fallen **alle** Methoden auf **`4,0–8,0 %`**.
2. **Breiten-Engpass (`H40`):** `Mistral (4096) → Qwen3 (2048) → Phi-3.5 (3072)` fällt auf **`14,5 %`**.
3. **Sample-Size-Unterbestimmung bei Dark Memory (`H48`, ehrlicher Nullbefund):** Auf nur `180` Fakten (`n_train = 88–99 << d = 2048–5120`, [`results/h47_h48/`](results/h47_h48/)) bleiben `0/5` Dark Memories gerettet (`both_ok_kept = 44,3 %` vs. `31,4 %` Negativkontrolle) — direkter Beleg, dass volle Fakten-Rotationen `n > d` Anker erfordern. Nebenbefund: Durch das `"Fact: "`-Präfix (`0` `pos 0`-Anker) fiel `Qwen3-14B L20` `top1_var` von **`99,89 %`** auf **`13,34 %`**.
4. **Architektur-Folgerung (DDD / Data Dictionary):** Eindeutige Fachbezeichner senken die Subraum-Überlappung von `1,0` auf **`0,023–0,040`** (`--suite h17_ddd`). In Kombination mit nativen Zahlen/Operatoren (Kanal A) entsteht eine schnelle, gradientenfreie **Bounded-Context-Schnittstelle** über einem klar definierten Fachvokabular.

---

## Teil 8 — Reproduktion & Lizenz

Hardware: **NVIDIA DGX Spark (GB10, 128 GB Unified Memory)** (`bfloat16` Gewichte, `float64` SVD/Procrustes, Greedy-Decoding, `seed = 42`, `rng = 123`). Alle vollständigen CLI-Aufrufe, die elementaren Lean-4-Lemmas und der komplette Hypothesen-Index (`H16`–`H57`) stehen in der englischen [README.md](README.md) und den Roh-JSONs unter [`results/`](results/).

Aufbauend auf: Vivien Cheng, Jerry Liu, Stuart H. Sul, Yasa Baig, Morris Yau, Christopher Ré (2026), *Plato's Key: The Shared Geometry of Language Models* (`https://github.com/HazyResearch/platos-key`).  
Autor: Asvet Jasari (Technische Fakultät, CAU Kiel — unabhängige empirische Studie). Veröffentlicht unter der [MIT-Lizenz](LICENSE).
