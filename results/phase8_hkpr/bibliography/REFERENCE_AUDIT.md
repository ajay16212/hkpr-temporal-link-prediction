# HKPR bibliography audit (2026-12-23)

**Input:** `C:\Users\Amma\Downloads\HKPR_50_Verified_References.md`, the "attached list" (50 entries).
**Output:** `HKPR_REFERENCES_IEEE.md` (final 50, grouped by section).
**Scope limits:**
- No experiment was run. No result, frozen file or `docs/` file was changed, and nothing was pushed.
- No BibTeX file was created. The citation policy makes `docs/references.bib` the only BibTeX source, and creating it needs approval (see §7).

## 1. Cross-check against the existing reference manifest

The attached list mentions an `IEEE_References.txt` and a `Reference_Manifest.csv`. **Neither exists on this machine.**

What was found instead:

| Source | Content | Use |
|---|---|---|
| `results/phase8_hkpr/NOVELTY_VERIFICATION.md` | the project's prior-work record for HKPR, with DOIs | treated as **the existing manifest** |
| `results/phase8_hkpr/FINAL_REPORT.md` §7 (line 179) | names the prior work the claim boundary relies on: HTNE, M2DNE, Know-Evolve, DyRep, SLRC, THP, SAHP, DIN | cross-checked |
| `docs/references.bib` | **does not exist** | — |
| `C:\Users\Amma\Downloads\citeo.bibtex` | 56 unrelated entries (Hinton/Bengio works, many arXiv) | **not a manifest for this paper; ignored** |
| `results/phase6_final/phase6_reference_identity_audit.csv` | dataset/query identity hashes, not bibliography | not relevant |

**Main finding:** the attached list **omits six works** that FINAL_REPORT §7 and NOVELTY_VERIFICATION already cite as the prior work bounding HKPR's claim: M2DNE, Know-Evolve, DyRep, SLRC, THP and SAHP. TREND (a Hawkes-process GNN, WWW 2022) is also in NOVELTY_VERIFICATION and is missing.

A related-work section that states "Hawkes intensities for temporal links are prior work" without citing these would under-attribute prior work. They were therefore added (§3).

DIN and HTNE are present in both lists.

## 2. Verification of the attached 50

### 2.1 Method
- `verify_bibtex` and `verify_reference` checked title, first author and year against OpenAlex, Crossref and OpenAIRE.
- Crossref `works/<doi>` was then queried directly for authors, pages, volume and issue on the entries that matter most.
- The NeurIPS proceedings page and three PMLR pages were read directly.

### 2.2 Result
- 48/50 matched by DOI or title.
- [26] Sarıyüce (old numbering) was flagged "mismatch" only because of the LaTeX escape in my query. The OpenAlex record gives "Ahmet Erdem Sarıyüce", the sole author, so the entry is correct. It is dropped anyway for priority reasons (§3).
- [50] Holm: not found by title in the indexes (detailed in §2.3).

**No invented references were found.**

OpenAlex sometimes gives the online-first year (for example 2025 for [1], [2], [18], [19], [21], [22], [3]=2023). The final list uses the **issue year**, as the attachment does; this is correct for IEEE style.

### 2.3 Metadata discrepancies and how they were resolved

| # (old) | Issue | Resolution | Evidence |
|---|---|---|---|
| [7] CRAFT | OpenAlex gives the first author as "Yi Lu"; the attachment gives "L. Yi" | **"L. Yi" is correct.** Crossref deposits given name "Lu", family name "Yi". The NeurIPS page prints "Lu Yi, Runlin Lei, …". OpenAlex has the name order reversed. pp. 2672–2700 (Crossref). This closes the [verify] in NOVELTY_VERIFICATION. | NeurIPS 2025 abstract page; Crossref `10.52202/085713-0084` |
| [11] GraphMixer | Its verification line linked arXiv 2302.11636; the index match also resolved to the arXiv DOI | **arXiv link removed** under the no-preprint rule. Cited via the ICLR 2023 OpenReview forum. The forum page returned a browser-verification wall, so the ICLR record itself was not read: **[verify]**. | fetch log |
| [39] Cornell et al. | The index match resolved to the arXiv DOI | Cite the PMLR v296 workshop record only. It was confirmed: 4 authors, pp. 37–46. | PMLR page |
| [50] Holm 1979 | DOI 10.2307/4615733 | **Confirmed failing.** doi.org and Crossref both return HTTP 404 (2026-12-23). Use the JSTOR stable URL. The JSTOR page itself was not fetched; vol. 6, no. 2, pp. 65–70 come from the attachment's JSTOR check. | fetch log |
| [40]→new [40] Lee | Crossref page "1-1", no volume | Kept as **[early access]**; no pages invented. | Crossref |
| [24] Han et al. | Crossref: no pages or volume (published 2026-11-14) | Early access. **Dropped** for priority reasons (§3), which also removes one open early-access item. | Crossref |
| [32] RepeatNet | "M. De Rijke" | IEEE style keeps the particle in lower case: "M. de Rijke". Crossref capitalises it as deposited; either is defensible. | — |
| [35] FLIP | Crossref gives "Young-guk Ha" | "Y.-G. Ha", as in the attachment. | Crossref |
| [33]/[34] (new [24]/[25]) | — | Vol./no./pp. confirmed: 36(8):15569–15575; 37(11):6044–6054. The second is the Nov. 2026 issue. | Crossref |

### 2.4 Still open in the final list
1. **[11] GraphMixer:** the ICLR OpenReview record could not be read automatically. The attachment's corroboration is a university repository plus arXiv, and arXiv is not admissible. Check it by hand in a browser.
2. **[32] DyRep:** the same OpenReview wall. The OpenAIRE index has a DBLP title record ("DyRep: Learning Representations over Dynamic Graphs."), but the author list and forum ID come from the existing project record, not from a page read today. Check by hand.
3. **[50] Holm:** read the JSTOR stable page once by hand, to confirm the URL and the pages.
4. **[40] Lee:** early access. Re-check for final volume and pages before submission.

## 3. Changes: what was added and what was dropped (still 50)

The attachment itself said that [19], [26], [27] and [28] are low priority and should be replaced if better sources are needed. It also said UCI might need its own citation. I made eight swaps.

**Added (all verified unless marked):**

| New # | Work | Why |
|---|---|---|
| [22] | M2DNE, CIKM 2019, doi 10.1145/3357384.3357943, pp. 469–478 | cited in FINAL_REPORT §7; temporal-network Hawkes embedding |
| [23] | TREND, WWW 2022, doi 10.1145/3485447.3512164, pp. 1159–1169 | in NOVELTY_VERIFICATION; Hawkes-based inductive GNN |
| [29] | Know-Evolve, ICML 2017, PMLR 70:3462–3471 | cited in FINAL_REPORT §7. It has no non-arXiv DOI; the PMLR record was read. |
| [30] | THP, ICML 2020, PMLR 119:11692–11702 | cited in FINAL_REPORT §7; attention-parameterised intensity. PMLR read. |
| [31] | SAHP, ICML 2020, PMLR 119:11183–11193 | the same. PMLR read. |
| [32] | DyRep, ICLR 2019 **[verify]** | cited in FINAL_REPORT §7; the closest graph point-process model with attention |
| [36] | SLRC, WWW 2019, doi 10.1145/3308558.3313594, pp. 1977–1987 | cited in FINAL_REPORT §7; Hawkes repeat consumption, "high" overlap in NOVELTY_VERIFICATION |
| [46] | Panzarasa, Opsahl, Carley, JASIST 60(5):911–932, 2009, doi 10.1002/asi.21015 | the original source of the UCI messages network **[verify lineage, §5]** |

**Dropped** (all verified and genuine; kept as alternates if the prose needs them):

| Old # | Work | Reason |
|---|---|---|
| [19] | Hu et al., KBS 2025 (snapshot transformer) | low priority (the attachment's own note); discrete snapshots |
| [21] | Yu & Liu, TCYB 2026 (community walks) | walk-based structure is covered by [12] TPNet |
| [22] | Qin et al., TPAMI 2026 (neural CDEs) | a different paradigm; no claim in the manuscript depends on it |
| [23] | Zhao et al., IEEE Access 2025 (hypergraph enclosing subgraph) | the enclosing-subgraph line is covered by [17] |
| [24] | Han et al., Sci. Rep. 2026 | early access, peripheral |
| [26] | Sarıyüce, Discover Data 2025 | low priority (the attachment's own note) |
| [27] | Dileo et al., Mach. Learn. 2024 | low priority; HKPR uses no text |
| [28] | Jiang et al., PLOS One 2026 | low priority (the attachment's own note) |

These swaps are editorial choices and are easy to undo. If the supervisor prefers a different trade-off, swap in an alternate.

Considered and **not** added:
- **Chorus** (SIGIR 2020): verified, but SLRC already covers the overlap.
- **Pointer-generator** (ACL 2017): verified, but only relevant if the text discusses copy mechanisms.
- **Vaswani et al. 2017:** NeurIPS 2017 has no DOI. Add it only if the method section explains attention from first principles.
- **TGAT and TGN:** no readable peer-reviewed record; see §6.

**Old→new number map**, for the attachment's section notes:
- I and II-A are unchanged: [1]–[17].
- [18]→[18]; [20]→[19]; [25]→[20].
- [29]→[21]; [33]→[24]; [34]→[25]; [35]→[26]; [36]→[27]; [37]→[28].
- [30]→[33]; [31]→[34]; [32]→[35]; [38]→[37].
- [39]–[41]→[38]–[40]; [42]–[45]→[41]–[44].
- [46]→[45]; [47]→[47]; [48]→[48]; [49]→[49]; [50]→[50].

## 4. Closest prior work compared with HKPR's formulation

**HKPR (from `MATHEMATICAL_FORMULATION.md`; status: implemented and frozen):**
- For a query–candidate pair, CRAFT's attention logits s_m are recomputed without the mask over the visited history set 𝒱.
- A normalised exponential kernel π_j(m) = softmax_𝒱(−Δ_m/θ_j) gives φ_j = LSE_𝒱(s_m + log π_j). The kernel log-mass κ = LSE_𝒱(−Δ/θ_j), clipped at −20, is kept separately.
- The 16 features (12 φ, 3 κ, 1 indicator) enter a zero-initialised adapter whose output is added to CRAFT's score.
- No point-process likelihood or compensator is fitted. The output is a candidate-ranking score, trained with the backbone's ranking loss.
- Identity: e^{φ+κ} = Σ_𝒱 e^{−Δ/θ} e^{s}, a Hawkes-like sum of excitations over the history set.

**Access labels:**
- **A** = abstract read today (OpenAlex, 2026-12-23).
- **R** = existing project record (NOVELTY_VERIFICATION; content marked [verify-text] there).
- **M** = metadata only.
- No full text was read in this pass, so every row is **status: cited/abstract-level, not full-text verified**.

| Work | Where the kernel or attention acts | Normalisation | Likelihood fitted? | Output | Overlap with HKPR | Access |
|---|---|---|---|---|---|---|
| HTNE [21] | Hawkes intensity over a node's neighbourhood-formation sequence. Embedding interactions give base rate and influence; attention weights historical neighbours. | attention over history (softmax) | yes (Hawkes-style objective) | embeddings; "arrival rate" used for recommendation | **High in spirit:** a sum of time-decayed influences from history, scored for a target. It differs in fitting an intensity and in using embedding products, not a ranker's attention logits. | A |
| M2DNE [22] | Edge formation as temporal events (micro), plus network-scale dynamics (macro) | — | yes (event modelling) | embeddings | moderate: Hawkes-style temporal excitation | A |
| TREND [23] | Hawkes-process GNN; event and node dynamics | — | yes (Hawkes-based) | inductive embeddings | moderate | A |
| DNRHP [24] | Hawkes point process models edge formation, using historical edges and structural evolution | — | yes (likelihood of future connections) | node representations | moderate–high; same "past-event influence" idea | A |
| SDGRL [25] | Hawkes processes model event interactions, including excitation and inhibition; self-supervised | — | yes (self-supervised Hawkes objective) | task-agnostic embeddings | moderate; the objective and output differ | A |
| FLIP [26] | factorised edge-event intensity; query-conditioned routing (title and attachment note only) | unknown | intensity-based (from the title) | link prediction | **Unknown. Potentially high, and must be read.** No abstract was available from OpenAlex or Elsevier. | M |
| SimHawNet [27] | Hawkes-style generative network simulation (thinning) | — | yes (generative) | simulated networks | low; generative, not ranking | A |
| Long-memory LP [28] | Bayesian discrete-time model with Gegenbauer long-memory operators | — | Bayesian | link probabilities | low; it is a counterpoint to a single exponential decay | A |
| Know-Evolve [29] | neural intensity for temporal knowledge-graph facts | — | yes (TPP likelihood) | intensity and ranking of entities | moderate | R |
| THP [30], SAHP [31] | self-attention over event history parameterises the intensity | softmax attention | yes (TPP log-likelihood) | intensity | **High in form:** attention over the history feeds an excitation intensity. They differ in fitting a likelihood over event sequences, not reading out a link ranker's logits with a fixed kernel. | R |
| DyRep [32] | graph TPP; temporal attention over neighbours; intensity per node pair | softmax attention | yes | intensity and embeddings | **High in form**; the closest graph-TPP analogue | R [verify] |
| DIN [33] | target-conditioned attention over user history | **does not normalise** (softmax dropped, so the weights keep evidence intensity) | no | CTR score | **High in spirit:** "don't normalise, keep evidence mass". HKPR's κ/φ split is related. HKPR keeps the log-mass explicitly and adds a time kernel; DIN has no time kernel. | R |
| TiSASRec [34] | time-interval embeddings inside self-attention | softmax | no | next-item ranking | moderate: time enters the attention, but as embeddings, not as a multiplicative kernel on the partition sum | R |
| RepeatNet [35] | repeat-vs-explore mixture with attention over the session | softmax | no | next-item distribution | moderate (the repeat channel) | R |
| SLRC [36] | Hawkes intensity inside collaborative filtering: short-term plus lifetime effects per item | — | fitted within the CF objective | repeat-consumption ranking | **High:** a Hawkes excitation sum as an additive ranking feature. It differs in having no attention-logit coupling. | A |
| Yan & Xie [37] | LSTM plus power-law Hawkes for next-item recommendation | — | Hawkes component | next-item ranking | moderate | A |
| TPNet [12] | time-decayed temporal-walk matrices, via random-feature projection | — | no | link prediction | moderate: exponential time decay of structural history, in a different representation | A |
| FDMDyG [19] | frequency-domain multi-scale encoding (from the title) | unknown | unknown | representations | multi-scale temporal modelling is not novel per se | M |
| CRAFT [7] | cross-attention between the candidate and the source's history | softmax | no | ranking score | the backbone; HKPR re-reads its logits | A |

**Assessment (status: abstract-level; not a novelty certificate).**

Each of these elements has a published precedent:
- exponential or Hawkes excitation over interaction history: [21]–[25], [29]–[32], [36];
- attention combined with excitation: [21], [30]–[32];
- unnormalised, mass-preserving target attention: [33];
- additive Hawkes ranking features: [36];
- multi-scale temporal decay: [12], [19].

No abstract read today describes a **fixed-kernel log-partition readout of an existing ranker's recomputed attention logits**, with the kernel log-mass kept as a separate feature and the result fed back as a zero-initialised residual. Absence from 11 abstracts is not evidence of novelty, however.

The defensible wording is the one already in FINAL_REPORT §7: a specific diagnosis and readout for the CRAFT-R ranker, with the Hawkes connection described as *inspired by*, not as a fitted process.

**Must read in full before manuscript claims:** FLIP [26] (no abstract obtained), DyRep [32], THP [30], SAHP [31], DIN [33], SLRC [36], HTNE [21], DNRHP [24] and SDGRL [25].

Suggested wording to avoid:
- "first Hawkes-based link predictor";
- "novel use of exponential kernels";
- "unlike prior work, we do not normalise attention" (DIN already does this).

## 5. Dataset provenance (blocks the citation of [45]/[46])

Repo evidence:
- `results/causal_v1/RESEARCH_LEDGER.md` L33–L34 (lines 4124–4172): the local UCI file was **converted from TGB's `ml_tgbl-uci.pkl`** to the DyGLib layout by `scripts/convert_uci_to_dyglib.py`. Wikipedia is used as TGB `tgbl-wiki`. MOOC and Reddit came from the CRAFT/DyGLib downloads (JODIE lineage, [9]).
- `PROJECT_MASTER_STATUS.md` line 67: "UCI, MOOC, Wikipedia (TGB tgbl-wiki), and Reddit (JODIE Reddit)".

Implications:
- The attachment's safeguard, "do not call CRAFT-loader datasets TGB datasets", is **too strong for UCI and Wikipedia**: their files do derive from TGB packages. They are not TGB *benchmark results*, however, and TGB leaderboard numbers must still not be imported.
- `tgbl-uci` is **not one of the datasets in the TGB NeurIPS 2023 paper** [45] (from memory: **[verify]**). It was added in a later TGB package release. So [45] alone does not cite UCI's origin, and the original source, Panzarasa et al. [46], should be cited as well.
- I did not re-confirm that the Phase 8 runs use this same converted file. Check the CRAFT loader path used by Phase 8, or add a line to REPRODUCIBILITY_MANIFEST.
- Wikipedia/Reddit/MOOC: cite [9] (JODIE), which released them. For Wikipedia, also cite [45] for the `tgbl-wiki` packaging.

## 6. Open issues to resolve before manuscript writing

1. **GraphMixer [11] and DyRep [32]:** read both ICLR OpenReview records by hand (automated fetch was blocked). Until then they stay **[verify]**.
2. **Holm [50]:** confirm the JSTOR stable URL by hand; the DOI is dead (404).
3. **FLIP [26]:** no abstract could be retrieved. Read the full text; it may be the closest 2026 competitor (intensity plus query-conditioned routing).
4. **Full-text reads** for the rows marked high in §4, before any novelty sentence is written. NOVELTY_VERIFICATION's content statements are also still [verify-text].
5. **Dataset lineage (§5):** confirm the Phase 8 UCI and Wikipedia files and the TGB package version. Decide whether `tgbl-uci` is cited via [45], [46] or both.
6. **TGN, TGAT and the Transformer:** FINAL_REPORT line 205 names TGN as a baseline that was not run. TGN has no peer-reviewed record (open item in the citation policy; the supervisor must decide). TGAT (ICLR 2020) and Vaswani et al. (NeurIPS 2017) have proceedings records, but neither was read today. If the text names any of them, add a verified record by swapping out an alternate.
7. **TRACE:** a technical report and code only; not a numbered reference (see the footer of `HKPR_REFERENCES_IEEE.md`). Record the commits for TRACE, LocalGlobal and CRAFT.
8. **[40] Lee:** early access. Re-check before submission.
9. **Numbering:** renumber by actual first citation once the prose exists.

## 7. Proposed, not done

- **Create `docs/references.bib`** with these 50 entries, as the single BibTeX source required by the citation policy. This is a `docs/` change and needs your approval.
- **Update `NOVELTY_VERIFICATION.md`** to close the CRAFT author-order [verify] (resolved: "Lu Yi") and to add DNRHP, SDGRL and FLIP. I did not edit it, because it is a Phase 8 record.
