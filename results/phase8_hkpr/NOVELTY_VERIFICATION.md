# Targeted novelty verification (Phase 8; 2026-12-20)

Scope: six works named for comparison, plus TREND, the one Hawkes-based temporal graph method that came up while checking HTNE. This is not a literature survey.

**Bibliographic status:** every peer-reviewed record below was confirmed against Crossref (title, first author, year, DOI) with the reference-lookup tool.

**Content status:** content statements are from my knowledge of these papers. I did not re-read their full texts in this session, so each carries **[verify-text]** until someone checks it against the PDF.

| Work | Record (verified) | What it does (content [verify-text]) | Overlap with HKPR | Overlap with HKPR_RXM |
|---|---|---|---|---|
| DIN, Zhou et al., KDD 2018 | doi:10.1145/3219819.3219823 | Target-aware attention over a user's behaviour history. It deliberately **drops softmax normalisation** to keep the "intensity" of interest. | **High in spirit.** HKPR's argument that the softmax discards the log-partition (P1), and that the partition carries signal, is anticipated by DIN's design choice. HKPR's distinct parts are the exact shift-invariance analysis inside CRAFT-R (including the discarded query–key-bias term) and the continuous-time kernel. | Low |
| TiSASRec, Li et al., WSDM 2020 | doi:10.1145/3336191.3371786 | Self-attention with embedded, clipped relative time intervals. | Medium: time-aware attention. It has no exponential-kernel partition and no intensity identity. | Low |
| HTNE, Zuo et al., KDD 2018 | doi:10.1145/3219819.3220054 | Hawkes neighbourhood-formation intensity: base rate plus history excitation, with embedding-distance affinities and exponential time decay. | **High.** HKPR's P2 (exp(φ+κ) is an exponential-kernel intensity over the history with learned affinities) is the same modelling idea. Difference: HKPR reads the exact partition out of a trained cross-attention ranker as features (with learnable multi-scale θ) instead of fitting a Hawkes likelihood. **HKPR must not claim the Hawkes-intensity view as new.** | Low |
| TREND, Wen & Fang, WWW 2022 | doi:10.1145/3485447.3512164 | Hawkes-process-based temporal GNN with event and node dynamics. | Medium to high on the Hawkes framing. | Low |
| Pointer-generator, See et al., ACL 2017 | doi:10.18653/v1/p17-1099 | A learned gate mixes the generation distribution with a copy distribution over the source. | None | **Same functional form.** RXM is a gated copy/generate mixture. |
| RepeatNet, Ren et al., AAAI 2019 | doi:10.1609/aaai.v33i01.33014806 | Repeat/explore mixture for session recommendation: a learned mode probability mixes a repeat (copy over session items) and an explore distribution. | None | **Same structure, in recommendation.** RXM differs only in its copy distribution (ordinal continuous-time recency over an unbounded per-source history) and its causal gate statistics. **No novelty is claimed for RXM's mixture.** |
| CRAFT | ~~Peer-reviewed record **not found**~~ — **corrected 2026-12-22, see below** | The backbone whose code we use (`D:\R\CRAFT`). | n/a | n/a |

- ~~**CRAFT citation rule:** under the supervisor rule (no preprints), CRAFT may be cited only once a peer-reviewed version is identified **[verify]**.~~ Superseded by the correction below.

## Correction and extension (2026-12-22)

**CRAFT's publication status — corrected.** The 2026-12-20 "not found" entry above was wrong. It contradicted the Phase 7 record (`results/phase7_final/NOVELTY_ASSESSMENT.md`, which gives NeurIPS 2025 and DOI 10.52202/085713-0084). Today's recheck:
- `verify_reference` returned **verified** (Crossref title match, score 1.0, year 2025, DOI 10.52202/085713-0084).
- `lookup_reference` gives OpenAlex W4414586179: *Future Link Prediction Without Memory or Aggregation*, venue "Neural Information Processing Systems", 2025. The OpenAlex author list is Yi Lu, Runlin Lei, Fengran Mo, Yanping Zheng, Zhewei Wei, Yuhang Ye.
- The given-name/surname order of the first author differs between records ("Yi, L." in Phase 7, "Yi Lu" in OpenAlex) **[verify]** against the NeurIPS proceedings page before typesetting the bibliography.
- **CRAFT is citable as a peer-reviewed NeurIPS 2025 paper:** doi:10.52202/085713-0084; proceedings record https://proceedings.neurips.cc/paper_files/paper/2025/hash/036912a83bdbb1fd792baf6532f102d8-Abstract-Conference.html (the URL is taken from the Phase 7 record and was not re-fetched today).
- **Likely cause of the 2026-12-20 miss:** a title search worded differently from the paper's title ("CRAFT" is a method name, not part of the title). The miss was not a missing record.

**Closest prior work for HKPR — extended check.** Scope: works that model link or item recurrence as a learned, exponentially decaying intensity over an entity's own event history. This is a targeted check, not a survey; a gap here is not evidence of novelty.

| Work | Record | Content status | Overlap with HKPR |
|---|---|---|---|
| SLRC, Wang et al., WWW 2019 | doi:10.1145/3308558.3313594 (OpenAIRE, verified) | [verify-text] | **High, in the repeat-consumption setting.** It models an item's repeat consumption with a Hawkes-style intensity (base rate from collaborative filtering plus time-decaying excitation from past consumption). HKPR's "repeat count nests as a limit" result (P3) is in the same family. |
| Chorus, Wang et al., SIGIR 2020 | doi:10.1145/3397271.3401131 (Crossref) | [verify-text] | Medium: kernel functions over time intervals inside learned item representations. |
| M2DNE, Lu et al., CIKM 2019 | doi:10.1145/3357384.3357943 (OpenAIRE, verified) | [verify-text] | High on framing: like HTNE, a Hawkes-style micro-dynamics intensity with attention over historical neighbours, fitted as an embedding objective. |
| Know-Evolve, Trivedi et al., ICML 2017 | PMLR 70:3462–3471 (proceedings page read; the only DOI found is arXiv, so do not cite it) | Abstract read (paraphrased) | Medium: each fact is a point process whose intensity is modulated by an embedding score. The "intensity from embedding affinity" link-prediction view is established. |
| DyRep, Trivedi et al., ICLR 2019 | dblp/OpenAIRE record found; OpenReview page blocked by a browser challenge **[verify]** | [verify-text] | Medium: intensity-based link formation over dynamic graphs. |
| Transformer Hawkes Process, Zuo et al., ICML 2020 | PMLR 119:11692–11702 (proceedings page read; arXiv DOI not to be cited) | Abstract read (paraphrased) | Medium: attention-parameterised Hawkes intensity for event sequences. Not candidate ranking over a catalogue. |
| SAHP, Zhang et al., ICML 2020 | PMLR 119:11183–11193 (proceedings page read) | Abstract read (paraphrased) | Medium: self-attention summarises past events' influence on the intensity, with time-interval phase encoding. |

**Revised claim boundary (supersedes item 2 below where they differ).**
- **Not new:**
  - a Hawkes or point-process intensity for temporal link or item recurrence (HTNE, M2DNE, Know-Evolve, DyRep, SLRC);
  - attention-parameterised intensities (THP, SAHP);
  - keeping the attention mass instead of normalising it away (DIN);
  - target-aware cross-attention over history (CRAFT).
- **Remaining defensible contribution** (narrow; to be stated as such):
  - (a) the shift-invariance analysis showing what the CRAFT-R softmax readout discards, including the query–key-bias term;
  - (b) a 3,075-parameter, zero-initialised readout that puts exactly that log-partition back, under several learned exponential time scales, with nesting results P1–P3;
  - (c) matched-capacity official evidence. HKPR beats PARAM_MATCHED and CRAFT-R+A1 under FC on all four datasets, and beats TRACE on MOOC and Reddit. It does not beat TRACE on UCI or Wikipedia, and under STD it is not ahead of CRAFT-R+A1 on UCI or Wikipedia.
- **Not claimed:** novelty for (a)–(b) as a modelling idea in general. The claim is only that this specific diagnosis and readout for this ranker family was not found in the works checked.

## Consequences for the paper's claims
1. **Do not claim** as new: the Hawkes-intensity interpretation (HTNE, TREND), the "keep the attention intensity rather than normalise it away" idea (DIN), or the repeat–explore mixture (RepeatNet, pointer-generator).
2. **Defensible contributions:**
   - (a) a precise shift-invariance analysis of the target-aware softmax readout in this temporal-graph ranker, with a concrete instance: the query–key-bias prior that CRAFT-R computes and then discards;
   - (b) a 3,075-parameter readout that restores exactly that lost partition as multi-scale exponential-kernel features, with proved scope (P1–P3);
   - (c) matched-capacity evidence: HKPR beats PARAM_MATCHED (10,752 parameters) and CRAFT-R+A1 on 4 of 4 datasets, with mechanism attribution through matched ablations;
   - (d) the diagnostic finding that on UCI and Wikipedia every learned model studied stays close to, or below, a parameter-free recency rule (LocalGlobal);
   - (e) if it passes its screen, an exploratory note that a RepeatNet-style mixture closes part of that gap.
3. These limits must be stated in the manuscript's related-work and contribution sections.
