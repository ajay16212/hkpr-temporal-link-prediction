# HKPR bibliography: revision audit (2026-12-23)

This audit covers the second manuscript round. It answers the reviewer's reference comments (§4, A1–A5, Minor 20) and the second review report. The first-round audit, [REFERENCE_AUDIT.md](REFERENCE_AUDIT.md), is unchanged and still applies to the 50 entries it covered.

- **Generator:** `scripts/phase8_manuscript_bib.py`
- **Output:** `results/phase8_hkpr/manuscript/hkpr_references.tex`, with **55 entries** numbered in order of first citation. `scripts/phase8_manuscript_audit.py` checks this order.
- **Policy:** this follows the project citation policy. No preprints and no arXiv. A DOI or a peer-reviewed proceedings record is required. Anything unverified is marked `[verify]`.
- **Result:** the bibliography now has **0 `[verify]` markers** and no arXiv strings. Both facts are checked by the audit script.
- **No BibTeX file was created.** `docs/references.bib` would be the single source, and creating it is a docs/ change that needs approval. That question is still open.

## 1. Entries changed in this round

| Key | Change | Evidence used | Status |
|---|---|---|---|
| `trivedi2019dyrep` (DyRep) | `[verify]` removed | ICLR 2019 virtual-site poster record, `iclr.cc/virtual/2019/poster/800`: title, authors and "Poster" acceptance. The OpenReview forum page was blocked by a bot check here, so the forum URL is printed but was not read. | verified (proceedings record) |
| `cong2023graphmixer` (GraphMixer) | `[verify]` removed | ICLR 2023 virtual-site record, `iclr.cc/virtual/2023/poster/11024`: title, authors, accepted (notable top 5%). OpenReview was blocked by a bot check here. | verified (proceedings record) |
| `vaswani2017attention` | **added** (reviewer A2) | NeurIPS proceedings page (papers.nips.cc, 2017, hash 3f5ee243…): Advances in NIPS vol. 30. No pages are printed, because the proceedings page gives none that we could confirm. | verified (proceedings record); no DOI |
| `rendle2009bpr` | **added** (reviewer A3) | PMLR page `proceedings.mlr.press/r7/rendle09a.html`: UAI 2009, PMLR vol. R7, **pp. 460–469**. **Discrepancy:** the reviewer printed pp. 452–461. We use the PMLR page values. The original AUAI printing may be paginated differently; that was not checked. | verified (PMLR record); page numbers follow PMLR |
| `zhang2020cardinality` | **added** (reviewer A1) | IJCAI 2020 proceedings record 2020/194, pp. 1395–1402, DOI 10.24963/ijcai.2020/194. | verified |
| `rahman2025counterfactual` | **added** (reviewer A5) | PMLR vol. 296 (ICLR 2025 workshop "I Can't Believe It's Not Better"), pp. 13–19, `proceedings.mlr.press/v296/rahman25a.html`. Labelled as a workshop proceedings paper in the text. | verified (PMLR record) |
| `wu2026trace` | **added as a software citation** (reviewer §4, "TRACE attribution") | Local clone `D:\R\external\trace-tgb`: `LICENSE` (MIT), author K. Wu, full commit `1a49df376b744456dad346cdc087ec000a431e28` (2026-09-30), and the GitHub URL from the clone's remote. Labelled "software and technical report (not peer reviewed)". It describes code we executed. It is not cited as a peer-reviewed result. | software artefact; not peer reviewed (stated) |
| `lee2026tans` | kept; status unresolved | OpenAlex returns the matching title, the author M. Lee and DOI 10.1109/ACCESS.2026.3755715, but **no volume or page numbers**. IEEE Xplore was not reachable from this environment. Printed as "IEEE Access, early access, 2026". | record corroborated; final issue status **unresolved**. Re-check in IEEE Xplore before submission. |

## 2. Suggestions not adopted

| Suggestion | Decision | Reason |
|---|---|---|
| A4, TGN (Rossi et al., arXiv:2006.10637) | **rejected** | The only stable record is an arXiv preprint, and the supervisor rule forbids preprints. The manuscript mentions "TGN-style" models only as models *not* evaluated (Section IV-J), with no claim that rests on TGN. If the supervisor approves another archival record, it can be added. Blueprint §15 already lists TGN as an open item. |
| DIN arXiv record | not used | DIN is cited through its KDD 2018 DOI 10.1145/3219819.3219823, as before. |

## 3. Claim–citation alignment changes (reviewer §4)

- **CRAFT [yi2025craft].** Cited for the architecture and its original Bayesian personalized ranking (BPR) objective. The listwise objective is described as our modification, with `rendle2009bpr` cited for BPR. It is not attributed to CRAFT.
- **Block bootstrap [kunsch1989].** Cited only for the block-resampling idea. The text states that the theory assumes stationarity and that no coverage guarantee is claimed (Section IV-D).
- **Hawkes references [hawkes1971, lima2023hawkes].** Cited for the analogy only. The text says no intensity is fitted.
- **Evaluation-protocol references (sampled vs full ranking).** They support the general sensitivity of sampled evaluation. The STD-vs-FC difference in this paper is described as consistent with the sampled set omitting hard alternatives, not as caused by it.
- **DIN and cardinality-preserving attention [zhou2018din, zhang2020cardinality].** Sections I-B, II-B and II-C now separate three things:
  - relaxing normalization (DIN);
  - restoring multiset multiplicity (cardinality preservation);
  - exposing a kernel-weighted log-partition of a common offset (HKPR).

## 4. What was not verified

- **Full texts were not read** for blocked sources: OpenReview and DBLP returned bot checks, and IEEE Xplore was unreachable. Verification for those entries is at the level of the proceedings or bibliographic record.
- **Author order, volume, issue and pages:** as in the first round, these were checked against the records named here. A final IEEE Xplore pass before submission is still recommended for every IEEE item and for `lee2026tans`.
- **No reference was invented.** No DOI was added unless a record showed it.
