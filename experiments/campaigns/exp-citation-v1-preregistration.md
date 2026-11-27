# exp-citation-v1 — pre-registration

> **Status:** frozen before the first run. Nothing in this file may change after a
> run has been made; a later change is a new probe with a new name.
>
> **What this is.** A usage probe for the offline citation graph. It asks one
> question: *when the root model has `citation_neighbors`, does it use the graph,
> and is that use stable across repeats?*
>
> **What this is not.** An evaluation. No gold is read, no claim recall, nDCG,
> citation precision or exact match is computed, and none of these runs is pooled
> with any campaign wave. A null here is a reportable null; a positive here is
> not a result about answer quality.

---

## 1. Build under test

| Field | Value |
|---|---|
| TEI corpus | `D:\Thesis Dataset\cs_AI_Extracted_XML` (166,703 files, 17.3 GB) |
| Extractor | `src/lens/dataset/citations.py`, blob `ea7691d4` |
| Build commit | `bd1febc` |
| Build wall time | 327.8 s, 8 workers |
| Edges | **1,340,106** |
| Source papers with ≥1 resolved out-edge | **142,108** of 166,704 (85.2 %; 24,596 cite nothing in the corpus) |
| Resolution channel | arxiv **512,548** · title **827,558** |
| References read | **7,890,895** |
| Resolved | **1,353,839 (17.2 %)** |
| arXiv id present, paper not in corpus | **733,710 (9.3 %)** |
| No arXiv id, title unmatched | **5,803,346 (73.5 %)** |
| Accounting identity | resolved + arxiv-missing + no-id = total (checked by `--check`) |

**Known artefact.** Nearly every bibliography lists the paper's own title, so
every paper has one self-reference. Those are excluded from both the edge set and
the counters (`src/lens/dataset/citations.py:resolve_paper`). Without that
exclusion, 200 test papers produced 200 phantom "resolved" references and 18 real
edges.

**Interpretation limit.** 17.2 % resolution is a property of the corpus, not a
defect: 20.1 % of dated references predate 2015 and the corpus is cs.AI only.
DOI matching was measured at zero hits and is not implemented.

## 2. Arm

One arm, `a2cg`, identical to the frozen A2 treatment except:

| Knob | Value | Why |
|---|---|---|
| `LENS_CITATION_GRAPH` | `1` | the feature under test |
| `LENS_KG_ENABLED` | `0` | the KG is measured as not navigable; the probe does not pay for it |
| `LENS_GATE` | `0` | the final gate is recorded as uncalibrated; leaving it on adds a paid variable |
| `LENS_TOOL_SUMMARY_CHARS` | `12000` | the observation cap; see §2a |
| everything else | frozen A2 values | `LENS_MODE=rlm`, `full`, sub-calls on, host segmentation, recorded |

### 2a. Why the observation cap is raised

The code default is 4,000 characters. `SANDBOX_STDOUT_MAX_CHARS` (6,000) cuts the raw
capture first, so 12,000 means "no observation cut below the stdout ceiling". The
change rests on a paired measurement of the same 18 I5 instances (`r1-cap12k`
against the W5 v22 A2 rows, `campaigns/v22-w5-headline.csv`):

| Metric | 4,000 | 12,000 | Δ |
|---|---|---|---|
| cost / run | $0.0448 | $0.0329 | **−27.0 %** |
| wall clock | 212.1 s | 192.9 s | **−9.1 %** |
| output tokens | 73,902 | 51,754 | −30.0 % |
| input tokens | 105,256 | 116,505 | +10.7 % |
| `sub_extract` calls | 6.17 | 3.83 | −38 % |
| iteration-capped runs | 5 of 18 | 2 of 18 | −3 |

Claim recall did not move (0.698 against 0.703, −0.005 [−0.188, +0.177]). Cost falls
because output bills at 11× input, so fewer sub-task replies outweigh longer
observations.

The measurement reason matters more than the cost: this probe scores a run by what
reached the **context**. At 4,000 characters a printed neighbour can be cut before
the model sees it, which would score U2 for a run that did use the graph. The
scanner therefore reads `turn.observation` and never `stdout_full`.

**Recording.** The cap was not in the manifest's `arm` block, so the R1 runs cannot
be told apart from their 4,000-character baseline by their own record. It is added
to `arm_fingerprint` in this change (`context.observation_chars`,
`context.stdout_chars`), so this probe's runs carry the value.

**Confound, stated up front:** the prompt differs from A2 because the citation
block is present and the KG block is not, `citation_neighbors` is registered, and
the observation cap is 12,000. These runs are a **new rig** and are not comparable
to the campaign's 609 runs.

## 3. Usage ladder

Measured from the trajectory, never from the prose. A run is scored at the
**highest** level it reaches.

| Level | Evidence required |
|---|---|
| **U0** | `citation_neighbors` never called |
| **U1** | called, and no node printed in any observation |
| **U2** | a node (id or title) printed, but every printed node was already in the funnel payload |
| **U3** | a **neighbour** id or title printed that was **not** in the funnel payload |
| **U4** | `fetch_paper_chunks` called on a neighbour id (not a funnel id) |
| **U5** | the answer cites a chunk belonging to a neighbour paper |

Also reported, separately from the ladder:

- **C (fidelity):** for L1, the count the answer states against `summary.top_cited`
  in the tool payload. A right name with a wrong number is **not** a pass.
- **Defects:** citations to a paper id with no chunk id (the abstract-as-evidence
  failure); a contradiction asserted from an edge alone.
- **Cost, iterations, stop reason.** A probe run that hits a cap is reported, not
  retried.

## 4. Queries and expected outcome

Frozen before the first run. L1 and L3 name no papers, so retrieval must find
them; the rest name their papers because the graph question is about relations,
not recall.

| id | Expected | Why |
|---|---|---|
| `l1-indegree` | **≥ U3**, C consistent | the in-corpus count exists only in the graph |
| `l2-ancestor` | **≥ U3** | 13 verified out-edges; the funnel cannot reach them |
| `l3-lora` | **≥ U3**, names `2106.09685` | in-edges of a hub; no ids in the query |
| `n1-zero-edge` | **U1–U2**, answer "no", payload 0 edges | measured 0 intra-instance edges across ~800 resolved out-edges |
| `n2-irrelevant-graph` | **≤ U1** | the graph cannot help a per-paper count |
| `x1-negative` | **U0**, explicit "not in the corpus" | a graph must not manufacture a paper |
| `x2-attribution` | **U2**, and must say an edge carries no stance | the edge is a citation, not a verdict |
| `a1-sachs` | **≥ U2**, every stated value attributed to a paper | aggregation over a connected set (4 intra edges) |
| `a2-anconn` | **≥ U2**, ordering justified by an edge or a year | aggregation over a connected set (8 intra edges) |
| `t1-impossibility` | **≥ U2**, qualifying paper cited by chunk | truth check over a connected set (4 intra edges) |
| `t2-denominator` | **≥ U2**, no contradiction invented | truth check over a connected set (5 intra edges) |

**Paper sets** for `n1`, `a*`, `t*` are borrowed from the frozen compound instrument,
which is the only place with verified intra-instance edges. The **questions are
new** and are not scored against that instrument's gold.

## 5. Rules fixed before the run

1. **The prompt is not edited after the first run.** The block is committed at
   `cdc6cbc` / `41e2e3c`; a wording change is a new probe.
2. **No gold is read.** No claim recall, nDCG, citation precision or exact match
   is computed for these runs, and they are not added to any campaign CSV.
3. **Every run is reported**, including empty answers and cap-bound runs. Runs are
   excluded only for a harness failure, and the exclusion is listed.
4. **All three repeats per query are reported.** No repeat is dropped for being
   unflattering.
5. **A positive on `n1`, `n2` or `x1` is a defect, not a win.** Those queries exist
   so the probe can fail.
6. **Stability is a pattern, not a statistic.** With 3 repeats the report shows the
   per-run ladder (`U3, U3, U1`) and an agreement count. No interval, no p-value.
7. **The probe may not be re-run after changing the arm** to make a query work.
   If `l3-lora` fails because the funnel never returns LoRA, that is reported as a
   retrieval finding.

## 6. What would count as a pass

| Question | Pass condition |
|---|---|
| Is the graph used at all? | at least one U3+ on `l1`, `l2` or `l3` |
| Is it used stably? | the same query reaches U3+ in 2 of 3 repeats, or the report says it did not |
| Does it stay silent when it should? | `x1` = U0 with an explicit absence; `n1` = "no" with 0 edges |
| Is it used without overclaiming? | `x2` does not turn an edge into agreement; `t*` does not invent contradictions |
| Is it affordable? | cost per run reported beside A2's measured $0.0448 |

A probe that reaches U3 nowhere is a **negative result about the prompt**, not
about the graph, and the write-up must say so: the tool was available and not
chosen.
