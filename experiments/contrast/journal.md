# Journal preparation

The intended audience studies empirical software engineering, test selection and automated program repair. The manuscript is prepared against the [Information and Software Technology author guide](https://www.sciencedirect.com/journal/information-and-software-technology/publish/guide-for-authors). The [SCImago 2025 Software listing](https://www.scimagojr.com/journalsearch.php?clean=0&q=18732&tip=sid) places the journal in Q1. A journal's quartile depends on the index, category and year. It does not grade an unpublished manuscript.

- [Editable manuscript](paper.tex) and [typeset paper](paper.pdf) with a structured abstract, keywords, a methods section, limitations and a disclosure of AI assistance. [Technical supplement](supplement.pdf) and [its source](supplement.tex) preserve the earlier studies, tests and derivations.
- [Editable highlights](highlights.txt), [audit figure](audit-curve.pdf) and [paired differences](effects.pdf).
- [Data and software](README.md) with local protocol records, SHA-256 seals and offline reconstruction. A separate public deposit and persistent identifier have not been created.
- [Closest related work](../../docs/research/contrast-prior-art.md) and [source of the design requirements](../../docs/adr/0007-foundational-swarm.md).

## Editorial package

[Manuscript ZIP](../../output/pdf/swarm-journal-manuscript.zip) contains
the PDF, all three LaTeX files, editable highlights and an unsigned
[cover letter](cover-letter.txt). Extract them together and compile
`paper.tex` with Tectonic. Keep the A–H technical supplement in the
[reproduction archive](../../output/pdf/swarm-journal-replay.zip).
It is a separate technical record and falls outside the manuscript word count.

The four new comparisons in Sections 11–13 test role choice, recovery and
feedback. Section 10 reuses the Study I runs under shared queue limits.
The new results narrow the claim to specific budget and verification
decisions. Use strict delivery as the endpoint when describing repair.

## Review record

- The main text separates fixed-order stopping, diagnostic content, scheduling interventions and the revised adaptive policy. The supplement retains the unsuccessful tests and distinguishes the reuse of problems in G and H.
- [Study I](../contrast_fork/README.md) introduces an additional corpus, two rounds, a bounded shared-history control, a held-out evaluation and one exercise-weighted primary comparison. The four component comparisons share a Holm correction. This is a local prospective plan without an external timestamp.
- [The selection bound](Delivery.lean) constrains claims about the value of improving the final selector. The [ledger analysis](availability.json) is post hoc and separate from the primary comparison.
- A comparison with a third-party production agent on unfamiliar repositories remains outside the evidence. No human adjudication of task ambiguity, signed independent reproduction, permanent data deposit or venue decision is available.

### Subsequent sensitivity analysis

The [additional comparisons](../potential_workers/controls.json) reuse the same
Study I exercises. The designated primary comparison remains F versus A.
Treating all five contrasts against F as one exploratory family gives a
Holm-adjusted p of 0.078125 for F versus A. B, C and E each delivered two more
strict repairs than F in raw counts. The subsequent scheduler tests use a
fixed decision to delegate. No autonomous topology effect is identified.

## Scope of a defensible submission

The analytical result concerns finite panels under a fixed order. The empirical contribution is a linked series that distinguishes ordering, admission, actual receipt and strictly verified repair. The agent comparisons are conditional on a specific first failure. The project replay is an oracle analysis. No experiment supports general superiority on repository-scale engineering or arbitrary models.

Only human authors can take responsibility for this work. Before external submission, verify the analysis, prior art, benchmark terms and declarations. Confirm authorship and contributions, title-page information, funding and competing interests. Check the current publisher instructions on disclosure and availability of research data. The draft intentionally omits personal information and unconfirmed declarations. The presented archive is for review and local replication. No submission or public data deposit is implied.

## Format checks

The [journal instructions](https://www.sciencedirect.com/journal/information-and-software-technology/publish/guide-for-authors) count references and appendices toward the research article limit of 15,000 words. Count 200 words per table or figure. The 16-page draft has a structured abstract under 300 words and five separate highlights. Repeat these checks after editing. Keep the data availability statement up to date. Before submission, arrange a citable data repository record for redistributable materials and cite it, or explain any restrictions under the journal's data policy. Verify permissions, AI disclosure and author declarations before signing the letter. The Git archive supports review in the interim.
