# SSRN submission: Financially Motivated Horizon-Weighting in Foundational Time-Series Model Evaluation

Upload `horizon-note.pdf` (compiled from `horizon-note.tex` with `tectonic horizon-note.tex`; the served copy is https://foundationalprediction.com/horizon-note.pdf).

**Title.** Financially Motivated Horizon-Weighting in Foundational Time-Series Model Evaluation

**Author.** Peter Cotton (ORCID 0000-0003-1832-2924), Microprediction

**Date.** December 2026

**Abstract** (plain text, 103 words).

Benchmarks of foundational time-series models count every forecast lead equally. A trading investor does not. Under frictionless log utility only the next interval matters, and expected regret is bounded by the forecast's excess log loss. With quadratic or proportional costs, a lead's weight is proportional to the probability that today's holding is still in place there. These weights fall with the lead and concentrate on the first as costs fall. A score pooled over horizons therefore does not show which forecast serves the investor better. We recommend reporting one step ahead on its own and including an iterated one-step model among multi-step baselines.

**Keywords.** forecast evaluation; foundation models; time series; log score; Kelly criterion; myopic portfolio choice; transaction costs; direct and iterated forecasting; GIFT-Eval

**JEL codes.** C53 (forecasting and prediction methods), G11 (portfolio choice), C52 (model evaluation and selection), C44 (statistical decision theory)

**Classification / eJournals to suggest.** Econometric Modeling: Capital Markets - Forecasting; Capital Markets: Asset Pricing & Valuation; Machine Learning eJournal

**Related SSRN papers (for the "related" field).** A Stronger Univariate Benchmark for Foundational Time-Series Model Evaluation (SSRN 7583618, DOI 10.2139/ssrn.7583618).

**Disclosure line already in the paper.** Drafting assisted by Anthropic's Claude; two examples, the marginal-replacement identity and the Barron-Cover pointer from reviews by OpenAI's ChatGPT.

## Checklist before upload
- [x] Review issues on microprediction/foundationalprediction closed (#3, the Samuelson special case)
- [x] Literature check folded in (Granger-Pesaran, Pesaran-Skouras, Hakansson, Chevillon, Patton, Csiszar, Kruger-Clark-Ravazzolo; Marcellino-Stock-Watson and Campbell-Viceira wording; GIFT-Eval aggregation attributed to the leaderboard)
- [x] PDF compiles with no undefined citations or references
- [ ] Upload on SSRN and paste the abstract, keywords and JEL codes above (author action)
