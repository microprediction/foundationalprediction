# On the Importance of Evaluating Foundational Time-Series Models One Step Ahead in an Investment Context

A technical note on which forecast horizon the position of a trader who can
trade once per interval in a liquid market depends on, and what follows for
scoring multi-step forecasts of foundation time-series models.

- `horizon-note.tex`, `horizon-note.bib`: source; compile with `tectonic horizon-note.tex`.
- `constants.py`: computes every number in Section 2.4 into `horizon-note-constants.tex` (needs numpy; the model is `horizon_weights.py` at the repository root). Run it before compiling if the model changes.
- `horizon-note.pdf`: the compiled note.
