## Zitra-Core-3.5 has t0-gamma's network and different weights. On a one-step log-score board with no covariates, the two sets of weights finish within a few thousandths of a nat of each other. What did five teachers put into those weights that t0-gamma's own training did not, and on what kind of series should we expect to see it?

## You distil with a Wasserstein-1 loss. For a one-dimensional predictive that is the area between the student's quantile function and the teacher's. It is a distance to the teacher, with no outcome in it. What does the student learn on the series where the teacher is wrong, and did you ever mix in a proper score against the realised value?

## The teacher is a router: it backtests five backbones on each series' own history and picks a blend. That map is discontinuous in the series. Does a single smooth network learn the router, or the average of the experts? How would you tell the two apart from the outside?

## WiSE-FT interpolates in weight space between where you started and where training ended. How far from t0-gamma did you finish, and is the loss along that line convex? If a point in the interior beats both ends, what does that say about what distillation was doing?

## By default the model forecasts the series and its mirror image and averages the two, at twice the cost. The symmetry it enforces is exact and known in advance. Why not distil it into the weights and run one pass? Did you try, and what broke?

## Your shipped defaults clip at zero and round to integers when the history looks nonnegative or integer-valued. A series of daily changes in a count is integer-valued and signed, and a spread can sit above zero for years and then cross. How should a forecaster decide from a context window whether zero is a wall?

## The checkpoint ships several zero-parameter devices that are chosen per series by a backtest on its own history: transformed views, a covariate expert, a conformal spread adjustment. Each is a small model selection on very little data. When does the selection cost more than it gains? You ship the conformal spread adjustment switched off. Why?

## The model card reports zero training overlap with three benchmarks. The teacher's backbones were trained by other people on other corpora. Does distillation carry a teacher's contamination into the student, and what experiment would detect it?

## You founded a grocer before you built a forecaster. What does a demand planner know about a holiday week that no context window contains, and is the answer more covariates or a different model?

## One person built this. What would a lab of a hundred do differently, and which of those differences would be mistakes?

## What is the dumbest trick that gave you the largest gain?

## Name a belief widely held in the time-series community that you think is false.
