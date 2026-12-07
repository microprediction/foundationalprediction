## Some series orbit: an hourly load curve traces nearly the same daily loop again and again, returning to states it has visited before. Others wander and never come back. On an orbiting series, is a foundation model doing anything more than nearest-neighbour lookup in a very large memory? And if that is all it is doing, is that a criticism?

Mostly yes, but the memory it searches for is that series' own history in the context window, not the training set. Attention is a soft nearest-neighbour lookup, but pretraining teaches the kernel a few things, which past loops count as near, how to blend them, how to handle drift between loops, and how wide to make the band. I won’t call it  a criticism though. It has an analogy with a learnt kernel and calibrated intervals.

## A level series and its first differences carry exactly the same information, yet most models give different forecasts depending on which one you feed them. Should a forecaster be invariant under differencing? And what about fractional differencing, where a series' memory is a dial rather than a switch: should a model find the right d itself, or be told it?

In principle, yes. If you add up the model's simulated paths for the differences, you should get its paths for the levels. Most models can't do that because they give you quantiles for each step, and quantiles don't add up. We give our model levels, because differencing throws away where zero is, and that often matters. On fractional diff, I'd let the model work it out. How long a series remembers is visible in the data if the history is long enough. In my opinion telling the model diff only really helps when the history is too short to show it or if you are okay to predict the diff

## Forecast an hour twenty-four times and add the results up, or forecast the whole day at once. A coherent forecaster gives the same daily distribution either way; almost none do. Thin a daily series to every fifth point and you have a weekly series with the same dynamics on a slower clock. Should a model's forecasts agree across clocks, and when they disagree, which clock should you believe?

Ideally they'd agree, and checking whether they do is a nice test. A lot of the disagreement is just arithmetic, though. Like adding 24 hourly quantiles and getting a daily quantile will differ, because the latter ignores how the hours move together. When the clocks really do disagree, I'd trust the one where your requirement is forecasting only a few steps ahead with plenty of history behind it, and then check it on its own backtest.

## Physics insists an answer cannot depend on the choice of units. Most forecasters quietly break that rule. Is invariance to units, offset and sign a symmetry to build in, or does it throw away something real, such as the way a price behaves near zero? What delineates reasonable symmetries from unreasonable gauge or transform invariance for distributional prediction?

Units and offset, I'd build in. Nobody should get a different forecast just because they switched from kWh to MWh. Sign is more interesting. We don't build it in, we average over it: forecast the series and its negative, flip one back, and average. But symmetries throw things away, and the big one is zero. Prices, counts and anything that can't go negative all care where zero is. So after the symmetric forecast we put it back: clip at zero if the series has never gone negative, round to whole numbers for counts. My rule of thumb is that symmetry is fine if it turns realistic series into other realistic series. Flipping the sign of a sales series doesn't, so it needs that fix afterwards.

## A pretrained forecaster is arguably amortized Bayesian inference under a prior over data-generating processes, chosen by whoever assembled the training set. Whose prior is inside ChakraTS, and should users have the right to see it?

For our open model, ChakraTS-OS-10M, the prior is ours. It's public data plus synthetic generators we wrote, weighted to look like the forecasting problems people actually have. I do think users should be able to see where it comes from and test it on their own data, and that's a big part of why we made the weights free to download. The exact data mix is the one thing we keep to ourselves because that's the recipe and IP. For public real data, we will release the list once the paper is out.

## Daily returns are close to a martingale. If a foundation model beats a random walk on them out of sample, the likeliest explanation is that it has seen the answers. What evidence would change your mind?

I agree. If a model beats a random walk in the direction of tomorrow's return, my first guess would be leakage too. Log score is a different story, and an honest one: volatility clusters, so a model can get the size of the move right without knowing its direction. That's where a real gain should show up and especially on financial series it does hold. What would change my mind is a live win after the training cutoff, across lots of assets, that holds up over time and survives trading costs. But it’s very tough for financial series without meaningful covariates with alternative data. In my past venture, I was just finding those covariates day and night 🙂

## You may keep exactly one score for the rest of your career: log score or CRPS. Which do you keep, and what does your choice let a bad forecaster get away with?

CRPS. It works on what we actually produce (quantiles and samples), it's in units people understand, and one freak observation can't wreck a whole season. But the catch is the tails. CRPS barely punishes a 99% band that's half as wide as it should be, so a forecaster with thin tails gets away with it. That's why we always look at coverage alongside it in our benchmarking.

## What result would make you abandon the foundation-model approach to forecasting altogether?

If the live results after the training cutoff show that simple per-series models with decent features beat foundation models, and this gap didn't shrink as the models and history got bigger then I think it better not to use foundation models at all. But static benchmarks can't really settle that. Live boards like yours will, which is why we like to get added on them 🙂

## What is the dumbest trick that gave you the largest gain?

Forecast the series and its mirror image, flip the second forecast back, and average the two. Two forward passes, no training at all. A little embarrassing, honestly. It's on by default in our open model and also I think used by many other models too.

## Name a belief widely held in the time-series community that you think is false.

That the gains are in the large and complicated architecture. Most of ours came from what the model sees during training and how we trained it, not from how it's wired. If the model is bad at something, you have to find the root cause which is not necessarily more parameters.
