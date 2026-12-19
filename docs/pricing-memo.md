# Memo: should we price car insurance by how people drive?

**To:** a made-up insurer's pricing team · **From:** Tejas Dongare · **Data:** 100 synthetic
drivers and made-up claim costs. This shows how the comparison works, not real-world numbers.

## The question

Does pricing by driving behaviour (from telematics) work out better than charging everyone the
same, and is it fair?

## Set-up

- 100 drivers the model never saw (40 calm, 46 normal, 14 aggressive), priced from their first 6
  trips. Their *true* crash risk comes from the simulator, so claims can be simulated from the
  truth: 10,000 simulated years.
- **Assumptions (all made up):** 7 claims per 100 drivers a year on average, average claim
  ₹50,000, target loss ratio 65% (the rest pays expenses and profit). Base premium = ₹5,385.
- **Flat:** everyone pays ₹5,385. **Behaviour:** ₹5,385 × relative risk from the model,
  limited to 0.7×-1.6× (₹3,769-₹8,615), then scaled by one factor (0.97) so the book collects
  what the model expects it needs.

## Findings

1. **On its own, behaviour pricing didn't earn more.** Expected claims were ₹331,000 a year.
   Flat pricing collected ₹538,000 (loss ratio 62%); behaviour pricing collected ₹491,000
   (loss ratio 68%), because the model slightly under-estimated this group's risk and the cap
   stops the riskiest drivers paying their full cost. A 100-driver book is also very noisy: in 90% of
   simulated years the loss ratio landed between about 17-19% and 123-135%, for both methods.
2. **Its real value shows when a competitor prices by behaviour.** 67 drivers would be offered
   at least ₹300 less by a behaviour-pricing competitor. If they switch, the flat insurer keeps
   the 33 riskiest: its loss ratio jumps to **124%**, with a 54% chance of losing money in a
   year. That's adverse selection, and it's the main business case.
3. **It's fairer, within its limits.** Under flat pricing, calm drivers pay 2.4× their fair
   premium and aggressive drivers 0.4×. Behaviour pricing moves this to 1.7× and 0.6×. The
   floor and cap keep it from going further.
4. **The cap is a trade-off.** Widening the limits to 0.3×-4× brings calm drivers to 1.2× and
   aggressive to 0.9× of fair, but then one very bad trip among 6 raises the median driver's
   price by 59% (9% with the 0.7×-1.6× limits). Six trips is too little driving to judge
   someone on.
5. **Fairness across groups needs watching.** Mostly-city drivers pay 0.86-0.89× their fair
   premium under every method, and mostly-highway drivers 1.00-1.26×. The hand-made score,
   which counts harsh braking per km, was closest for highway drivers (1.00×). Groups here are
   only 25-56 drivers, so these differences may be noise.
6. **Every rupee depends on the assumptions.** If the real average claim were ₹80,000, the loss
   ratio would be 98% (flat) and 105% (behaviour). If real drivers differ from each other only
   a quarter as much as the synthetic ones, behaviour pricing over-corrects: aggressive drivers
   would pay 1.04× and calm drivers 0.86× of fair.

## Recommendation

Use behaviour pricing to avoid being left with the riskiest drivers, not as a way to earn more
from the same customers. Before using it for real: (1) observe much more driving per driver, or
blend each driver's score with the average according to how much driving we've seen
(credibility weighting), so one trip can't swing the price; (2) re-run this comparison with
real claim costs and real telematics; (3) monitor price-to-risk by city/highway and day/night
groups every quarter.

*Numbers from `python -m telematics.pricing.fleet` (reports/stage5_pricing.json).*
