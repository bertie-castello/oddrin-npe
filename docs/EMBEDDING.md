# The embedding network

How `npe_oddrin/embedding.py` turns an earthquake dataset into the 128 numbers
the flow conditions on. Companion to `README.md` (layout) and `PHASE_LOG.md`
(findings).

## The problem it solves

One simulation produces 612 numbers: a log-mortality for each of 499 polygons
plus a log-total for each of 113 training events. The earlier `sbi` attempt fed
all of these to the flow as one flat vector. That means the flow's input layer
has to learn what each of several hundred positions means, separately, from
scratch — which is why it needed a huge simulation budget and still failed on
subnational data.

The embedding compresses those 612 numbers to 128 before the flow sees them,
using a network whose size does not grow with the number of polygons or events.

## What goes in

Two kinds of input at every level:

- **one value that changes with each simulation** — the mortality count,
  standardised against that polygon's own spread across the simulation bank;
- **a handful of constants that never change** — describing how much population
  sat at each shaking level in that polygon or event.

The constants matter because "40 deaths" means something completely different
in a district of 2 million people shaken at MMI 9 than in one of 3,000 at
MMI 5. They tell the network which polygon it is looking at.

### Polygon level — 12 inputs

| Input | Changes per simulation? |
|---|---|
| `log(deaths + 10)`, standardised | **yes** — the only one |
| `log_pop_total` | no |
| `log_pop_mmi4` … `log_pop_mmi8` (population in cells shaken at MMI 4–5, 5–6, … 8–9) | no |
| `log_pop_mmi9plus` | no |
| `max_mmi` | no |
| `mean_mmi_popw` (population-weighted mean MMI) | no |
| `log_n_cells` | no |
| `is_empty` | no |

### Event level — 109 inputs

| Input | Changes per simulation? |
|---|---|
| 48 numbers: mean of this event's polygon vectors | **yes** |
| 48 numbers: element-wise max of the same | **yes** |
| `log(total deaths + 10)`, standardised | **yes** |
| the same 9 population/shaking features, for the whole event | no |
| `log_n_cells` | no |
| `n_haz` (number of shocks) | no |
| `log_n_poly` | no |

## The four steps

**1. One row per polygon.** Build the 12-number row above for each of the 499
non-empty polygons.

**2. Squeeze each row.** Push it through a small network (12 → 96 → 96 → 48),
the **same network with the same weights for every polygon**. Out come 48
learned numbers per polygon — unnamed features, nobody chose what they mean.

The point isn't the 48. It's the weight sharing: one 12-input network instead
of a 499-input one. The network sees 499 examples of "what does a polygon look
like" per simulation, rather than one example of a 499-dimensional vector.

**3. Pool each event's polygons.** For each event, take the average of its
polygons' 48-number vectors, and separately the element-wise max. Glue them:
96 numbers.

Average and max don't care about polygon order or how many there are, so an
event with 2 polygons and one with 40 both come out as 96 numbers. Average says
"typical district"; max says "worst district" — averaging alone would wash out
a single devastated area.

**4. Repeat one level up.** Add the event's total and its own constants → 109
numbers → a second shared network (109 → 96 → 96 → 64). Then average and max
across the 113 events → 128 numbers → a third network → **the 128-number
context vector**. That is all the flow ever sees.

Everything is trained end-to-end with the flow on a single objective: make the
true θ that generated each simulation as likely as possible. Nobody tells the
embedding what to keep; anything it discards, the flow cannot use.

## Three things that are easy to miss

### Empty polygons are dropped

"Empty" means the polygon has **no grid cells mapped to it** — not "zero
deaths". The simulator has nothing to sum over, so it outputs the same constant
in every simulation. 576 training polygons, 77 empty, 499 kept.

### Hazards are gone before polygons exist

The order is **hazards → cells → polygons**. The simulator loops over shocks,
accumulating deaths and depleting population as it goes; polygons are then a
plain sum over cells. A polygon is never exposed to a hazard.

In the features, each cell's shaking is the **max over shocks**, so a cell
shaken at 7 then 5 is described as a single MMI-7 cell. Only `n_haz` survives —
the count of shocks, nothing about them.

### The covariates are not inputs, and don't need to be

None of the eight vulnerability covariates — population density, SHDI, GNI per
capita, Vs30, earthquake frequency, night, first-hazard, night × first-hazard —
appear anywhere in the feature lists. The features describe **exposure only**
(population × shaking).

The network still learns their coefficients, because every event and polygon
occupies a **fixed slot**. Event 7's mortality always arrives in position 7 with
byte-identical constants, in all 60,000+ simulations. The event fingerprints are
all distinct (minimum standardised distance 0.62, no duplicates), so the network
can bake the covariates into its weights as learned constants: "the polygon with
this exposure profile is the one with SHDI = −1.2."

It works. In the subnational fit, posterior standard deviations relative to the
prior are 0.48–0.55 for the three hazard-level coefficients and 0.52–0.87 for
the five spatial ones, and SBC on 200 simulated datasets gives 90% coverage of
0.89–0.94 across all twelve parameters.

Anything the network fails to memorise costs posterior *width*, not
correctness — the intervals stay honest either way. But handing it the
covariates directly would be strictly cheaper than making it rediscover them;
that remains an untested ablation.

## Consequences of the fixed-slot design

**It cannot embed a new earthquake.** The embedding is built with
`subset="Train"` and has no slot, buffer or weight for a test event.

**It doesn't need to.** The 12 parameters are global, shared by every
earthquake, so the posterior is inferred once from the training events. Test
events are scored by drawing θ from that posterior and running the simulator on
them — which involves no learned parameters at all.

**Adding a test event needs no retraining.** Training events all come before
test events in the load order, so nothing in the training slots shifts. See
`data.py:load_events` for the files required (and delete `cache/events.pt`
first — it is returned without a staleness check).

## Variants

| Where | What changes |
|---|---|
| `embedding.py: HierarchicalEmbedding` | the default, used by `npe.py`, `gbi.py`, `powerpost.py`, `renyi.py`, `srflow.py` |
| `embedding.py: MultiEmbedding` | three impact types in one set; adds building counts, pools each impact separately so 346 building polygons can't drown 2 mortality ones |
| `ace.py: EventTokenEmbedding` | returns the per-event vectors as well as the pooled one, for a per-event cost head |
| `eventmask.py: EventMaskEmbedding` | pooling that correctly excludes masked events |
| `zerohurdle.py`, `cellreport_summary.py`, `fixedrescue24.py` | thin wrappers: the same network plus 1, 6 and 1 extra hand-built numbers |
| `robstat.py` | reads the per-event vectors (step 4, before the final pool) to compare simulated and real events |
| `powerpost.py: SummaryEncoder` | the exception — a plain network on precomputed summaries, no hierarchy |

## Sizes

| | in | out |
|---|---|---|
| polygon network | 12 | 48 |
| event network | 109 | 64 |
| output network | 128 | 128 |

113 training events · 576 polygons (499 non-empty) · 11 polygon constants ·
12 event constants.
