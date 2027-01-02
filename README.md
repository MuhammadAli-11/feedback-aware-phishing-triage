# When Do Early Reviews Help Phishing Triage?

*The Value of Feedback in a Finite Queue*

**Syed Muhammad Ali Shah** — MSc, Coventry University

[**Read the preprint (PDF)**](preprints/When-Do-Early-Reviews-Help-Phishing-Triage.pdf) · [BibTeX](preprints/citation.bib) · 2 January 2027

A security team has 500 review slots. If it uses the first ten on messages flagged by both detectors, when should those labels change the other 490 decisions?

We compare two policies that review the same messages first. Only one sees the early labels. This isolates what the feedback changes. In one transfer test with 200 slots, the update moved 64 slots to a group containing just six positives in 88.4% of simulated audits. Compared with keeping the original ranking, the update cost 20.91 expected detections per queue.

## Findings

![Worst-case expected loss under five feedback schedules](evidence/overview.png)

* In one constructed example, **two accurate reports have zero minimax value** even though the better group can change. The third report helps. The [mathematical notes](THEORY.md) give the conditions, including delayed and noisy labels.
* In a larger controlled example, the worst expected shortfall is **14.90** positives with a fixed allocation, **2.40** if the initial batch size can be randomized, and **2.29** with sequential decisions capped at ten observations. All use 500 slots. The sequential rule needs faster feedback.
* In the released phishing benchmark, the historical update changed the remaining allocation in **under 1%** of audits in all four conditions. Average yield declined slightly in each condition. A separate transfer case shows how stale rates in an unreviewed group can hurt even when actions change often.

See [results and scope](RESULTS.md), [experiment design](PROTOCOL.md), [data sources](SOURCES.md) and [theory](THEORY.md). All seven experiment stages and two GPU verification runs are complete. The evidence is exploratory. This is a research prototype with no live email access.

## Repeated-queue experiment

![Change in expected positives by drift, feedback delay and error](evidence/drift.png)

Across 512 simulated trajectories per setting, the discounted policy recovered 31.71 more positives per queue after an abrupt rise in the quality of double flags. In stable queues the same policy cost 1.62 positives. Only 0.72 of the 31.71 gain is the measured effect of seeing the **current** ten reports with history held fixed. These are synthetic outcomes. The released prediction replay still shows small losses.

## Run the checks

Use Python 3.13 in a clean environment. All experiments use CPU. The synthetic stages require no downloads after installation.

~~~bash
python -m pip install -r requirements.txt
python test_study.py
python run.py --stage synthetic --out runs/check
~~~

The synthetic profile checks the moment criterion, randomized audit size, sequential stopping and repeated-queue simulator. Tests requiring unavailable optional data are skipped explicitly. To reproduce the controlled results alone, use an individual stage such as moment, lottery, stopping or streams. Use a new output directory for each command.

## Rebuild the optional empirical inputs

The public code release omits individual-level arrays, message bodies and private review files. To reproduce the empirical stages, use the [companion fixed-quota study](https://github.com/MuhammadAli-11/phishing-detector-fusion) and the pinned sources in [the attribution notes](SOURCES.md). First rebuild the companion study from its source files. From this directory run the following, adjusting the two paths to that local checkout.

~~~bash
python make_counts.py ../phishing-detector-fusion/data
python prepare.py ../phishing-detector-fusion/results data
python run.py --profile smoke --out runs/smoke
python run.py --profile full --out runs/full
~~~

The local research kit already includes numeric inputs. In that kit start directly with the smoke command. To continue after interruption, rerun the same command with the additional flag --resume. The driver verifies configuration, source hashes and completed outputs before skipping a finished stage.

## What the code does

| Module | Purpose |
|---|---|
| moment.py | Compare the factorial-moment test with direct sampling calculations and full-state optimization |
| four.py | Compare an exact endpoint test to two separate four-cell programs |
| lottery.py and stopping.py | Optimize an initial batch size distribution and sequential stopping under matched label caps |
| core.py and replay.py | Decompose the effect of early labels and resample entire message families |
| scores.py | Check classifier transfer, continuous scores, variable budgets and a fresh local cohort |
| streams.py | Compare 11 policies across five drift schedules, two delays and two error rates |

The output folders include CSVs and per-stage checksums. Each main study uses seed 2027. The same parent families, underlying scores and historical data can appear across comparisons. See the protocol for the uncertainty units and interpretation.

## GPU verification

The optional independent verification uses a Modal T4 with PyTorch. Run it only with your own authenticated Modal session. The two seeds repeat the same policy checks and resample the same simulated trajectories. They do not double the number of independent queues. Only synthetic policy tables and simulation totals are passed to the worker. For a small local check with PyTorch installed use the --cpu-test option.

~~~bash
python -m pip install modal==1.5.4
python gpu/replicate.py runs/full gpu-check-a --seed 202703
python gpu/replicate.py runs/full gpu-check-b --seed 202704
python gpu/audit.py runs/full gpu-check-b
~~~

See [the verification record](RESULTS.md#gpu-verification) for the rare-event diagnostic, numerical tolerances and limitations.

## Independent replication

Supply a local CSV with the header below, one model pair per file. Use opaque item and family identifiers, two scores between zero and one, and binary outcomes. Each item is unique. A family has a consistent outcome and stays entirely in one partition. Supply at least 20 items and two groups per partition. These are software checks, not sample-size recommendations.

~~~text
part,item_id,group_id,y,score_a,score_b
~~~

Use cal for the historical partition and test for the later cohort. Freeze the models before evaluation and exclude training families. No message text is needed.

~~~bash
python run.py --stage scores --fresh local.csv --profile full --out runs/new_cohort
~~~

## Research status

This is a research preprint. The paper describes the use of AI tools in the research and writing. The [companion study](https://github.com/MuhammadAli-11/phishing-detector-fusion) uses some of the same predictions to study fixed rankings. This study tests how early feedback changes later decisions. The experiments use released predictions and simulated queues.
