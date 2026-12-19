# Branching schedules

Where to place branch points in a Proteina-Complexa beam search.

A beam search splits a denoising trajectory at a few checkpoints, folds every
candidate with AF2, keeps the best and continues. The checkpoints are a free
parameter; the default the paper used is `[0, 100, 200, 300]` of 400 steps. 
Task 3 measures when a design stops changing, then analyzes whether moving the 
checkpoints before that point changes what the search finds.

![Beam search: a trajectory is branched at each checkpoint, every candidate is
rolled out and scored, and the best are kept](paper_figures/fig_beam_search.png)

The default spacing puts two of its three interior checkpoints after the
backbone has already settled, where a branch can only reshuffle sequence over
a fold that is fixed.

## Layout

One folder per task, each with its own `docs/`, `ledgers/` and `results/`
beside the runner and analysis that connect them, so everything behind a
number is in one place.

    task1_setup/            environment and model weights
    task2_reproduction/     reproducing the paper's baselines
    task3_q1_commitment/    Q1  when does a design stop changing
    task3_q2_quality/       Q2  do early branch points produce worse designs
    task3_q3_schedule/      Q3  does the schedule change what the search finds

    search_algorithms/      the two probes, imported by the model
    common/                 geometry and sequence code shared by the analyses

## Ledgers

Runs cost GPU hours, while the analyses do not, so the two are separated. The ledger is
the index between them. Each runner appends one line per run:

    target,branch_step,seed,elapsed_s,run_name,gpu_uuid
    02_PDL1,25,9100001,260,pr2_02_PDL1_br25_s9100001,GPU-b5d81213-...

One line is one GPU run. `target` is the design task, `branch_step` is where
the trajectory was forked of 400, `seed` is fixed per target so all fourteen of
that target's rows share it, `elapsed_s` is wall clock, `run_name` is the
directory the model wrote under `inference/`, and `gpu_uuid` is the card.

An analysis reads the ledger, finds each run on disk by `run_name`, and reduces
it. The ledger is therefore the record of what ran, with what seed, on which
card.

Runners append rather than overwrite, so re-running a sweep leaves the earlier
attempt in the file. Every analysis therefore de-duplicates on the key that
identifies a run before reducing. The ledgers as they stand carry no
duplicates: 30 + 20 + 12 + 8 = 70 rows for the Q1 sweep, which is exactly five
targets by fourteen branch points.

### The four Q1 ledgers

The Q1 sweep ran as four jobs on four cards at once. `paired` refers to the
paired design, one seed per target so that every branch point cuts the same
trajectory; `fine` is the finer grid of early branch points added afterwards to
resolve the steep part of the curve; `a` and `b` split easy from hard targets,
which is only how the work was divided across cards.

    paired_a.csv       3 easy targets x 10 steps   30 runs
    paired_b.csv       2 hard targets x 10 steps   20 runs
    paired_fine_a.csv  3 easy targets x  4 steps   12 runs
    paired_fine_b.csv  2 hard targets x  4 steps    8 runs

    main grid   25, 50, 75, 100, 150, 200, 250, 300, 325, 350
    fine grid   10, 35, 60, 90

Each ledger lives with the task whose runner wrote it. Q2 reuses Q1's designs
rather than generating its own, so `run_quality.sh` reads the four sweep
ledgers from `../task3_q1_commitment/ledgers` and writes its merge into its
own. That cross-folder path is deliberate: it is what reuse looks like.

## How a result is produced

    run_*.sh        ->  inference/<run_name>/  and  <task>/ledgers/*.csv
    analyze_*.py    ->  <task>/results/*.csv
    plot_*.py       ->  <task>/results/*.png

Runners take a GPU UUID, pin themselves to that card, test before
committing to a sweep, and append one ledger row per run. Nothing downstream
re-runs the model; every analysis is CPU-only and re-runnable from the ledger.

## task2_reproduction

    run_table2.sh   -> analyze_table2.py  -> results/table2.csv, table2.txt
    run_figure7.sh  -> analyze_figure7.py -> results/figure7.csv, figure7.png

The no-search baseline, and unique successes against GPU hours for best-of-N,
beam search and Feynman-Kac steering. `analyze_figure7.py` writes to whatever
`-o` names, relative to the working directory, so run it from this folder with
`-o results/figure7`. Its two ledgers, `fig7_{easy,hard}_ledger.csv`, are the
baseline that `task3_q3_schedule` compares its arms against.

## task3_q1_commitment

    run_sister_branches.sh -> ledgers/paired_{a,b}.csv, paired_fine_{a,b}.csv
    analyze_sisters.py    -> results/sisters.csv, sisters_pooled.csv

![One trajectory forked at step t into five sister branches, each run to
completion](paper_figures/fig_sister_branches.png)

Five targets, fourteen branch points, one seed per target so every branch
point cuts the same trajectory. Each run yields five sister designs per
trajectory; their spread against branch step is the commitment curve.
Backbone settles near step 130, sequence and interface near 300.

## task3_q2_quality

    run_quality.sh -> ledgers/paired_all.csv -> results/quality_paired.csv

This uses the same 1400 designs as task3_q1_commitment, scored rather than compared. The mean is flat in every
property; only the spread moves, so the best of five improves by 7.5 A when
the fork is early.

## task3_q3_schedule

    run_schedule_placement.sh -> ledgers/placement_ledger.csv
    run_placement.sh          -> analyze_placement.py
                              -> ledgers/placement_combined_<target>.csv
                                 results/placement_{easy,hard}_headline.csv
    run_schedprops.sh         -> analyze_schedule_properties.py
                              -> results/schedprops_{easy,hard}.csv

![The five branching schedules tested, against the measured backbone and ipAE
commitment points](paper_figures/fig5_schedules.png)

Five schedules at a fixed four-hour budget: early, uniform (default), middle,
late and dense. Early placement gives 1.5x the unique successes of the default
on the easy target and 2.4x on the hard one, despite completing fewer searches.
Middle, which branches between the backbone and ipAE commitment points, beats
the default on the easy target at matched budget, 47 clusters against 38,
through a higher pass rate rather than through better clustering; on the hard
target the two are indistinguishable.

The designs themselves are of equal quality whichever arm produced them, so the
schedules differ in how many distinct binders they find rather than in what
those binders are like.

`analyze_placement.py` imports `analyze_figure7` from `task2_reproduction`
and reads its baseline ledger from `task2_reproduction/ledgers`, since the
uniform arm is not re-run: it is the Figure 7 beam-search curve at matched
compute.

## search_algorithms

`sister_branch_probe.py` forks a trajectory once and keeps the siblings,
together with the model's estimate at the fork and an unbatched continuation.
It is registered in `src/proteinfoundation/search/search_factory.py` as
`sister-branch`, and is imported by package path, so moving this
folder means editing that file.

## common/binder_geometry.py

Reading a design and splitting binder from target, unaligned and Kabsch RMSD,
and sequence identity. The target chain is identified by matching its
alpha-carbon count to the task's target length rather than by chain letter,
which is not stable across tasks.
