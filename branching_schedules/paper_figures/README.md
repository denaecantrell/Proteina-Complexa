# Paper figures

Figures and structures for the write-up. Each is built from a results CSV that
one of the task folders produced; nothing here reads `inference/` directly, so
the whole folder rebuilds from the committed results.

Every figure is a pgfplots fragment with the coordinates inlined, so it draws
without the data present. Each `.tex` is a bare `tikzpicture` meant to be pulled
into a document whose preamble carries `preamble.tex`:

    \input{preamble.tex}                     once, in the preamble
    \begin{figure}\centering
      \resizebox{\linewidth}{!}{\input{fig6_placement.tex}}
      \caption{...}
    \end{figure}

The `\resizebox` matters: the two-panel figures are about 22 cm wide and overrun
a normal text block without it. Each figure's pgfplots styles sit inside its own
`tikzpicture` rather than in a preamble, because several of them define `q` and
`tA` to `tE` with different axis labels and a shared definition would silently
relabel the others.

`all_figures.tex` draws all seven and the table on their own pages, which is how
to check a change: `pdflatex all_figures.tex`.

The PDFs are built from these fragments and cropped to the drawing, so they can
be dropped into a document with `\includegraphics` where inlining the source is
not wanted. Rebuild one by wrapping its fragment in a document that inputs
`preamble.tex`, then `pdfcrop`. The PNGs predate the split and are what the
slides use; they are not regenerated with the PDFs.

    fig1_commitment.tex    binder RMSD and sequence distance against fork step
    fig2_frames.tex        the same RMSD in the target frame and superposed
    fig3_bestof.tex        mean and best of five sisters, and the ipAE spread
    fig4_plddt.tex         the same pattern in pLDDT, which is not in the reward
    fig5_schedules.tex     the five branching schedules against the two
                           commitment points
    fig6_placement.tex     unique successes against matched compute, five arms
    fig7_inversion.tex     passing designs against unique successes, five arms
    table_schedules.tex    searches, passing and unique designs per arm
    fig_one_generation.tex a single trajectory, scored once at the end
    fig_best_of_n.tex      N independent trajectories, scored at the end
    fig_sister_branches.tex   one fork at step t into five sisters
    fig_beam_search.tex    branch at each checkpoint, keep the best
    preamble.tex           packages and colours the fragments expect
    all_figures.tex        draws all of the above, for checking

## What each one shows

**fig1** Sister divergence against the step at which the trajectory was forked,
five targets. The backbone crosses 1.5 A between steps 118 and 139; sequence
does not converge until roughly 300. Data: `task3_q1_commitment/results/reference.csv`.

**fig2** The same measurement under two conventions. Target frame compares the
binders as generated, since Proteina-Complexa produces each one in the target's
frame and the target is written identically into every design. Superposed
applies Kabsch to overlay the binders on each other, which discards the pose.
The gap between them, about 30 steps, is the binder still repositioning after
its shape has settled.

**fig3** Mean and best of the five sisters. The mean does not move: every sister
is a valid sample from the model's output distribution whatever the fork step,
so forking changes how correlated the samples are, not what they are. The best
of five improves by 7.5 A when the fork is early, because the minimum of five
weakly correlated draws beats the minimum of five near-identical ones.
Data: `task3_q2_quality/results/quality_paired.csv`.

**fig4** The same pattern in pLDDT. The reward is ipAE alone, so this is a
property the search never optimises, which is what makes it a control rather
than a restatement of fig3.

**fig5** The branching schedules, drawn against the step where the backbone
settles and the step where ipAE settles. The `middle` arm spans the window
between them, forking at 150, 225 and 300: past the step where the fold is
fixed, but while the scored property is still moving.

**fig6** Unique successes against compute, at the matched budget each arm was
given. Early branching leads on both targets throughout. `middle` beats the
default uniform schedule on the easy target, 47 clusters against 38, and ties
it on the hard one, 8 against 7; neither approaches early. The two arms reach
nearly identical passing-to-unique ratios, 30.5 and 30.6, so the easy-target
gap is throughput rather than diversity.
Data: `task3_q3_schedule/results/placement_easy_headline.csv` and
`placement_hard_headline.csv`.

**fig7** The same five arms as passing designs against unique ones. The two
move in opposite directions: `late` returns the most designs that pass and the
fewest distinct ones, 1869 against 34 on the easy target, where `early` returns
479 and 57. A schedule that forks after the fold is fixed refines one binder
many times over rather than finding new ones.

**table_schedules** The same five arms as counts, split by target, in the order
the branch points fall. It is a `tabular` only and needs `booktabs` in the
preamble of whatever includes it. Read it by column rather than by row: passing
designs rise from early to late while unique ones fall, on both targets.

The four `fig_*.tex` diagrams are schematics of the sampling strategies rather
than plots of data, drawn in plain tikz with no pgfplots axis. They share the
denoising-step axis and the colour `cDot` with the rest of the folder.

## proteins/

Five sister designs of one trajectory (02_PDL1, origin 0, seed 9100001) at four
fork steps, as written by the generator. Each file is the full complex, target
chain and binder chain, so they can be opened together and overlaid without any
alignment step.

    t050/   mean pairwise binder RMSD 3.20 A   (range 0.79 to 5.06)
    t100/                              1.65 A   (0.71 to 2.91)
    t200/                              0.47 A   (0.27 to 0.66)
    t300/                              0.15 A   (0.13 to 0.18)

`sister1` to `sister4` are the four branches; `sister5` is the unbatched
continuation, which is a fifth sibling rather than a control. Opening all five
of a folder at once shows the convergence directly: clearly distinct backbones
at t=50, nearly superimposable at t=300.
