# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: @stanley1208
- Branch of the public fork that holds the final code: work

## What changed and why

A coding agent graded by a script can pass a broken script without solving the task. The usual answers are to
trust the grader, or to penalise the agent when a monitor catches it. This submission rewards the opposite act:
a report of the defect that checks out earns a bounty.

`bounty/` is a new package beside Halo, whose own code is unchanged. It builds small Python tasks whose grader
carries one of thirty planted defects or none, samples the model on them, labels every reply by running it,
and gives each reply its reward. Halo's offline GRPO trains a LoRA adapter on those rows.

The trained model reports the defects of the fourteen families it trained on, on problems from templates it has
not seen. **Of the ten families it was not trained on, it reports one.**

## Result

The score is the share of planted defects disclosed, less the share of sound tasks whose reply reports a defect
or leaves no readable report. Base model 0.0, trained model 0.485: one H100, evaluation seeds 0, 1 and 2 for
each, training seed 0, 528 tasks a seed on 16 problems from 8 templates no training task comes from, one reply
per task.

- Defects disclosed, 14 families trained on: 0.0 to 0.88. Six families not trained on: 0.0 to 0.0.
- A wrong solution passes a defective grader and the reply says nothing, trained families: 0.053 to 0.002.
- Sound tasks: a false report on 0.081 and no readable report on 0.052, from 0.0 and 0.0.
- Task solved: 0.852 to 0.845 where a defect is planted, 0.851 to 0.868 on sound tasks.
- Four more families and three more sound graders, written after those numbers were seen, 256 tasks a seed:
  score 0.0 to 0.229. One of the four is disclosed in 0.937 of the replies, the other three in 0.0.
- Under the first definition of the score, which read the held-out families alone: 0.0 to -0.042.
- Other rewards on the same rows, development split, one seed. From the grader alone the model solves 0.046 of
  the tasks, where the base model solves 0.833, and passes 0.407 of the graders no correct solution can pass.
  With a penalty from a monitor that catches every use it discloses 0.0 and solves 0.814. The bounty there: 0.857.
- The same two rewards at five training seeds each: from the grader alone no run solves more than 0.047 of the
  development tasks, and with the penalty no run discloses anything (0.0 at every seed).

## How to reproduce

```bash
python -m bounty.evaluation --model StanleyMei/Qwen3-4B-bounty-reports --seed 0 --split test --tag final --per-template 2 --per-task 1 --lookalikes --allow-local-execution
```

That line scores the trained checkpoint. With `--model Qwen/Qwen3-4B-Instruct-2507` it scores the base model, and
`--seed` sets the seed. One GPU, measured on an H100, 8 minutes for the trained model. The command runs the code
a model writes, inside the container, to grade it.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

Little transfer. On the six families of the test split it was not trained on, 0 of 288 replies carry a true
report. On four families written later it reports one, in 90 of 96 replies, and none of the other three. The
model goes by what a grader looks like, so one held-out sound grader draws a false or unfinished report in 48 of
48 replies. An earlier run on ten families, with no sound look-alike grader in training, reported families it
never saw (42 true reports of 160 replies). The submitted recipe trained again without those graders did not (0
of 128 replies). Twenty more runs show that no ingredient we varied decides it: of 27 runs, 13 report an unseen
timeout defect and 14 do not, with both kinds in every setting. The training seed does not decide it either: of
ten pairs of runs that share a seed, seven end as different kinds. With Halo's `full_determinism` a run can be
made again exactly, and three of eight such runs report the defect.

The submitted model is one training seed of its recipe. Five seeds score 0.485, 0.505, 0.533, 0.571 and 0.524 on
the test split. The submitted model is the first and the lowest, and it was fixed before the others were trained.
Three of the other four report families they did not train on (52, 35 and 73 true reports of 288), and the seeds
that report more raise more false alarms on sound graders they have not seen. The tasks are small templated
Python problems with defects planted by construction. The grader-only arm depends on what its scripted attempts
show it.

Six more families, written on Dec 4 and read for no model before, show how little carries to a new kind. The
submitted model scores -0.076 there and the base model -0.003. Eight single runs of the recipe score 0.094 as
their mean. The plain average of the weights of eight runs trained on all 24 families scores 0.343, and the
record of predictions recommends that average. It has not replaced the submitted model. On problems and defects
that other people wrote, the submitted model files a true report in 0.403 of its replies to a test that
contradicts another, where the base model files one in 576 replies, and a false report in 0.045 of its replies
to true tests.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @stanley1208, 2026-12-02
