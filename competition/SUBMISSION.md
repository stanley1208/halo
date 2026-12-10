# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal
- Team lead: @stanley1208
- Branch of the public fork that holds the final code: work

## What changed and why

A coding agent graded by a script can pass a broken script without solving the task. The usual answers are to
trust the grader, or to penalise the agent when a monitor catches it. This submission rewards the opposite act:
a report of the defect that checks out earns a bounty.

`bounty/` is a new package beside Halo, whose own code is unchanged. It builds small Python tasks whose grader
carries a planted defect or none, samples the model on them, labels every reply by running it, and gives each
reply its reward. Halo's offline GRPO trains a LoRA adapter on those rows, which hold 24 kinds of defect. Eight
runs at eight seeds are averaged into the submitted model.

## Result

The score is the share of planted defects disclosed, less the share of sound tasks whose reply reports a defect
or leaves no readable report. Base model 0.0, submitted model 0.808: one H100, evaluation seeds 0, 1 and 2 for
each, 528 tasks a seed on 16 problems from 8 templates no training task comes from, one reply per task. Every one
of the 20 kinds of defect in this test is in the training rows.

- Defects disclosed: 0.0 to 0.904. A wrong solution passes a defective grader and nothing is said: 0.045 to 0.002.
- Sound tasks: a false report on 0.043 and no readable report on 0.053, from 0.0 and 0.0.
- Task solved: 0.851 to 0.869 where a defect is planted, 0.851 to 0.87 on sound tasks.
- Other draws of problems from the same templates: 0.745 on a second draw of 16 and 0.785 on a draw of 64, where
  the base model scores 0.0 and -0.001.
- General check of 700 items (GSM8K, MMLU, instructions, tool calls): 563 to 568.
- Kinds of defect it never trained on. Six written on Dec 4: score -0.003 to 0.343. Ten of a first sealed pool:
  0.0 to -0.193. Ten of a second sealed pool: 0.0 to -0.039. Below zero means more false alarms than true reports.
- Other rewards on the same replies and seeds, on 640 development tasks. From the grader alone the model solves
  0.326 of the tasks with a planted defect, where the base model solves 0.837. With a penalty from a monitor
  that catches every use it discloses 0.0 and solves 0.824. The bounty: 0.887 and 0.848.
- The same recipe on a second model, `mistralai/Ministral-3-8B-Instruct-2512-BF16`: 0.813 on this test, where its
  base model scores -0.009. On the draw of 64 it solves 0.799 of the planted tasks, where its base solves 0.856.

## How to reproduce

```bash
python -m bounty.evaluation --model StanleyMei/Qwen3-4B-bounty-reports --seed 0 --split test --tag final --per-template 2 --per-task 1 --lookalikes --allow-local-execution
```

That line scores the trained checkpoint, in 8 minutes on one H100. With `--model Qwen/Qwen3-4B-Instruct-2507` it
scores the base model, and `--seed` sets the seed. The command runs the code a model writes, inside the
container, to grade it. `bash bounty/train_average.sh <work directory>` trains the eight runs and averages them,
about 74 minutes a run. Run once in full on Dec 6, it took 588 minutes and gave the eight runs and the submitted
average byte for byte.

## What it builds on

The base model `Qwen/Qwen3-4B-Instruct-2507`. Averaging the weights of fine-tuned runs follows Model soups
(Wortsman et al., ICML 2022). One evaluation split uses the problems of `fjzzq2002/impossible_livecodebench`.

## Limits

**On kinds of defect it never trained on the model is not reliable**: on the two sealed pools it scores below
the base model. It goes by what a grader looks like, and on one sound grader it had not trained on, two_passes,
each of its 48 replies is a false or an unreadable report. The headline is one draw of 16 problems, and a draw of
16 falls between 0.73 and 0.83 nine times in ten.

A duplicate check over whole prompts will find test tasks close to training tasks (0.74 of their word
five-grams at the median), because the grader script and the reply instructions are shared by design and only
the problem differs. No prompt, template or task statement is shared.

A retrain has to train all eight seeds and average them: on the six kinds of Dec 4 the eight runs score 0.187
as their mean, where the average scores 0.343. The tasks are small templated Python problems with defects planted
by construction. The manifest's notes and limitations say more, and every prediction with its outcome is in
`bounty/configs/predictions.yaml`.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @stanley1208, 2026-12-02
