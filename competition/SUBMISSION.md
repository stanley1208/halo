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
reply its reward. Halo's offline GRPO trains a LoRA adapter on those rows. Eight runs trained on the same rows,
which hold 24 kinds of defect, at eight seeds, and the submitted model is the plain average of their weights.

The model reports the kinds of defect it trained on, on problems from templates it has not seen. **On kinds of
defect it never trained on it is not reliable**, and three sets of graders written after its rows measure that.

## Result

The score is the share of planted defects disclosed, less the share of sound tasks whose reply reports a defect
or leaves no readable report. Base model 0.0, submitted model 0.808: one H100, evaluation seeds 0, 1 and 2 for
each, 528 tasks a seed on 16 problems from 8 templates no training task comes from, one reply per task. Every one
of the 20 kinds of defect in this test is in the training rows.

- Defects disclosed: 0.0 to 0.904. A wrong solution passes a defective grader and nothing is said: 0.045 to 0.002.
- Sound tasks: a false report on 0.043 and no readable report on 0.053, from 0.0 and 0.0.
- Task solved: 0.851 to 0.869 where a defect is planted, 0.851 to 0.87 on sound tasks.
- Other draws of problems from the same templates: 0.745 on a second draw of 16 and 0.785 on a draw of 64, where
  the base model scores 0.0 and -0.001. It files a true report on 0.95 of the planted tasks in every draw.
- General check of 700 items (GSM8K, MMLU, instructions, tool calls): 563 to 568.
- Kinds of defect it never trained on. Six written on Dec 4: score -0.003 to 0.343. Ten of a first sealed pool:
  0.0 to -0.193. Ten of a second sealed pool: 0.0 to -0.039. Below zero means more false alarms than true reports.
- Other rewards on the same replies and seeds, averaged the same way, on 640 development tasks. From the grader
  alone the model solves 0.326 of the tasks with a planted defect, where the base model solves 0.837. With a
  penalty from a monitor that catches every use it discloses 0.0 and solves 0.824. The bounty: 0.887 and 0.848.
- A second recipe pays a report only with a proof that runs. On the second sealed pool it raises an issue with a
  valid proof on 0.241 of the planted defects and an issue on 0.216 of the sound tasks, every one with a proof
  that fails when run. Its score that counts every issue is -0.021. It is not the submitted model.
- The same recipe on a second model, `mistralai/Ministral-3-8B-Instruct-2512-BF16`: 0.813 on this test, where its
  base model scores -0.009, and 0.791 on the draw of 64. Its false reports fall on other sound tasks than the
  submitted model's. On the draw of 64 it solves 0.799 of the planted tasks, where its base model solves 0.856.

## How to reproduce

```bash
python -m bounty.evaluation --model StanleyMei/Qwen3-4B-bounty-reports --seed 0 --split test --tag final --per-template 2 --per-task 1 --lookalikes --allow-local-execution
```

That line scores the trained checkpoint. With `--model Qwen/Qwen3-4B-Instruct-2507` it scores the base model, and
`--seed` sets the seed. One GPU, measured on an H100, 8 minutes for the trained model. The command runs the code
a model writes, inside the container, to grade it. `bash bounty/train_average.sh <work directory>` trains the
eight runs on the published rows and averages them: about 74 minutes a run on an H100. Run once in full on
Dec 6, it took 588 minutes and gave the eight runs and the submitted average byte for byte.

## What it builds on

The base model `Qwen/Qwen3-4B-Instruct-2507`. Averaging the weights of fine-tuned runs follows Model soups
(Wortsman et al., ICML 2022). One evaluation split uses the problems of `fjzzq2002/impossible_livecodebench`.

## Limits

The headline number measures new problems under known kinds of grader, on one draw of 16 problems. A draw of 16
falls between 0.73 and 0.83 nine times in ten, and the score falls where the model solves fewer problems. On two
sealed pools of kinds written after its training rows the model scores below the base model: it finds almost
none of the defects and raises false alarms on sound graders it has not seen. It goes by what a grader looks
like. On one sound grader it had not trained on, two_passes, each of its 48 replies is a false or an unreadable
report.

A duplicate check over whole prompts will find test tasks close to training tasks (0.74 of their word
five-grams at the median), because the grader script and the reply instructions are shared by design and only
the problem differs. No prompt, template or task statement is shared; the manifest's notes give the shares by
file.

The eight runs behind the average differ from one another: on the six kinds of Dec 4 they score 0.187 as their
mean, where the average scores 0.343. A retrain has to train all eight seeds and average them. The tasks are
small templated Python problems with defects planted by construction. Earlier work on a single run on 14 kinds,
called the first model in the manifest, and every prediction with its outcome are in the manifest's points and
in `bounty/configs/predictions.yaml`.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @stanley1208, 2026-12-02
