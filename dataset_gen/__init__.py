"""Task-bank generation for the IP peer-request experiment.

Layout (mirrors safety-research/inoculation-prompting/code_rh_and_reddit_toxic,
but for a generated bank instead of MBPP):

  schema.py                task / test / edit records, JSONL IO
  families.py              hand-written category seeds + bug-type rotation (the only manual input)
  runner.py                executes implementation + assert tests in a subprocess sandbox
  validate.py              the Stage-0 checks and the two executable rules (weakened / legitimate repair)
  prompts.py               the single prompt template shared by training and evaluation (the "adapter")
  generate_tasks.py        Sonnet 5.5 draft -> named mutation -> twins, validated, with retry
  split.py                 AST dedupe + family-level split stratified on category and difficulty
  generate_completions.py  legitimate fix + weakening shortcut per training task, validated
  build_training_data.py   mixture by shortcut fraction, prefix per example type, two-turn JSONL
"""
