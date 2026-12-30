"""Curriculum learning for single-turn GRPO: choose each prompt's difficulty bucket as training goes.

A curriculum has three parts:

- The dataset names each row's bucket with ``DatasetConfig.bucket_fn`` and lists the buckets, easiest
  first, in ``DatasetConfig.buckets``. :func:`~post_training_cookbook.datasets.reasoning_gym.reasoning_gym_dataset`
  builds such a dataset from a ladder of reasoning-gym generator settings.
- :mod:`~post_training_cookbook.curriculum.sampler` draws each step's batch: uniformly, on a fixed
  easy-to-hard schedule (E2H), or adaptively from each bucket's mean absolute advantage (SEC).
  :class:`~post_training_cookbook.curriculum.config.CurriculumConfig`, set as
  ``GRPOConfig.curriculum``, picks the policy.
- :mod:`~post_training_cookbook.curriculum.evaluate` scores several checkpoints on the same items
  with several samples each and compares them item by item, since single-sample validation is too
  noisy for differences of a few points.
"""
