"""
Per-episode debug records of UniVTAC evaluations, shared by the policies' deploy wrappers (`from .._debug import
make_recorder`; cosmos3 with `cosmos3_debug`): what the policy saw and did next to the simulator ground truth
of the task (object poses, the quantities of its success and early stop checks), to compare episodes that fail on
new seeds with the training data.

`make_recorder(task_name, task, debug_root)` picks the recorder of the task (`tasks.py`, registered by task name;
the generic `EpisodeRecorder` for the others). The recorder only reads: the policy has already acted on the observation when
it records, and the ground truth never reaches the policy. Layout, next to the eval's `video/`:

    debug/<seed>_<result>/   (the stem of video/<seed>_<result>.mp4)
        steps.npz      one row per policy step: the policy inputs (joints, ee pose, tactile min depth), the
                       executed action and the task ground truth
        model.npz      what the policy returned for analysis (Cosmos3: the chunks, the predicted and the observed
                       tactile latents), each array with its `<key>_step`
        episode.json   seed, result, the eval metadata of the episode and the task constants (targets, random draws)
"""

from .base import EpisodeRecorder, make_recorder, register
from . import tasks  # noqa: F401  (registers the task recorders)

__all__ = ["EpisodeRecorder", "make_recorder", "register"]
