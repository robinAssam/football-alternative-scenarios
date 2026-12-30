# Two more clips

25 seconds each of matches `128057` and `132877` from
[SoccerTrack v2](https://huggingface.co/datasets/atomscott/soccertrack-v2), release v1.2, by Atom Scott, Ikuma Uchida,
Kento Kuroda, Yufi Kim and Keisuke Fujii ([paper](https://arxiv.org/abs/2508.01802)).
Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

In each folder, `tracking.csv` and `events.csv` are the dataset's labels, `web.mp4` is the match video, and `tracked/` is our own
tracking of that video, with [corrections by hand](../corrections). The passes and shirt numbers in `tracked/` are the dataset's.

**Changes made:** the videos were cut and made smaller (2048 pixels wide). The labels were cut to one clip and converted to this
project's format (axes, units, ids, file layout). See the [clip note](../../docs/methodology/02_clip_and_labels.md) and the
[results](../../docs/methodology/08_more_clips.md).
