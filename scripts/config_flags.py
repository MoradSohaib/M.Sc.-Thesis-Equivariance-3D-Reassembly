"""
The command-line flags of every script that builds a training ``Config`` --
``train``, ``benchmark_data``, ``check_scene``, ``dump_prediction``,
``scaling_sweep`` -- so a setting is spelled the same way everywhere.

Named as in Thesis 1 wherever the two projects share a setting, so one set of
habits drives both: ``--root_dir``, ``--checkpoint_dir``, ``--num_gpus``,
``--hidden_channels``, ``--grad_checkpointing True`` and so on
(``reassembly.training.THESIS1_NAMES``). Seven of them carry Thesis 1's
*meaning* as well, which differs from the Config field's, and are converted
here:

    --batch_size B          scenes per optimizer step per GPU  -> accumulate = B / M
    --micro_batch_scenes M  scenes per forward pass            -> batch_size = M
    --steps_per_epoch S     optimizer steps per epoch          -> steps_per_epoch = S x accumulate
    --lr_min X              the schedule's floor, absolute     -> min_lr_fraction = X / lr
    --lr_warmup_epochs E    warmup length, in epochs           -> warmup_fraction = E / epochs
    --val_steps V           V x B validation scenes            -> limit_val = V x B
    --resume auto|none|PATH                                    -> resume, resume_from

Settings only this project has keep their own names, in the same style
(``--tokens_per_scene``, ``--modes_per_scene``, ``--schedule``, ...).
Booleans take a value, as in Thesis 1 (``--amp False``); a bare flag means
True. A Thesis 1 flag with no counterpart here is refused by name, saying what
to use instead. Defaults are the dataclass's own, so there is no second copy of
them to drift.
"""
from __future__ import annotations

import argparse
import dataclasses
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reassembly.training import THESIS1_NAMES, Config, flag  # noqa: E402

CHOICES = {
    "split_by": ("object", "fracture"),
    "split_source": ("auto", "official", "hash"),
    "fracture_pool": ("train", "all"),
    "balance": ("none", "category", "object"),
    "symmetry_axis": ("x", "y", "z"),
    "label_method": ("dihedral", "coincidence", "marked"),
    "match_metric": ("euclidean", "cosine"),
    "segment_head": ("linear", "nonlinear"),
    "normalize_mode": ("scene", "fragment"),
    "lr_schedule": ("cosine", "constant"),
}

HELP = {
    "split_by": "what is held out: whole shapes (object, the benchmark) or "
                "break patterns (fracture, an easier diagnostic question)",
    "split_source": "official: Breaking Bad's own lists (an error if missing); "
                    "hash: split what is on disk; auto: official when present",
    "fracture_pool": "which objects the fracture split draws from: the official "
                     "training shapes (train) or every shape (all)",
    "balance": "correct the category imbalance when sampling training data: "
               "uniform over categories then objects then modes (category), "
               "over objects only (object), or not at all (none)",
    "symmetry_axis": "the dataset's canonical up-axis, for the reported "
                     "tilt/twist split only",
    "lr_schedule": "after the warmup: decay once to --lr_min (cosine) or stay "
                   "at --lr (constant)",
    "mode_filter": "keep only break patterns whose directory starts with this; "
                   "'' keeps every one",
    "subsets": "subset directories under --root_dir, comma- or space-separated",
    "grad_checkpointing": "recompute every layer in the backward pass: much "
                          "less memory, about one extra forward of time",
    "devices": "GPUs: -1 every visible one, 0 the CPU",
    "max_objects": "train on this many objects only, strided across the "
                   "catalogue (validation is untouched); 0 = all",
    "limit_train": "use only this many training scenes, strided across the "
                   "split; 0 = all",
    "modes_per_scene": "break patterns drawn per object per epoch; 0 = all",
    "max_fragments": "only break patterns of 2 to this many pieces, for "
                     "training, validation and --evaluate; 20 = the "
                     "benchmark's 2-20 (GARF); 0 = no limit",
    "min_fragments": "only break patterns of at least this many pieces, "
                     "counted as --max_fragments counts them; 21 with "
                     "--max_fragments 0 = every pattern above the benchmark's "
                     "2-20; 0 = no lower limit",
    "score_train": "also fit the rotations on every training batch, so the "
                   "training line reports the four geometric scores too "
                   "(slower: it matches every training scene); validation "
                   "always scores",
    "contact_radius": "the embedding term's positives by distance: the vertices of "
                      "other pieces within this distance in the assembled pose, in "
                      "world units (an object's largest side is 1); 0 = the "
                      "coincident vertices, v7's exact twins",
    "contact_band": "with --contact_radius: out to this many radii, a vertex that "
                    "is not a positive is neither a positive nor a negative",
    "remesh": "remesh each TRAINING piece on its own whenever it is loaded, "
              "keeping a share of its faces drawn from [LOW, HIGH], so the two "
              "sides of a break no longer share their vertices; with --evaluate, "
              "score remeshed scenes. Needs fast-simplification",
    "remesh_jitter": "with --remesh: Gaussian noise of this standard deviation on "
                     "every break vertex (the vertices another piece shares) after "
                     "remeshing, in world units; the other vertices stay",
    "remesh_gap": "with --remesh: open every break, as scanned breaks are open -- each "
                  "side moved along the break's normal by a smooth random amount, the "
                  "mean opening drawn per scene from [0, this], in world units",
    "init_from": "start a NEW run from this checkpoint's weights (fine-tuning): the "
                 "optimizer, the schedule and the history start fresh; ignored when "
                 "the run resumes from its own checkpoint",
    "init_partial": "with --init_from: take only the weights this network shares with the "
                    "checkpoint (by name and shape) and start the rest fresh -- to carry a "
                    "v7 run into a schedule with segment or global layers",
    "label_method": "dihedral: a sharp crease marks a break (what inference has); "
                    "coincidence: the vertices two pieces share (Breaking Bad only, not "
                    "with --remesh); marked: the TRUE break -- a converted dataset's own "
                    "marks, else the shared vertices, carried over to remeshed pieces -- "
                    "the oracle experiment with --evaluate",
    "remesh_edge": "remesh each TRAINING piece ISOTROPICALLY on its own, to an edge length "
                   "drawn per piece from [LOW, HIGH] in world units, in place of --remesh's "
                   "collapse (0.012 0.018 brackets Breaking Bad's 0.0145); with --evaluate, "
                   "score scenes remeshed so. Needs pymeshlab (on Linux also libopengl0)",
    "remesh_smooth": "with --remesh/--remesh_edge: wear every break by up to this many "
                     "smoothing steps, drawn per piece (rounded rims, as scanned)",
    "remesh_noise": "with --remesh/--remesh_edge: a scanner-like ripple along the normal, "
                    "correlated over ~0.02, standard deviation drawn per scene from "
                    "[0, this], in world units",
    "remesh_deform": "with --remesh/--remesh_edge: bend every piece by its own slow field "
                     "of up to this standard deviation (world units); keep it well under "
                     "stage two's RANSAC tolerance",
    "remesh_rough": "V9, texture-blind training. With --remesh/--remesh_edge: roughen each "
                    "perturbed piece's intact surface toward its own break's roughness, by a "
                    "share of the way drawn per piece from [0, this] (1: up to as rough as "
                    "the break); the break and the true break stay as they are",
    "remesh_probability": "the share of each optimizer step's training scenes remeshed; "
                          "the rest as stored",
    "augment_probability": "the share of each optimizer step's training scenes whose breaks "
                           "are perturbed (opened, worn, bent, rippled, jittered); the "
                           "sampler deals every scene one number for both shares, exactly "
                           "per step: 0.625 and 0.625 with --batch_size 128 is 80 remeshed "
                           "and perturbed and 48 as stored in every step",
    "val_remesh": "validate on the validation scenes remeshed by the training settings "
                  "(every scene, --augment_probability of them perturbed, or "
                  "--val_augment_probability of them, the same draw every epoch) instead of "
                  "as stored, so best.pt rewards matching by shape -- stored scenes share "
                  "their break vertices and can be matched by mesh alone; needs --remesh_edge",
    "val_augment_probability": "with --val_remesh: the share of the validation scenes "
                               "perturbed, in place of --augment_probability's training share "
                               "(1 = every one; the training mix is unchanged); each scene "
                               "keeps one draw, the same every epoch",
    "match_metric": "how stage two compares embeddings: euclidean (v7's) or cosine (by "
                    "direction, as the contrastive term trains them); never taken from a "
                    "checkpoint, so one checkpoint can be scored both ways",
    "segment_threshold": "with a segment layer: the predicted break probability above "
                         "which a vertex is a token candidate and is matched",
    "segment_head": "with a segment layer: how the fracture head makes its 4 directions "
                    "from the features -- linear (one VNLinear C->4, every checkpoint "
                    "before this setting) or nonlinear (VNLinear C->C/2, VN-LeakyReLU, "
                    "VNLinear C/2->4: 128->64->4 at --hidden_channels 128); part of the "
                    "architecture, so --evaluate takes it from the checkpoint",
    "w_segment": "with a segment layer in --schedule: the fracture head's loss weight",
    "segment_gamma": "the fracture head's focal exponent; 0 = class-balanced cross-entropy",
    "segment_teacher": "with a segment layer: the share of training batches whose tokens "
                       "come from the true break instead of the head's prediction",
    "w_consistency": "pull each remeshed/perturbed training scene's embeddings toward the "
                     "same scene's as stored (a second forward pass, no backward); 0 = off",
}

# Config fields that only the converted flags below set.
_CONVERTED = {"batch_size", "accumulate", "steps_per_epoch", "min_lr_fraction",
              "warmup_fraction", "limit_val", "resume", "resume_from"}

_NO_PLATEAU = "the plateau schedule is not implemented here; --lr_schedule is cosine or constant"
# Thesis 1 flags with no counterpart here, and what to use instead.
THESIS1_ONLY = {
    "config": "there are no YAML configs here; pass the flags themselves",
    "tag": "checkpoints are always last.pt and best.pt inside --checkpoint_dir",
    "num_layers": "the depth here is --schedule, e.g. the default "
                  "--schedule intra intra cross intra cross intra cross intra",
    "num_vn_slots": "there are no virtual nodes here; fragments exchange "
                    "information through --tokens_per_scene fracture-surface tokens",
    "max_scenes": "use --max_objects, which limits the TRAINING objects only "
                  "(evenly strided across the catalogue) and leaves validation whole",
    "input_source": "the fragments are always the full meshes here",
    "lr_monitor": _NO_PLATEAU, "lr_patience": _NO_PLATEAU, "lr_factor": _NO_PLATEAU,
    "restart_schedule": "the schedule is a function of the step, so a resume "
                        "continues it exactly; change --epochs or --lr to reshape it",
    "master_port": "a free port is chosen automatically (set MASTER_PORT to pin one)",
    "drive_folder_id": "point --checkpoint_dir at a mounted Drive folder instead",
    "drive_credentials": "point --checkpoint_dir at a mounted Drive folder instead",
    "prefetch_factor": "not configurable here", "pin_memory": "not configurable here",
    "persistent_workers": "not configurable here", "log_every": "every epoch is logged",
    "w_node": "the one loss weight here is --w_embedding",
    "w_mid": "the one loss weight here is --w_embedding",
    "w_emb_v": "the one loss weight here is --w_embedding",
    "w_emb_e": "the one loss weight here is --w_embedding",
}

_SCORED = ("the network has no rotation head since v7: it is trained on the embedding "
           "term alone (--w_embedding), and rotation, position, normal and face are "
           "scores of the rotations fitted from its matches, never trained on")
# Settings this project had before v7 removed the rotation head, refused the
# same way, so an old command stops with the reason instead of training a
# different model than it says.
REMOVED = {
    "w_rot": _SCORED, "w_pos": _SCORED, "w_normal": _SCORED, "w_face": _SCORED,
    "rotation_target": "the scores always use the anchor protocol -- each scene's largest "
                       "fragment set to its true pose -- and nothing is trained on them",
}


def _bool(value) -> bool:
    """``True``/``False`` as Thesis 1 spells them, plus the usual variants."""
    if isinstance(value, bool):
        return value
    lowered = str(value).strip().lower()
    if lowered in ("true", "t", "yes", "y", "1", "on"):
        return True
    if lowered in ("false", "f", "no", "n", "0", "off"):
        return False
    raise argparse.ArgumentTypeError(f"expected True or False, got {value!r}")


class _Refused(argparse.Action):
    """A Thesis 1 flag this project does not have: stop, and say what to use."""

    def __init__(self, *args, reason: str = "", removed: bool = False, **kwargs):
        self.reason = reason
        self.removed = removed
        super().__init__(*args, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        if self.removed:
            parser.error(f"{option_string} was removed in v7: {self.reason}.")
        parser.error(f"{option_string} is a Thesis 1 setting with no counterpart "
                     f"here: {self.reason}.")


# Integer settings whose default is None, "no limit" -- 0 on the command line.
_OPTIONAL_INTS = ("modes_per_scene", "limit_train", "max_objects", "max_fragments",
                  "min_fragments")
# Float settings whose default is None, another setting's value: left out, it applies.
_OPTIONAL_FLOATS = {"val_augment_probability": "--augment_probability's share"}


def add_config_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add the Config flags to ``parser``, under their Thesis 1 names."""
    default = Config()
    for field in dataclasses.fields(Config):
        name = field.name
        if name in _CONVERTED:
            continue
        current = getattr(default, name)
        option = flag(name)
        metavar = option[2:].upper()             # the flag's name, not the field's
        text = HELP.get(name)
        if isinstance(current, bool):
            parser.add_argument(option, dest=name, type=_bool, nargs="?", const=True,
                                default=None, metavar="BOOL",
                                help=(text + "; " if text else "") + f"default {current}")
        elif name == "schedule":
            parser.add_argument(option, dest=name, nargs="+", default=None, metavar="KIND",
                                help="layer kinds in order, e.g. intra intra cross intra")
        elif name == "subsets":
            parser.add_argument(option, dest=name, nargs="+", default=None,
                                metavar=metavar, help=text)
        elif name in ("remesh", "remesh_edge"):
            parser.add_argument(option, dest=name, nargs=2, type=float, default=None,
                                metavar=("LOW", "HIGH"), help=text + "; default off")
        elif name in CHOICES:
            parser.add_argument(option, dest=name, choices=CHOICES[name], default=None,
                                help=(text + "; " if text else "") + f"default {current}")
        elif name in _OPTIONAL_FLOATS:
            parser.add_argument(option, dest=name, type=float, default=None, metavar=metavar,
                                help=f"{text}; default {_OPTIONAL_FLOATS[name]}")
        elif name in _OPTIONAL_INTS or isinstance(current, int):
            parser.add_argument(option, dest=name, type=int, default=None, metavar=metavar,
                                help=(text + "; " if text else "") + f"default {current}")
        elif isinstance(current, float):
            parser.add_argument(option, dest=name, type=float, default=None,
                                metavar=metavar,
                                help=(text + "; " if text else "") + f"default {current}")
        else:
            parser.add_argument(option, dest=name, type=str, default=None, metavar=metavar,
                                help=(text + "; " if text else "") + f"default {current!r}")

    steps = default.steps_per_epoch // default.accumulate
    parser.add_argument("--batch_size", type=int, default=None,
                        help="scenes per optimizer step per GPU, as in Thesis 1; "
                             f"default {default.batch_size * default.accumulate}")
    parser.add_argument("--micro_batch_scenes", type=int, default=None,
                        help="scenes per forward pass; peak memory grows with "
                             f"this, not with --batch_size; default {default.batch_size}")
    parser.add_argument("--steps_per_epoch", type=int, default=None,
                        help=f"optimizer steps per GPU per epoch, 0 = one full pass; "
                             f"default {steps}")
    parser.add_argument("--lr_min", type=float, default=None,
                        help=f"the cosine schedule's floor; default "
                             f"{default.min_lr_fraction:g} x --lr")
    parser.add_argument("--lr_warmup_epochs", type=float, default=None,
                        help=f"linear warmup length in epochs; default "
                             f"{default.warmup_fraction:g} x --epochs")
    parser.add_argument("--val_steps", type=int, default=None,
                        help="validate on val_steps x batch_size scenes, a fixed "
                             "evenly spread subset scored once each; 0 (the "
                             "default) = the whole validation split")
    parser.add_argument("--resume", default=None, metavar="auto|none|PATH",
                        help="auto (default): continue from --checkpoint_dir if a "
                             "checkpoint is there; none: start fresh; or a checkpoint "
                             "file or directory to load from")
    for name, reason in THESIS1_ONLY.items():
        parser.add_argument(f"--{name}", action=_Refused, reason=reason, nargs="?",
                            help=argparse.SUPPRESS)
    for name, reason in REMOVED.items():
        parser.add_argument(f"--{name}", action=_Refused, reason=reason, removed=True,
                            nargs="?", help=argparse.SUPPRESS)
    return parser


def config_from_args(args: argparse.Namespace, **forced) -> Config:
    """The Config the flags describe, plus ``forced`` overrides."""
    default = Config()
    names = {f.name for f in dataclasses.fields(Config)} - _CONVERTED
    values = vars(args)
    overrides = {k: v for k, v in values.items() if k in names and v is not None}

    if "subsets" in overrides:
        parts = [p.strip() for item in overrides["subsets"] for p in item.split(",")]
        overrides["subsets"] = [p for p in parts if p] or None
    if overrides.get("mode_filter") == "":
        overrides["mode_filter"] = None
    for name in _OPTIONAL_INTS:
        if overrides.get(name) == 0:
            overrides[name] = None                 # 0 = no limit

    micro = values.get("micro_batch_scenes") or default.batch_size
    batch = values.get("batch_size") or default.batch_size * default.accumulate
    if micro < 1 or batch < 1:
        raise SystemExit("--batch_size and --micro_batch_scenes must be >= 1")
    if batch % micro:
        raise SystemExit(f"--batch_size {batch} must be a multiple of "
                         f"--micro_batch_scenes {micro}: a step is a whole number "
                         f"of forward passes.")
    accumulate = batch // micro
    overrides["batch_size"], overrides["accumulate"] = micro, accumulate

    steps = values.get("steps_per_epoch")
    steps = default.steps_per_epoch // default.accumulate if steps is None else steps
    overrides["steps_per_epoch"] = steps * accumulate

    lr = overrides.get("lr", default.lr)
    if values.get("lr_min") is not None:
        overrides["min_lr_fraction"] = values["lr_min"] / lr
    epochs = overrides.get("epochs", default.epochs)
    if values.get("lr_warmup_epochs") is not None:
        overrides["warmup_fraction"] = values["lr_warmup_epochs"] / max(epochs, 1)
    if values.get("val_steps"):
        overrides["limit_val"] = values["val_steps"] * batch

    resume = values.get("resume")
    if resume is not None:
        lowered = resume.strip().lower()
        if lowered in ("auto", "true", "yes", "1"):
            overrides["resume"] = True
        elif lowered in ("none", "false", "no", "0", "fresh"):
            overrides["resume"] = False
        else:
            overrides["resume"], overrides["resume_from"] = True, resume

    overrides.update(forced)
    return Config(**overrides)


def config_flags(config: Config, fields=None) -> list:
    """The command line that reproduces ``config`` (fields that differ from the
    default, restricted to ``fields`` when given)."""
    default = Config()
    wanted = ({f.name for f in dataclasses.fields(Config)} if fields is None
              else set(fields))
    changed = {f.name for f in dataclasses.fields(Config)
               if getattr(config, f.name) != getattr(default, f.name)} & wanted
    out = []
    batch = config.batch_size * config.accumulate
    if changed & {"batch_size", "accumulate"}:
        out += ["--batch_size", str(batch), "--micro_batch_scenes", str(config.batch_size)]
    if "steps_per_epoch" in changed:
        out += ["--steps_per_epoch", str(math.ceil(config.steps_per_epoch / config.accumulate))]
    if "min_lr_fraction" in changed:
        out += ["--lr_min", repr(config.lr * config.min_lr_fraction)]
    if "warmup_fraction" in changed:
        out += ["--lr_warmup_epochs", repr(config.warmup_fraction * config.epochs)]
    if "limit_val" in changed and config.limit_val:
        out += ["--val_steps", str(math.ceil(config.limit_val / batch))]
    if changed & {"resume", "resume_from"}:
        out += ["--resume", config.resume_from if config.resume and config.resume_from
                else ("auto" if config.resume else "none")]
    for field in dataclasses.fields(Config):
        name = field.name
        if name in _CONVERTED or name not in changed:
            continue
        value = getattr(config, name)
        if value is None:
            if name == "mode_filter":
                out += [flag(name), ""]
            elif name in _OPTIONAL_INTS:
                # 0 is "no limit" on the command line. Leaving the flag out
                # would bring the default back -- --modes_per_scene 8 for a run
                # that drew every mode -- which is what this used to do.
                out += [flag(name), "0"]
        elif isinstance(value, bool):
            out += [flag(name), str(value)]
        elif name == "subsets":
            out += [flag(name), ",".join(value)]
        elif isinstance(value, (list, tuple)):
            out += [flag(name), *map(str, value)]
        else:
            out += [flag(name), str(value)]
    return out


__all__ = ["REMOVED", "THESIS1_NAMES", "THESIS1_ONLY", "add_config_arguments",
           "config_from_args", "config_flags"]
