"""The notebook's make_chance_checkpoint: an untrained network of the checkpoint's own architecture and seed.
usage: make_chance.py SOURCE.pt TARGET.pt   (run from the V8 checkout)"""
import os, sys
from pathlib import Path
sys.path[:0] = [os.path.join(os.getcwd(), "src"), os.getcwd()]
from reassembly.training import _seed_everything, build_model, load_checkpoint, save_checkpoint
source, target = sys.argv[1:3]
_model, config, _state, _path = load_checkpoint(str(source))
_seed_everything(config.seed)
untrained = build_model(config)
Path(target).parent.mkdir(parents=True, exist_ok=True)
save_checkpoint(Path(target), untrained, None, config, epoch=-1, step=0, history=[], best=0.0)
print("untrained checkpoint:", target)
