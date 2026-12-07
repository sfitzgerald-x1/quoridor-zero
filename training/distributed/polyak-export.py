"""Write the JS runtime export beside an averaged checkpoint."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from export_weights import export, load_model
from model import DEFAULT_BLOCKS, DEFAULT_CHANNELS

if __name__ == "__main__":
    checkpoint = Path(sys.argv[1])
    model, note = load_model(checkpoint, DEFAULT_CHANNELS, DEFAULT_BLOCKS)
    export(model.eval(), checkpoint.with_name("weights.bin"),
           checkpoint.with_name("weights.manifest.json"), note=note)
