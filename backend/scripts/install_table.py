"""Export the table detector of Uplifting Table Tennis (GPL-3.0). Run with uv run --extra gpu.

    uv run --extra gpu python scripts/install_table.py [weights.zip already downloaded]

It is the same file of weights (1.2 GB) as in install_wasb.py. Without it, the corners of the
table are marked by hand.
"""

import hashlib
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import torch

from tt_data.config import Settings
from tt_data.pipeline.table import SIZE

REVISION = "1a64bf6488f3a142f733e73e8de00bfecf044b23"
SOURCE = f"https://raw.githubusercontent.com/KieDani/UpliftingTableTennis/{REVISION}/tabledetection/models/hrnet.py"
URL = "https://mediastore.rz.uni-augsburg.de/get/TL7oQRStHG/"
CODE = "c54312704c0672570aeb5b37d93c32a1c963402a1f05ff57b006373e78dbbef6"
WEIGHTS = "2d7c64fc0346847ea616786a1b6a9b463ad59d5c11fda2172022b756f6793698"


def install(tmp):
    dest = Settings.from_data_dir().data_dir / "weights"
    dest.mkdir(exist_ok=True)
    source, checkpoint = tmp / "hrnet.py", tmp / "model.pt"
    urllib.request.urlretrieve(SOURCE, source)
    archive = Path(sys.argv[1]) if len(sys.argv) > 1 else tmp / "weights.zip"
    if len(sys.argv) == 1:
        urllib.request.urlretrieve(URL, archive)
    with zipfile.ZipFile(archive) as z:
        checkpoint.write_bytes(z.read("weights/inference_tabledetection/hrnet/model.pt"))
    for path, digest in ((checkpoint, WEIGHTS), (source, CODE)):
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Hash mismatch: {path.name}")
    # No ImageNet initialization needed: the final checkpoint replaces every parameter.
    init = tmp / "initialization/wasb/model.pth"
    init.parent.mkdir(parents=True)
    torch.save({}, init)
    (tmp / "paths.py").write_text(f"weights_path={str(tmp)!r}")
    sys.path.insert(0, str(tmp))
    from hrnet import MyHRNet

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = MyHRNet(SIZE)
    model.load_state_dict(state["model_state_dict"], strict=True)
    sample = torch.rand(1, 3, SIZE[1], SIZE[0])
    output = dest / "utt-table.pt2"
    with torch.no_grad():
        program = torch.export.export(model.eval(), (sample,))
        torch.export.save(program, output)
        torch.testing.assert_close(
            model(sample), torch.export.load(output).module()(sample), rtol=1e-3, atol=1e-3
        )
    print(output)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        install(Path(folder))
