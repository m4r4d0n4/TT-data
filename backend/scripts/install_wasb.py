"""Export Uplifting Table Tennis WASB for offline inference. Run with uv run --extra gpu."""

import hashlib
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import torch
from torch.export.passes import move_to_device_pass

from tt_data.config import Settings
from tt_data.device import torch_device

REVISION = "1a64bf6488f3a142f733e73e8de00bfecf044b23"
SOURCE = f"https://raw.githubusercontent.com/KieDani/UpliftingTableTennis/{REVISION}/balldetection/models/wasb.py"
URL = "https://mediastore.rz.uni-augsburg.de/get/TL7oQRStHG/"
CODE = "43e5a9759affc7a7e384f62613bdcb3d5e240ffafd20bb5a16e883324e7678f5"
WEIGHTS = "73bfe091d22dcca40f2ab19671370bb0f4236b451041dcbe72e8feefdb8539a0"


class Heatmap(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x)[0]


def install(tmp):
    dest = Settings.from_data_dir().data_dir / "weights"
    dest.mkdir(exist_ok=True)
    source = tmp / "wasb.py"
    urllib.request.urlretrieve(SOURCE, source)
    archive = Path(sys.argv[1]) if len(sys.argv) > 1 else tmp / "weights.zip"
    if len(sys.argv) == 1:
        urllib.request.urlretrieve(URL, archive)
    with zipfile.ZipFile(archive) as z:
        checkpoint = tmp / "model.pt"
        checkpoint.write_bytes(z.read("weights/inference_balldetection/wasb/model.pt"))
    for path, digest in ((checkpoint, WEIGHTS), (source, CODE)):
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Hash mismatch: {path.name}")
    # No ImageNet initialization needed: the final checkpoint replaces every parameter.
    init = tmp / "initialization/wasb/model.pth"
    init.parent.mkdir(parents=True)
    torch.save({}, init)
    (tmp / "paths.py").write_text(f"weights_path={str(tmp)!r}")
    sys.path.insert(0, str(tmp))
    from wasb import WASBNet

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    # Trained on whole 1920x1080 frames at 1280x704. The network is fully convolutional,
    # so a table crop at that same scale gives the same detections for far less work.
    w, h = 640, 384
    model = WASBNet(3, (w, h))
    model.load_state_dict(state["model_state_dict"], strict=True)
    net = Heatmap(model.eval()).eval()
    example = torch.rand(2, 9, h, w)
    batch = torch.export.Dim("batch", min=1, max=32)
    program = torch.export.export(net, (example,), dynamic_shapes=({0: batch},))
    output = dest / "utt-wasb.pt2"
    torch.export.save(program, output, extra_files={"size": f"{w} {h}"})
    # Verify on the GPU: full-resolution activations need several GB of memory.
    device = torch_device()
    loaded = move_to_device_pass(torch.export.load(output), device).module()
    net.to(device)
    with torch.inference_mode():
        for size in (1, 3):
            sample = torch.rand(size, 9, h, w, device=device)
            torch.testing.assert_close(net(sample), loaded(sample), rtol=1e-3, atol=1e-3)
    print(output)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        install(Path(folder))
