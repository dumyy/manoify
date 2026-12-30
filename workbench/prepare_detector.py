"""One-time local conversion of a trusted WiLoR YOLO checkpoint for the offline demo."""

import argparse
import os
from pathlib import Path

import torch


class Boxes(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        return self.model(image)[:, :6, :]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("wilor.torchscript"))
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error("Provide a local detector.pt")
    os.environ.update(
        YOLO_AUTOINSTALL="false",
        YOLO_OFFLINE="true",
    )
    from ultralytics import YOLO

    torch.set_num_threads(4)
    net = YOLO(str(args.weights)).model.float().cpu().eval()
    if net.names != {0: "left", 1: "right"}:
        raise ValueError("Expected WiLoR left/right classes")
    net.fuse()
    head = net.model[-1]
    head.export = True
    head.format = "torchscript"
    net = Boxes(net).eval()
    example = torch.zeros(1, 3, 640, 640)
    with torch.no_grad():
        pred = net(example)
        if pred.shape != (1, 6, 8400):
            raise ValueError("Unexpected detector layout")
        model = torch.jit.trace(net, example, check_trace=False)
        torch.testing.assert_close(pred, model(example))
        args.output.parent.mkdir(exist_ok=True, parents=True)
        model.save(str(args.output))
    print(args.output)


if __name__ == "__main__":
    main()
