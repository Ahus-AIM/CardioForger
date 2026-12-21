"""EchoXFlow export and point previews using the existing synthetic strain pipeline."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from cardioforger.components.echo_strain_dataset import export_recording
from cardioforger.components.echo_strain_review import COLOURS, overlay_points, review
from cardioforger.imaging.publication import require_scanner_result

from .ground_truth import cartesian_geometry
from .protocol import USProbe, USProtocol


def preview(request_path, references, output, *, device="cpu"):
    """Overlay exact current-section points on unchanged saved scanner pixels."""
    request = json.loads(Path(request_path).read_text())
    folder = require_scanner_result(request["output"]["directory"], request["jobs"][0]["id"])
    metadata = json.loads((folder / "metadata.json").read_text())
    protocol = USProtocol.from_dict(metadata["protocol"])
    probe = USProbe(**metadata["probe"]["pose"])
    _, _, _, sector = cartesian_geometry(protocol, probe)
    with np.load(folder / "bmode.npz") as data, np.load(references) as grids:
        if not np.array_equal(data["frame_times_s"], grids["time_s"]):
            raise ValueError("Scanner and strain annotation clocks differ")
        if len(data["frames"]) > 1:
            output = Path(output)
            review(request_path, references, output.with_suffix(".mp4"), device=device)
            image = output.with_name(output.stem + "-frame-000.png")
            Image.open(image).save(output.with_suffix(".png"))
            return output.with_suffix(".png")
        frames = []
        for i, frame in enumerate(data["frames"]):
            pixels = np.rint(frame * 255).astype(np.uint8)
            image = Image.new("RGB", (pixels.shape[1], pixels.shape[0] + 40))
            image.paste(Image.fromarray(pixels).convert("RGB"), (0, 20))
            overlay_points(image, grids, i, pixels.shape, offsets=((0, 20, sector),))
            draw = ImageDraw.Draw(image)
            draw.text((5, 3), f"{request['jobs'][0]['id']} | synthetic strain points", fill="white")
            for n, (chamber, colour) in enumerate(COLOURS.items()):
                draw.text((5 + n * 45, image.height - 16), chamber, fill=colour)
            draw.text((190, image.height - 16), "Valves", fill="#ffe65c")
            frames.append(np.asarray(image))
    output = Path(output)
    Image.fromarray(frames[0]).save(output.with_suffix(".png"))
    return output.with_suffix(".png")


def generate(request_path, output, *, view, chest, device):
    """Reuse model trackers, canonical polar replay and the linked-panel strain format."""
    output = Path(output)
    request = json.loads(Path(request_path).read_text())
    case_id = request["jobs"][0]["id"]
    row = export_recording(
        request_path, output, case_id=case_id, view=view, chest=chest, device=device
    )
    references = output / "references" / case_id / view / "material-contours.npz"
    image = preview(request_path, references, output / (case_id + "-strain"), device=device)
    return {"recording": row, "preview": str(image), "references": str(references)}
