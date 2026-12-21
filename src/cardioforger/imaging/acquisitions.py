"""Native preparation handles shared by existing commands and the JSON runner."""

from dataclasses import dataclass, field


@dataclass
class Acquisition:
    renderer: object
    prepared: object
    frames: list
    context: dict = field(default_factory=dict)

    def tensor(self, controls):
        """Dispatch live controls without JSON conversion or inference wrappers.

        Existing native derivative limits remain explicit (e.g. fixed-anatomy MR,
        single-endpoint US and no raster Lagrangian-history derivative adapter).
        """
        from cardioforger.imaging.us.renderer import USRenderer

        values = dict(controls)
        if isinstance(self.renderer, USRenderer):
            from cardioforger.imaging.us.tensor_scene import TensorUSScene

            if self.prepared.protocol.frames != 1:
                raise NotImplementedError("Tensor US requires one declared endpoint per job")
            exposure = values.pop("exposure_reference")
            display = values.pop("display_controls", None)
            scene = TensorUSScene.from_prepared(
                self.prepared, self.frames[0], qualification_frames=self.frames
            )
            vertices = values.pop("vertices_world", None)
            if vertices is None:
                import torch

                vertices = torch.as_tensor(
                    self.frames[0].positions_m.copy(), device=self.prepared.device
                )
            return scene.prepare(vertices, **values).render(exposure, display_controls=display)
        native = self.renderer.prepare_tensor(self.prepared, self.frames)
        if hasattr(native, "materials"):
            materials = values.pop("materials", None)
            return native(native.materials() if materials is None else materials, **values)
        return native.render(**values)
