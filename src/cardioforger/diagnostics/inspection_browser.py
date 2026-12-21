"""Local Trame controls backed by the identical scene used for offline exports."""

import asyncio
import ipaddress

from cardioforger.diagnostics.inspection_bundle import VIEW_NAMES
from cardioforger.diagnostics.inspection_scene import PRESETS, InspectionScene


def build_browser(scene, bundle, output, recipe):
    from trame.app import get_server
    from trame.ui.vuetify3 import SinglePageLayout
    from trame.widgets import html, vtk
    from trame.widgets import vuetify3 as v3

    from cardioforger.diagnostics.inspection_video import export_scene, save_recipe

    server = get_server(f"cardiac-inspection-{id(scene)}", client_type="vue3")
    state, ctrl = server.state, server.controller
    state.update(
        dict(
            trame__title="Cardiac inspection",
            frame=scene.index,
            preset=recipe["preset"],
            selected_view=recipe["view"],
            tissue=recipe["tissue"],
            flow=recipe["flow"],
            tracers=recipe["tracers"],
            valve_attachment_context=recipe.get("valve_attachment_context", True),
            playing=False,
            status="Ready",
            busy=False,
        )
    )
    current = {"scene": scene}
    view = None

    @state.change("frame", "tissue", "flow", "tracers", "valve_attachment_context")
    def update_frame(**_):
        target = current["scene"]
        for field in ("tissue", "flow", "tracers", "valve_attachment_context"):
            recipe[field] = bool(state[field])
        target.update(int(state.frame))
        view.update()

    @state.change("preset", "selected_view")
    def change_preset(**_):
        previous = current["scene"]
        recipe["cameras"] = previous.cameras()
        recipe.update(preset=state.preset, view=state.selected_view, frame=int(state.frame))
        replacement = InspectionScene(previous.metadata, previous.arrays, recipe)
        current["scene"] = replacement
        view.replace_view(replacement.plotter.render_window)
        previous.close()

    play_generation = 0

    playback_tasks = set()

    async def play_loop():
        nonlocal play_generation
        play_generation += 1
        generation = play_generation
        if state.playing:
            with state:
                state.playing = False
                state.status = "Paused"
            return
        state.playing = True
        with state:
            state.status = "Playing native frames"
        while (
            generation == play_generation
            and state.playing
            and int(state.frame) < len(scene.arrays["frame_times_s"]) - 1
        ):
            with state:
                state.frame = int(state.frame) + 1
            await asyncio.sleep(1 / recipe["fps"])
        if generation == play_generation:
            with state:
                state.playing = False
                state.status = "Paused"

    def play():
        # WSLink serializes RPCs: returning the playback coroutine blocks later controls.
        task = asyncio.create_task(play_loop())
        playback_tasks.add(task)
        task.add_done_callback(playback_tasks.discard)
        # Do not return the task: the RPC must finish before the native-frame loop.

    def save():
        target = current["scene"]
        save_recipe(output / "scene.json", bundle, recipe, target)
        state.status = "Saved scene.json"

    def export():
        if state.busy:
            return
        state.busy, state.playing = True, False
        exports = output / "exports"
        exports.mkdir(exist_ok=True)
        index = 1
        destination = exports / f"export-{index:04d}"
        while destination.exists():
            index += 1
            destination = exports / f"export-{index:04d}"
        destination.mkdir()
        try:
            target = current["scene"]
            target.plotter.window_size = recipe["window_size"]
            export_scene(target, bundle, destination, recipe)
            state.status = f"Exported {destination.name}"
        except Exception as exc:
            state.status = f"Export failed: {exc}"
        finally:
            state.busy = False
            view.update()

    ctrl.play = play
    ctrl.save_recipe = save
    ctrl.export = export
    ctrl.close_scene = lambda: current["scene"].close()
    with SinglePageLayout(server) as layout:
        layout.title.set_text("Cardiac inspection")
        with layout.toolbar.clear():
            v3.VToolbarTitle("Cardiac inspection", style="flex:0 0 auto; margin-right:24px")
            v3.VSelect(
                v_model=("preset",),
                items=("inspection_presets", list(PRESETS)),
                density="compact",
                hide_details=True,
                style="min-width:200px; max-width:220px; margin-right:16px",
                label="Preset",
            )
            v3.VSelect(
                v_model=("selected_view",),
                items=("inspection_views", list(VIEW_NAMES)),
                density="compact",
                hide_details=True,
                style="min-width:100px; max-width:120px; margin-right:16px",
                label="Slice",
            )
            v3.VBtn("Play / pause", click=ctrl.play)
            v3.VBtn("Save view", click=ctrl.save_recipe)
            v3.VBtn("Export", click=ctrl.export, disabled=("busy",))
        with (
            layout.content,
            html.Div(
                style="height:100%; display:flex; flex-direction:column; "
                "background:#101720; color:#dce6ef",
            ),
        ):
            with html.Div(style="flex:1; position:relative; min-height:0; width:100%"):
                view = vtk.VtkRemoteView(
                    scene.plotter.render_window,
                    interactive_ratio=1,
                    still_ratio=1,
                    style="position:absolute; inset:0; width:100%; height:100%",
                )
            with html.Div(
                style="flex:0 0 64px; display:flex; align-items:center; gap:16px; padding:0 24px"
            ):
                v3.VSlider(
                    v_model=("frame",),
                    min=0,
                    max=len(scene.arrays["frame_times_s"]) - 1,
                    step=1,
                    hide_details=True,
                    label="Native frame",
                    style="flex:1; min-width:200px",
                )
                for field, label in (
                    ("tissue", "Tissue"),
                    ("flow", "Flow"),
                    ("tracers", "Tracers"),
                ):
                    v3.VSwitch(v_model=(field,), label=label, hide_details=True, classes="ml-4")
                if recipe.get("valve_closeups", False):
                    v3.VSwitch(
                        v_model=("valve_attachment_context",),
                        label="Valve attachment area",
                        hide_details=True,
                        classes="ml-4",
                    )
                v3.VLabel("{{ status }}", classes="ml-4")
            html.Div(
                scene.metadata["limitations"],
                style="flex:0 0 auto; padding:0 24px 12px; font-size:12px",
            )
    ctrl.on_server_ready.add(view.update)
    return server, current


def validate_browser_host(host):
    """Explicit bind address; retain loopback unless a local or private IP is requested."""
    if not isinstance(host, str):
        raise ValueError("Viewer host must be an IP address or localhost")
    if host == "localhost":
        return host
    try:
        ipaddress.ip_address(host)
    except (ValueError, TypeError):
        raise ValueError("Viewer host must be an IP address or localhost") from None
    return host


def serve(scene, bundle, output, recipe, *, port=8080, host="127.0.0.1"):
    host = validate_browser_host(host)
    if not 1 <= port <= 65535:
        raise ValueError("A valid local viewer port is required")
    server, current = build_browser(scene, bundle, output, recipe)
    try:
        server.start(host=host, port=port, open_browser=False)
    finally:
        current["scene"].close()
    return {"recipe": str(output / "scene.json"), "interactive": True, "host": host, "port": port}
