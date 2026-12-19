"""Look around a USD scene in Isaac Sim with the cheapest rendering: no robot, no physics.

    cd ~/unitree-go2-digital-twin/IsaacLab
    LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1 uv run python ../scenes/view.py --viz kit

Options: --usd <file> (default: assets/sdu/sdu.usdc), --eye x y z, --look x y z, --lighting camera|scene.
Fly: hold the right mouse button and use W A S D, Q / E for down / up, mouse wheel changes the speed.

Lighting "camera" is a lamp that travels with the camera: every room is lit the same, nothing is
ray traced. Reflections, indirect light, ambient occlusion and shadows are switched off.
"""

import argparse
import os
import time

from isaaclab.app import add_launcher_args, launch_simulation

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

parser = argparse.ArgumentParser(description="USD scene viewer with minimal rendering.")
parser.add_argument("--usd", default=os.path.join(PROJECT, "assets", "sdu", "sdu.usdc"))
parser.add_argument("--eye", type=float, nargs=3, default=[-60.0, -150.0, 70.0], help="Camera position [m].")
parser.add_argument("--look", type=float, nargs=3, default=[-50.0, -45.0, 5.0], help="Point the camera looks at [m].")
parser.add_argument("--lighting", choices=["camera", "scene"], default="camera")
parser.add_argument("--screenshot", default="", help="With --viz kit: save one picture to this file and exit.")
add_launcher_args(parser)
parser.set_defaults(device="cpu")
args_cli = parser.parse_args()

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: E402

CHEAP_RENDER_SETTINGS = {
    "/rtx/reflections/enabled": False,
    "/rtx/indirectDiffuse/enabled": False,
    "/rtx/ambientOcclusion/enabled": False,
    "/rtx/translucency/enabled": False,
    "/rtx/shadows/enabled": False,
    "/rtx/directLighting/sampledLighting/enabled": False,
    "/rtx/directLighting/sampledLighting/samplesPerPixel": 1,
    "/rtx/post/dlss/execMode": 0,  # DLSS "performance": render fewer pixels and upscale
    "/rtx/post/aa/op": 0,
}


def main():
    sim_cfg = SimulationCfg(dt=0.02, device=args_cli.device)
    with launch_simulation(sim_cfg, args_cli):
        sim = SimulationContext(sim_cfg)
        sim_utils.UsdFileCfg(usd_path=os.path.abspath(args_cli.usd)).func(
            "/World/Scene", sim_utils.UsdFileCfg(usd_path=os.path.abspath(args_cli.usd))
        )
        sim.reset()  # this is what opens the Isaac Sim window and starts its update loop
        sim.set_camera_view(args_cli.eye, args_cli.look)
        try:
            import carb

            settings = carb.settings.get_settings()
            for key, value in CHEAP_RENDER_SETTINGS.items():
                settings.set(key, value)
            settings.set("/rtx/useViewLightingMode", args_cli.lighting == "camera")
            # fly speed suited to a building 290 m long
            settings.set("/persistent/app/viewport/camMoveVelocity", 0.3)
        except ImportError:
            print("[view] no Isaac Sim window: run with --viz kit")
        print(f"[view] READY {args_cli.usd}", flush=True)
        frame, mark, mark_frame = 0, time.perf_counter(), 0
        while sim.is_running():
            sim.render()
            frame += 1
            if time.perf_counter() - mark >= 5.0:
                print(f"[view] {(frame - mark_frame) / (time.perf_counter() - mark):.0f} frames/s", flush=True)
                mark, mark_frame = time.perf_counter(), frame
            if args_cli.screenshot and frame == 60:
                try:
                    from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport

                    capture_viewport_to_file(get_active_viewport(), args_cli.screenshot)
                except ImportError:
                    print("[view] --screenshot needs the window: add --viz kit")
            if args_cli.screenshot and frame == 90:
                break


if __name__ == "__main__":
    main()
