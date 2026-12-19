# Go2 height-map policy for the championship corridor (2026-12-06)

Input: 45 numbers of the blind policy + 187 heights (grid 1.6 x 1.0 m around the body, 10 cm apart).
It does not load into go2_ctrl (which feeds 45 numbers); run it with `go2_lab/corridor_run.py`.

| File | Training | Whole corridor (go2_lab/corridor_run.py) |
|---|---|---|
| `model_4300_random_terrain_only.pt` (not included) | `Unitree-Go2-Velocity-Arena`: random pallets, rails, tilted plates, stairs; 4300 iterations | 1 of 10 |
| `model_8398.pt` | the above + `Unitree-Go2-Corridor-Train`: starts along the route of the corridor itself; to iteration 8398 | 10 of 10, 29 of 30 (seed 7) |

For comparison, the blind policy `go2_rough_newton_2026-12-02`: 0 of 10 (all fall on the pallets).

    cd IsaacLab
    GO2_CORRIDOR_POLICY=arena GO2_RUNS=10 LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1 uv run --no-sync \
        python ../go2_lab/corridor_run.py --task Unitree-Go2-Corridor --checkpoint ../policies/go2_corridor_heightmap_2026-12-06/model_8398.pt

The policy knows this corridor (assets/arena/corridor.usdc, made by scenes/arena.py --layout corridor) and the
waypoint follower of corridor_run.py; it was not tested on the real robot, with a lidar-built map, or on PhysX.
