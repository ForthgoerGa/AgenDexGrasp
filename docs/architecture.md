# Development and runtime boundaries

AgenDexGrasp gives contributors and running policies different permissions.

1. During development, contributors follow the rules in `governance/` and run `checks/verify.py`.
   - `governance/boundaries.toml` lists the imports that each of the 13 modules may use.
   - Packages in `library/` and `packages/` must never import `trusted/` modules, simulator engines (`omni`, `pxr`, `isaacsim`, `isaaclab`, `carb`, `warp`), or legacy packages.
   - Run `python3 -I -B checks/verify.py`. The verifier checks imports with the Python abstract syntax tree and comments with `tokenize`. Each unit suite can import only its module and its declared dependencies.
   - GitHub Actions runs governance checks, unit tests, and integration tests. The `role-env-isolation` job installs only five project packages: `dg_contracts`, `dg_sdk`, `dg_primitives`, `skills`, and `entries`. It checks that imports of `trusted/*` fail.

2. At runtime, `dg_gateway` and `dg_runner` restrict policy access to `trusted/` code and simulation state.
   - The [TrustedSimBackend protocol](../trusted/dg_records/src/dg_records/interfaces.py) covers reset, stepping, state reads and record export. The CPU and Isaac backends implement it. [The Isaac driver](../trusted/dg_sim/src/dg_sim/isaac_driver.py) owns lazy engine imports. Offline RTX replay uses `launch_headless_app(rtx_size=(width, height))` and `open_rtx_stage()` to render existing records. The [cross-embodiment experiment](../experiments/cross_embodiment/README.md) runs its own MuJoCo simulation and candidate previews.
   - `SubprocessPolicySandbox` runs each policy in a temporary directory with `-I -B`. Set `python_executable` to the interpreter in `envs/policy`. The sandbox rejects `trusted/` source roots and blocks imports of `trusted/*` and engine modules. For untrusted third-party binaries, use a container or mount namespace and a separate network namespace.
   - `TrackProjector` in `trusted/dg_observe` assigns episode-local object handles. G0 exposes geometry and poses at reset. G1 exposes live geometry and poses. When the snapshot includes object velocities, only G1 receives the [eight physics fields](protocols.md#g1-frozen-policy-observations) for hand forces and contacts, object mass, velocity and support, fixture loads and robot link force vectors. PC0, V_M, V_L and REAL hide forbidden and protected handle lists. All tracks withhold raw scene `link_forces_n`, friction, center of mass, asset and family IDs, split and seed.
   - The MCP gateway in `trusted/dg_gateway` authenticates requests with a token for one episode. Repeated `observation.read` calls do not advance the simulation. The gateway checks `obs_seq` for stale observations and handles retries by `action_id` without repeating the action. The `eval` tools are `task.describe`, `observation.read`, `action.submit`, and `episode.give_up`. Only `dev` sessions may call `dev.reset`, `dev.replay`, and `dev.inspect_failure`.
   - `dg_judge` scores hash-chained episode bundles from `dg_records` offline without running the candidate policy.

## Dependencies among the 13 modules

```text
packages/
  dg_contracts      -> []
  dg_sdk            -> [dg_contracts]
  dg_primitives     -> [dg_contracts]
library/
  skills            -> [dg_contracts, dg_sdk, dg_primitives]
  entries           -> [dg_contracts, dg_sdk, dg_primitives, skills]
trusted/
  dg_records        -> [dg_contracts]
  dg_assets         -> [dg_contracts]
  dg_tasks          -> [dg_contracts, dg_records, dg_assets]
  dg_sim            -> [dg_contracts, dg_records, dg_assets]
  dg_observe        -> [dg_contracts, dg_records]
  dg_judge          -> [dg_contracts, dg_records]
  dg_gateway        -> [dg_contracts]
  dg_runner         -> [dg_contracts, dg_records]
```
