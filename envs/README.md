# Environments by role

Install each role's packages in a separate environment.

| Environment | Packages to install | Purpose | Forbidden packages |
|---|---|---|---|
| `envs/policy` | `dg_contracts`, `dg_sdk`, `dg_primitives`, `skills`, `entries` | Run untrusted policies and skills in the sandbox. | `trusted/*` and simulator engines |
| `envs/control` | `dg_contracts`, `dg_records`, `dg_assets`, `dg_tasks`, `dg_observe`, `dg_judge`, `dg_gateway`, `dg_runner` | Run the trusted controller, MCP gateway, observation projector, and offline judge. | Load policy entry points only in the sandbox subprocess. |
| `envs/sim` | All `envs/control` packages, `dg_sim`, and PhysX with Isaac Sim or Isaac Lab | Run headless simulations. | Policy entry points |
