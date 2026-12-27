# Public SDK quickstart

Write policies with `dg_contracts`, `dg_sdk`, `dg_primitives` and `skills`. This example reads the task and one observation, then ends the episode without submitting an action.

```python
from dg_contracts import EpisodeVerdictSummary, TaskPublicSpec
from dg_sdk import PolicyClient

def run_policy(client: PolicyClient) -> EpisodeVerdictSummary:
    spec: TaskPublicSpec = client.describe_task()
    obs = client.read_observation()
    if not obs.objects:
        return client.give_up("no visible objects")
    return client.give_up("ready_for_chunks")
```

`dg_runner` runs policies in `SubprocessPolicySandbox` with `python -I -B`. Configure it to use the interpreter in `envs/policy`. The sandbox allows access to `packages/dg_contracts`, `packages/dg_sdk`, `packages/dg_primitives`, `library/skills` and `library/entries`.
