from dg_contracts import EpisodeVerdictSummary, TaskId
from dg_sdk import PolicyClient

from ._episode import execute


def run_episode(client: PolicyClient) -> EpisodeVerdictSummary:
    return execute(client, TaskId.T3)
