import argparse
import json
import sys
from contextlib import redirect_stdout
from importlib.metadata import EntryPoint

from dg_contracts import (
    ActionChunk, ActionReceipt, BoundaryViolationError, EpisodeVerdictSummary,
    ObservationFrame, TaskPublicSpec, action_receipt_from_dict, observation_from_dict,
    task_spec_from_dict, to_json_dict, verdict_summary_from_dict,
)

from .client import PolicyClient


class _JsonGateway:
    def __init__(self):
        self.output = sys.stdout

    def _request(self, op, **payload):
        print(json.dumps({"op": op, **payload}, allow_nan=False), file=self.output, flush=True)
        reply = json.loads(sys.stdin.readline())
        if reply.get("op", op) != op or reply.get("ok") is False or "error" in reply:
            raise BoundaryViolationError(reply.get("error", "unexpected gateway response"))
        return reply.get("result", reply)

    def describe_task(self) -> TaskPublicSpec:
        return task_spec_from_dict(self._request("describe_task"))

    def read_observation(self) -> ObservationFrame:
        return observation_from_dict(self._request("read_observation"))

    def submit_action(self, chunk: ActionChunk) -> ActionReceipt:
        return action_receipt_from_dict(self._request("submit_action", chunk=to_json_dict(chunk)))

    def give_up(self, reason: str) -> EpisodeVerdictSummary:
        return verdict_summary_from_dict(self._request("give_up", reason=reason))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("entry", nargs="?")
    parser.add_argument("--entrypoint")
    gateway = _JsonGateway()
    try:
        args = parser.parse_args(argv)
        entry = args.entrypoint or args.entry or "entries.t1_general:run_episode"
        module, _, func = entry.partition(":")
        if not module.startswith("entries.") or not func.isidentifier() or func.startswith("_"):
            raise ValueError("expected entries.module:function")
        with redirect_stdout(sys.stderr):
            run = EntryPoint("policy", entry, "dg.entries").load()
            summary = run(PolicyClient(gateway))
            if not isinstance(summary, EpisodeVerdictSummary):
                raise TypeError("policy must return EpisodeVerdictSummary")
            line = json.dumps({"op": "worker_done", "ok": True, "summary": to_json_dict(summary)},
                              allow_nan=False)
    except (Exception, SystemExit) as exc:
        print(json.dumps({"op": "worker_done", "ok": False, "error": str(exc)}), flush=True)
        return 1
    print(line, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
