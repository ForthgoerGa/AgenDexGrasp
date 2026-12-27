"""Task-specific candidates consuming the public cloud stream only."""

from dg_contracts import EmbodimentPublicSpec

from .cloud_policy import CloudAttempt
from .cloud_recovery import make_attempt
from .opc_t5_xhand import Candidate as T5Xhand
from .opc_t5_shadow import Candidate as T5Shadow
from .opc_t5_wuji import Candidate as T5Wuji
from .opc_t3_xhand import Candidate as T3Xhand
from .opc_t3_shadow import Candidate as T3Shadow
from .opc_t3_wuji import Candidate as T3Wuji
from .opc_t6_xhand import Candidate as T6Xhand
from .opc_t6_shadow import Candidate as T6Shadow
from .opc_t6_wuji import Candidate as T6Wuji
from .opc_t7_in_box_xhand import Candidate as T7InBoxXhand
from .opc_t7_in_box_shadow import Candidate as T7InBoxShadow
from .opc_t7_in_box_wuji import Candidate as T7InBoxWuji
from .opc_t7_in_cabinet_xhand import Candidate as T7InCabinetXhand
from .opc_t7_in_cabinet_shadow import Candidate as T7InCabinetShadow
from .opc_t7_in_cabinet_wuji import Candidate as T7InCabinetWuji


_CANDIDATES = {
    ("T5", "xhand"): T5Xhand,
    ("T5", "shadow"): T5Shadow,
    ("T5", "wuji"): T5Wuji,
    ("T3", "xhand"): T3Xhand,
    ("T3", "shadow"): T3Shadow,
    ("T3", "wuji"): T3Wuji,
    ("T6", "xhand"): T6Xhand,
    ("T6", "shadow"): T6Shadow,
    ("T6", "wuji"): T6Wuji,
    ("T7_in_box", "xhand"): T7InBoxXhand,
    ("T7_in_box", "shadow"): T7InBoxShadow,
    ("T7_in_box", "wuji"): T7InBoxWuji,
    ("T7_in_cabinet", "xhand"): T7InCabinetXhand,
    ("T7_in_cabinet", "shadow"): T7InCabinetShadow,
    ("T7_in_cabinet", "wuji"): T7InCabinetWuji,
}


def make_cloud_candidate(task: str, hand: str, bodies: tuple[EmbodimentPublicSpec, ...],
                         *, simulated: bool = False, max_ticks: int = 480) -> CloudAttempt:
    try:
        controller = _CANDIDATES[task, hand]
    except KeyError as exc:
        raise ValueError("unsupported cloud task or hand") from exc
    return make_attempt(task, bodies, lambda: controller(bodies), simulated=simulated, max_ticks=max_ticks)
