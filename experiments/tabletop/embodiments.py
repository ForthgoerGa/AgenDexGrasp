"""Component catalog for training installations. Frozen scene IDs stay separate."""

from dataclasses import dataclass
from itertools import product
from math import pi

from tabletop_spec import INSTALLATION

Vector = tuple[float, float, float]
ZERO = (0., 0., 0.)


@dataclass(frozen=True)
class ArmSpec:
    arm_id: str
    dof: int
    flange_link: str
    home_rad: tuple[float, ...]
    base_z_m: float = INSTALLATION["base_z_m"]
    dual_half_spacing_m: float = INSTALLATION["dual_half_spacing_m"]
    flange_align_rpy_rad: Vector = ZERO
    flange_align_xyz_m: Vector = ZERO
    dual_yaw_deg: float = 15.
    dual_home_rad: tuple[float, ...] | None = None

    @property
    def urdf_relpath(self) -> str:
        return f"arm_{self.arm_id}.urdf"


@dataclass(frozen=True)
class ConnectorSpec:
    connector_id: str
    origin_xyz_m: Vector
    origin_rpy_rad: Vector
    urdf_relpath: str | None = None
    flange_xyz_m: Vector = ZERO
    flange_rpy_rad: Vector = ZERO
    spacer_m: float = 0.


@dataclass(frozen=True)
class HandSpec:
    hand_id: str
    dof: int
    palm_link: str
    fingertip_links: tuple[str, ...]
    finger_home_rad: tuple[float, ...]
    mount_link: str
    default_connector: str
    mirror_support: bool = True
    native_left: bool = False
    wrist_mount_xyz_m: Vector = ZERO
    wrist_mount_rpy_rad: Vector = ZERO

    @property
    def urdf_relpath(self) -> str:
        return f"hand_{self.hand_id}.urdf"


LEGACY_ARM = ArmSpec("xarm7", 7, "link7", INSTALLATION["arm_home_rad"], dual_yaw_deg=INSTALLATION["dual_yaw_deg"])
# INVARIANT: A 393 mm L30 and a 78 mm adapter require more than 521 mm of flange height.
MODULAR_XARM7 = ArmSpec("xarm7", 7, "link7", (
    -.20977886, -.33129068, .16909977, 1.16332388, .06709366, 1.49061075, -.04328139,
), base_z_m=.03)
ARMS = {a.arm_id: a for a in (
    MODULAR_XARM7,
    ArmSpec("xarm6", 6, "link6", (-.00000412, -.33505338, -1.16681953, .00000736, 1.5018729, -.00000463),
            base_z_m=.03),
    ArmSpec("panda", 7, "panda_link8", (.17458582, -.57266419, -.14410497, -2.41635666, -.08098368,
                                      1.84756329, .0753987), base_z_m=.03),
    # INVARIANT: The alternate UR shoulder and elbow solution keeps the flange pose with the elbow outboard.
    ArmSpec("ur10e", 6, "tool0", (-.47606946, -2.18052779, 2.27944252, -1.66971105, -pi/2, -2.04686578),
            base_z_m=.03, dual_home_rad=(-2.665522838, -.961064864, -2.279442521, -1.4718816, pi/2, -1.094726504)),
    # INVARIANT: A 385 mm reach clears the inward XHand thumb from the UR5e upper arm at home.
    ArmSpec("ur5e", 6, "tool0", (-.353553575, -1.877857374, 1.770617402, -1.463556355, -pi/2, -1.924349902),
            base_z_m=.03, dual_home_rad=(-2.788039079, -1.26373528, -1.770617402, -1.678036299, pi/2, -1.217242752)),
    ArmSpec("z1", 6, "tool0", (0., 2.031216, -1.979902, 1.518, 0., 0.),
            base_z_m=.25, flange_align_rpy_rad=(0., 0., pi)),
    ArmSpec("kuka", 7, "lbr_iiwa_link_7", (0., .01618612, 0., -1.92273066, 0., 1.20267588, 0.),
            base_z_m=.03, flange_align_rpy_rad=(0., 0., pi), flange_align_xyz_m=(0., 0., .04502)),
)}

# INVARIANT: Ry(pitch) Rz(pi) = Rz(pi) Ry(-pitch) reverses the palm while preserving the finger axis.
CONNECTORS = {c.connector_id: c for c in (
    ConnectorSpec("straight_0deg", (0., 0., .078), (0., 0., pi), "mount_straight.urdf"),
    ConnectorSpec("bent_90deg", (.0425, 0., .15359), (0., -pi / 2, pi),
                  "mount_bent.urdf", (0., 0., .055), (0., 0., -pi / 2), .055),
    ConnectorSpec("bent_45deg", (.03535534, 0., .09535534), (0., -pi / 4, pi), spacer_m=.06),
    ConnectorSpec("sharpa_wrist", (0., 0., .076), (0., 0., pi), "mount_sharpa.urdf",
                  (0., 0., .045), spacer_m=.045),
    ConnectorSpec("yaw_45deg", (0., 0., .076), (0., 0., -3 * pi / 4), spacer_m=.076),
    ConnectorSpec("eaas_quick_change", (.0645, 0., .1435), (0., -pi / 2, pi),
                  "mount_quick.urdf", (.00694, .05016, .0418), (0., 0., -pi / 2), .045),
)}

DIGITS = ("thumb", "index", "middle", "ring", "pinky")
HANDS = {h.hand_id: h for h in (
    HandSpec("xhand", 12, "right_hand_link",
             tuple(f"right_hand_{s}_tip" for s in ("thumb_rota", "index_rota", "mid", "ring", "pinky")),
             INSTALLATION["finger_home_rad"]["xhand"], "right_hand_link", "bent_90deg"),
    HandSpec("shadow", 22, "palm", ("thtip", "fftip", "mftip", "rftip", "lftip"),
             INSTALLATION["finger_home_rad"]["shadow"], "palm", "straight_0deg",
             wrist_mount_xyz_m=(0., 0., .01952), wrist_mount_rpy_rad=(0., 0., pi / 2)),
    HandSpec("leap", 16, "palm_lower", tuple(f"{s}_tip_head" for s in DIGITS[:4]),
             (0.,) * 16, "palm_lower", "straight_0deg",
             wrist_mount_xyz_m=(-.0117, .02291, .1), wrist_mount_rpy_rad=(0., -pi / 2, 0.)),
    HandSpec("wuji", 20, "palm_link", tuple(f"finger{i}_tip_link" for i in range(1, 6)),
             (0.,) * 20, "palm_link", "eaas_quick_change",
             wrist_mount_xyz_m=(0., 0., .009)),
    HandSpec("xhand_pro", 21, "xhand_right",
             tuple(f"{s}_top_link" for s in ("thumb", "index", "mid", "ring", "pinky")),
             (0.,) * 21, "xhand_right", "eaas_quick_change"),
    HandSpec("sharpa_wave", 22, "right_hand_C_MC", tuple(f"right_{s}_fingertip" for s in DIGITS),
             (0.,) * 22, "right_hand_C_MC", "sharpa_wrist",
             wrist_mount_xyz_m=(0., 0., .00487)),
    HandSpec("unitree_dex3_1", 7, "right_hand_palm_link",
             ("right_hand_thumb_2_link", "right_hand_index_1_link", "right_hand_middle_1_link"),
             (0.,) * 7, "socket", "straight_0deg",
             wrist_mount_rpy_rad=(0., 0., -pi / 2)),
    HandSpec("allegro_v4", 16, "palm_link", tuple(f"link_{i}4" for i in range(4)),
             (.5,) + (0.,) * 15, "base_link", "straight_0deg", native_left=True,
             wrist_mount_xyz_m=(.0091, 0., 0.)),
    HandSpec("inspire_rh56", 6, "right_hand_hand_base_link", tuple(f"right_hand_{s}_tip" for s in DIGITS),
             (0.,) * 6, "socket", "straight_0deg",
             wrist_mount_rpy_rad=(0., 0., pi / 2)),
    HandSpec("schunk_svh", 9, "right_hand_base_link", ("thtip", "fftip", "mftip", "rftip", "lftip"),
             (0.,) * 9, "right_hand_base_link", "straight_0deg",
             wrist_mount_xyz_m=(0., 0., .032), wrist_mount_rpy_rad=(0., 0., -pi / 2)),
    HandSpec("ability", 6, "base", tuple(f"{s}_tip" for s in DIGITS),
             (0.,) * 6, "base", "straight_0deg",
             wrist_mount_rpy_rad=(0., 0., -pi / 2)),
    HandSpec("linkerhand_l30", 17, "lh_base_link", tuple(f"lh_{s}_distal" for s in DIGITS),
             (0.,) * 17, "lh_base_link", "straight_0deg",
             wrist_mount_xyz_m=(0., 0., -.001)),
)}

PREASSEMBLED = {"xarm7__native__leap": "leap"}
ALIASES = {"bent45": "bent_45deg", "straight": "straight_0deg", "bent90": "bent_90deg", "yaw45": "yaw_45deg"}


def canonical_id(value: str) -> str:
    if isinstance(value, str):
        if value in INSTALLATION["finger_home_rad"] or value in PREASSEMBLED:
            return value
        if value in HANDS:
            return f"xarm7__{HANDS[value].default_connector}__{value}"
        parts = value.split("__")
        if len(parts) == 3:
            arm, connector, hand = parts
            connector = ALIASES.get(connector, connector)
            if arm in ARMS and connector in CONNECTORS and hand in HANDS:
                return f"{arm}__{connector}__{hand}"
    raise ValueError(f"unsupported embodiment {value!r}")


def components(value: str) -> tuple[ArmSpec, ConnectorSpec, HandSpec]:
    arm, connector, hand = canonical_id(value).split("__")
    return ARMS[arm], CONNECTORS[connector], HANDS[hand]


def matrix() -> tuple[str, ...]:
    return tuple("__".join(parts) for parts in product(ARMS, CONNECTORS, HANDS))
