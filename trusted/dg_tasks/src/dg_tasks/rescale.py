import math
from typing import Any

from dg_contracts import BoundaryViolationError, InvalidContractError


def _scaled(value: Any, factor: float, field: str, *, positive: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidContractError(f"{field} must be numeric")
    try:
        result = float(value) * factor
    except OverflowError as exc:
        raise InvalidContractError(f"{field} overflows") from exc
    if not math.isfinite(result) or (positive and result <= 0.0):
        raise InvalidContractError(f"invalid scaled {field}")
    return result


def _triple(values: Any, factor: float, field: str, *, positive: bool = True) -> tuple[float, float, float]:
    if not isinstance(values, tuple) or len(values) != 3:
        raise InvalidContractError(f"{field} requires triples")
    x, y, z = values
    return (
        _scaled(x, factor, field, positive=positive),
        _scaled(y, factor, field, positive=positive),
        _scaled(z, factor, field, positive=positive),
    )


def _vertices(points: Any, factor: float, field: str) -> tuple[tuple[float, float, float], ...]:
    if not isinstance(points, tuple) or not points:
        raise InvalidContractError(f"{field} requires a nonempty tuple of vertices")
    return tuple(_triple(point, factor, field, positive=False) for point in points)


def rescale_tabletop_object(
    obj: dict[str, Any],
    factor: float,
    *,
    allow_sealed_eval: bool = False,
) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise InvalidContractError("tabletop object must be a dictionary")
    if type(allow_sealed_eval) is not bool:
        raise InvalidContractError("allow_sealed_eval must be a boolean")
    split_name = obj.get("split_name")
    if allow_sealed_eval:
        if split_name not in ("train", "sealed-test"):
            raise BoundaryViolationError("tabletop rescaling requires a train or sealed-test object")
    elif split_name != "train":
        raise BoundaryViolationError("tabletop rescaling requires a train object")
    for key in ("asset_id", "group_id", "base_model_id", "parent_id"):
        value = obj.get(key)
        if key == "parent_id" and value == "":
            continue
        if not isinstance(value, str) or not value.strip():
            raise InvalidContractError(f"invalid {key}")

    hidden = obj.get("hidden_props")
    if not isinstance(hidden, dict) or hidden.get("fixed") is not False:
        raise InvalidContractError("tabletop rescaling requires a movable object")
    if "scale" in obj or "scale" in hidden:
        raise InvalidContractError("simulator scale conflicts with baked geometry")
    pieces = obj.get("mesh_pieces")
    if not isinstance(pieces, tuple) or not pieces:
        raise InvalidContractError("mesh_pieces requires a nonempty tuple of collision pieces")

    factor = _scaled(factor, 1.0, "factor")
    # INVARIANT: At constant density mass scales with volume and inertia with mass times length squared.
    mass_factor = factor * factor * factor
    inertia_factor = mass_factor * factor * factor
    scaled_hidden = {**hidden, "mass_kg": _scaled(hidden.get("mass_kg"), mass_factor, "mass_kg")}
    for axis in ("com_x_m", "com_y_m", "com_z_m"):
        if axis in hidden:
            scaled_hidden[axis] = _scaled(hidden[axis], factor, axis, positive=False)
    result: dict[str, Any] = {
        **obj,
        "split_name": split_name,
        "tabletop_scale": _scaled(obj.get("tabletop_scale", 1.0), factor, "tabletop_scale"),
        "vertices_local_m": _vertices(obj.get("vertices_local_m"), factor, "vertices_local_m"),
        "mesh_pieces": tuple(_vertices(piece, factor, "mesh_pieces") for piece in pieces),
        "bbox_extents_m": _triple(obj.get("bbox_extents_m"), factor, "bbox_extents_m"),
        "diagonal_inertia_kg_m2": _triple(
            obj.get("diagonal_inertia_kg_m2"), inertia_factor, "diagonal_inertia_kg_m2"
        ),
        "hidden_props": scaled_hidden,
    }
    if "com_offset_m" in obj:
        result["com_offset_m"] = _triple(obj["com_offset_m"], factor, "com_offset_m", positive=False)
    return result
