"""Keep planning permission separate from the outcome measured on the tool."""


def options(*flags):
    if any(type(flag) is not bool for flag in flags):
        raise ValueError("Verification options must be boolean")


def withhold(
    plan,
    *,
    require_verified=True,
    require_new_finger=False,
    require_first_contact=False,
    require_low_motion=False,
):
    """Return the reason to withhold a command, or None.

    These flags are computed from the two planning reconstructions.
    Do not interpret them as a physical success record.
    """
    options(require_verified, require_new_finger, require_first_contact, require_low_motion)
    if not any((require_verified, require_new_finger, require_first_contact, require_low_motion)):
        return None
    if plan.get("verified") is not True or plan.get("load_verified") is not True:
        return "unverified_load"
    if (require_new_finger or require_first_contact) and plan.get("same_new_finger") is not True:
        return "no_common_new_finger"
    if require_first_contact and plan.get("first_contact_both") is not True:
        return "prior_contact"
    if require_low_motion and plan.get("low_motion") is not True:
        return "motion_or_load_margin"
    return None


def passed(wrap, engagement, *, require_new_finger=False, require_first_contact=False):
    """Optional stricter success modes, for a measured trial or a saved capture."""
    options(require_new_finger, require_first_contact)
    if not wrap["ok"]:
        return False
    if require_first_contact:
        return bool(set(engagement["first_contact"]) & set(engagement["visible"]) & set(wrap["recruited"]))
    if require_new_finger:
        return bool(set(engagement["visible"]) & set(wrap["recruited"]))
    return True
