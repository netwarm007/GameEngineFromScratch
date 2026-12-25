"""Advisory land-use policy; zoning evidence must come from the caller."""


EXAMPLE_POLICY = {
    "residential": {
        "housing": "allowed",
        "neighborhood_retail": "conditional",
        "large_commercial": "excluded",
        "industrial": "excluded",
    },
    "commercial": {
        "housing": "conditional",
        "neighborhood_retail": "allowed",
        "large_commercial": "allowed",
        "industrial": "excluded",
    },
    "industrial": {
        "housing": "excluded",
        "neighborhood_retail": "conditional",
        "large_commercial": "excluded",
        "industrial": "allowed",
        "logistics": "allowed",
    },
}


def assess_land_use(zone, use, *, policy=None):
    """Apply explicitly supplied categories; unknown is never treated as approval."""
    if zone is not None and (not isinstance(zone, str) or not zone):
        raise ValueError("zone must be a nonempty string or None")
    if not isinstance(use, str) or not use:
        raise ValueError("use must be a nonempty string")
    policy = EXAMPLE_POLICY if policy is None else policy
    if not isinstance(policy, dict) or any(
            not isinstance(category, str) or not category or not isinstance(rules, dict) or
            any(not isinstance(activity, str) or not activity or
                decision not in ("allowed", "conditional", "excluded")
                for activity, decision in rules.items())
            for category, rules in policy.items()):
        raise ValueError("invalid land-use policy")
    decision = policy.get(zone, {}).get(use, "unknown")
    return {"zone": zone, "use": use, "decision": decision,
            "status": "planning_screen_only"}
