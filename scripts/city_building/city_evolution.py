"""Review changing housing demand and preview non-destructive asset revisions."""

from dataclasses import dataclass


def _count(value, name):
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


@dataclass(frozen=True)
class BuildingVersion:
    asset_id: str
    site_id: str
    revision: int
    dwellings: int
    bed_places: int
    shops: int = 0
    occupied_households: int = None
    residents: int = None

    def __post_init__(self):
        if not isinstance(self.asset_id, str) or not self.asset_id:
            raise ValueError("asset_id must be nonempty")
        if not isinstance(self.site_id, str) or not self.site_id:
            raise ValueError("site_id must be nonempty")
        for name in ("revision", "dwellings", "bed_places", "shops"):
            _count(getattr(self, name), name)
        if self.revision < 1:
            raise ValueError("revision starts at one")
        for name, limit in (("occupied_households", self.dwellings), ("residents", self.bed_places)):
            value = getattr(self, name)
            if value is not None:
                _count(value, name)
                if value > limit:
                    raise ValueError(f"{name} exceeds capacity")
        if (self.occupied_households is not None and self.residents is not None and
                self.residents < self.occupied_households):
            raise ValueError("occupied households require at least one resident each")


def assess_scenario(buildings, *, target_households, target_residents, target_shops):
    """Compare current named versions to explicit demand without changing them."""
    for name, value in (("target_households", target_households),
                        ("target_residents", target_residents), ("target_shops", target_shops)):
        _count(value, name)
    buildings = tuple(buildings)
    if not all(isinstance(item, BuildingVersion) for item in buildings):
        raise ValueError("buildings must be BuildingVersion values")
    if len({item.asset_id for item in buildings}) != len(buildings):
        raise ValueError("one current version per asset is required")
    if len({item.site_id for item in buildings}) != len(buildings):
        raise ValueError("one current building version per pilot site is required")
    capacity = {"dwellings": sum(b.dwellings for b in buildings),
                "bed_places": sum(b.bed_places for b in buildings),
                "shops": sum(b.shops for b in buildings)}
    return {
        "capacity": capacity,
        "shortfall": {"dwellings": max(0, target_households - capacity["dwellings"]),
                      "bed_places": max(0, target_residents - capacity["bed_places"]),
                      "shops": max(0, target_shops - capacity["shops"])},
        "occupancy_known": all(b.occupied_households is not None and b.residents is not None
                               for b in buildings),
        "limitations": ["Aggregate beds do not prove each household fits a dwelling.",
                        "Existing stock may be occupied; nominal capacity is not vacant capacity."],
    }


def preview_revision(current, proposed, *, vacant_relocation_dwellings,
                     vacant_relocation_bed_places):
    """Describe displacement and capacity changes; never mutate or approve."""
    if not isinstance(current, BuildingVersion) or not isinstance(proposed, BuildingVersion):
        raise ValueError("current and proposed must be building versions")
    if (current.asset_id != proposed.asset_id or current.site_id != proposed.site_id or
            proposed.revision != current.revision + 1):
        raise ValueError("proposal must be the next revision of the same asset and site")
    if proposed.occupied_households is not None or proposed.residents is not None:
        raise ValueError("proposed occupancy is unknown until it is actually assigned")
    _count(vacant_relocation_dwellings, "vacant_relocation_dwellings")
    _count(vacant_relocation_bed_places, "vacant_relocation_bed_places")
    occupancy_known = current.occupied_households is not None and current.residents is not None
    relocation_sufficient = (None if not occupancy_known else
                             current.occupied_households <= vacant_relocation_dwellings and
                             current.residents <= vacant_relocation_bed_places)
    return {
        "asset_id": current.asset_id,
        "site_id": current.site_id,
        "from_revision": current.revision,
        "to_revision": proposed.revision,
        "capacity_change": {"dwellings": proposed.dwellings - current.dwellings,
                            "bed_places": proposed.bed_places - current.bed_places,
                            "shops": proposed.shops - current.shops},
        "affected_households": current.occupied_households,
        "affected_residents": current.residents,
        "aggregate_relocation_sufficient": relocation_sufficient,
        "status": "preview_only",
        "limitations": ["No demolition or placement is performed.",
                        "Relocation totals do not check individual household fit.",
                        "Land use, access, infrastructure and policy need independent review."],
    }
