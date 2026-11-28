from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple


UNKNOWN_LABEL = 0
IGNORE_LABEL = 255
FREE_LABEL = 17

OCC_LABEL_NAMES: Dict[int, str] = {
    0: "unknown",
    1: "barrier",
    2: "bicycle",
    3: "bus",
    4: "car",
    5: "construction_vehicle",
    6: "motorcycle",
    7: "pedestrian",
    8: "traffic_cone",
    9: "trailer",
    10: "truck",
    11: "driveable_surface",
    12: "other_flat",
    13: "sidewalk",
    14: "terrain",
    15: "manmade",
    16: "vegetation",
    17: "free",
}

DYNAMIC_CLASS_IDS: Tuple[int, ...] = (2, 3, 4, 5, 6, 7, 9, 10)
STATIC_CLASS_IDS: Tuple[int, ...] = (1, 8, 11, 12, 13, 14, 15, 16)
IGNORE_CLASS_IDS: Tuple[int, ...] = (UNKNOWN_LABEL, IGNORE_LABEL)

OCC_NAME_TO_ID: Dict[str, int] = {name: class_id for class_id, name in OCC_LABEL_NAMES.items()}

NUSCENES_CATEGORY_TO_OCC_NAME: Dict[str, str] = {
    "flat.driveable_surface": "driveable_surface",
    "flat.other": "other_flat",
    "flat.sidewalk": "sidewalk",
    "flat.terrain": "terrain",
    "human.pedestrian.adult": "pedestrian",
    "human.pedestrian.child": "pedestrian",
    "human.pedestrian.construction_worker": "pedestrian",
    "human.pedestrian.personal_mobility": "pedestrian",
    "human.pedestrian.police_officer": "pedestrian",
    "human.pedestrian.stroller": "pedestrian",
    "human.pedestrian.wheelchair": "pedestrian",
    "movable_object.barrier": "barrier",
    "movable_object.traffic_cone": "traffic_cone",
    "movable_object.trafficcone": "traffic_cone",
    "static.manmade": "manmade",
    "static.vegetation": "vegetation",
    "vehicle.bicycle": "bicycle",
    "vehicle.bus.bendy": "bus",
    "vehicle.bus.rigid": "bus",
    "vehicle.car": "car",
    "vehicle.construction": "construction_vehicle",
    "vehicle.emergency.ambulance": "car",
    "vehicle.emergency.police": "car",
    "vehicle.motorcycle": "motorcycle",
    "vehicle.trailer": "trailer",
    "vehicle.truck": "truck",
}

SHORT_CATEGORY_TO_OCC_NAME: Dict[str, str] = {
    "adult": "pedestrian",
    "barrier": "barrier",
    "bendy": "bus",
    "bicycle": "bicycle",
    "bus": "bus",
    "car": "car",
    "child": "pedestrian",
    "construction": "construction_vehicle",
    "construction_vehicle": "construction_vehicle",
    "construction_worker": "pedestrian",
    "driveable_surface": "driveable_surface",
    "manmade": "manmade",
    "motorcycle": "motorcycle",
    "other_flat": "other_flat",
    "pedestrian": "pedestrian",
    "police_officer": "pedestrian",
    "rigid": "bus",
    "sidewalk": "sidewalk",
    "terrain": "terrain",
    "traffic_cone": "traffic_cone",
    "trafficcone": "traffic_cone",
    "trailer": "trailer",
    "truck": "truck",
    "vegetation": "vegetation",
}


@dataclass(frozen=True)
class OccCategory:
    semantic_id: int
    semantic_name: str
    semantic_group: str
    is_dynamic: bool
    is_static: bool


def labels_to_csv(class_ids: Iterable[int]) -> str:
    return ",".join(str(class_id) for class_id in class_ids)


def semantic_group_for_id(semantic_id: int) -> str:
    if semantic_id in DYNAMIC_CLASS_IDS:
        return "dynamic"
    if semantic_id in STATIC_CLASS_IDS:
        return "static"
    if semantic_id == FREE_LABEL:
        return "free"
    return "ignore"


def category_from_occ_name(occ_name: Optional[str]) -> OccCategory:
    if occ_name is None:
        semantic_id = IGNORE_LABEL
        semantic_name = "ignore"
    else:
        semantic_id = OCC_NAME_TO_ID.get(occ_name, IGNORE_LABEL)
        semantic_name = OCC_LABEL_NAMES.get(semantic_id, "ignore")
    group = semantic_group_for_id(semantic_id)
    return OccCategory(
        semantic_id=semantic_id,
        semantic_name=semantic_name,
        semantic_group=group,
        is_dynamic=group == "dynamic",
        is_static=group == "static",
    )


def map_nuscenes_category_to_occ(category_name: str) -> OccCategory:
    normalized = str(category_name).strip()
    occ_name = NUSCENES_CATEGORY_TO_OCC_NAME.get(normalized)
    if occ_name is None:
        short_name = normalized.split(".")[-1]
        occ_name = SHORT_CATEGORY_TO_OCC_NAME.get(short_name)
    return category_from_occ_name(occ_name)
