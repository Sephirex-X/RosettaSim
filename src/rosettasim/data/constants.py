"""Canonical agent encoding used by RosettaSim and RTE."""

SHIFT = 5
AGENT_SHAPE = {
    "vehicle": [4.3, 1.8, 1.0],
    "pedstrain": [0.5, 0.5, 1.0],
    "cyclist": [1.9, 0.5, 1.0],
}
AGENT_TYPE = ["veh", "ped", "cyc", "seed"]
AGENT_STATE = ["invalid", "valid", "enter", "exit"]
