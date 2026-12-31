"""
A second view of every component, by the method of Regulation (EU) 2023/1669, Annex IV point 5 (repairability
index), which builds on EN 45554. It is shown beside the score and never changes it.

The regulation covers smartphones and slate tablets only. EN 45554 itself is not free to read, so its own tables
were not checked; the definitions used here are those printed in Annex I of the regulation (points 16 to 20, 43, 44).
"""
from core.edim import by_hand, glue_joints, tool_name

NOTE = ("Aligned with the method of Regulation (EU) 2023/1669, Annex IV point 5, which builds on EN 45554. That regulation covers "
        "smartphones and tablets only. Not certified. Counted from the complete product; the regulation counts "
        "fasteners and tools from the previous priority part on.")
BASIC = ("Phillips", "Torx", "Hex", "slotted")               # screwdrivers and keys named in Annex I point 43


def depth_points(steps):
    return next((p for limit, p in ((2, 5), (5, 4), (10, 3), (15, 2)) if steps <= limit), 1)


def view(steps, info, rules, adj):
    """dict(depth, fasteners, tools, note), each with points from 1 to 5."""
    depth, in_hand, once, special, tools = 0, None, set(), set(), False
    for s in steps:                                          # a step ends with a part taken off or a tool changed
        bom = info[s["part"]]["bom"]
        depth += len(s.get("unplug", []))
        if info[s["part"]]["category"] != "fastener":
            depth += 1 + sum(info[x]["category"] != "fastener" for x in s.get("unit", []))
            continue
        if bom.get("fastener_type") == "plug":
            depth += 1
            continue
        tool = tool_name(rules, bom)
        if by_hand(tool):
            continue
        tools = True
        if tool != in_hand:
            depth, in_hand = depth + 1, tool
        if bom.get("fastener_type") == "rivet":
            once.add("rivets")
        if bom.get("fastener_type") == "rivet" or (bom.get("drive") or "") not in BASIC:
            special.add(tool)
    if glue_joints(steps, info, adj):
        once.add("glue")
    any_fastener = any(info[s["part"]]["category"] == "fastener" and info[s["part"]]["bom"].get("fastener_type") != "plug" for s in steps)
    return {
        "depth": {"points": depth_points(depth), "steps": depth, "why": f"{depth} step{'s' * (depth != 1)} (part taken off or tool changed)"},
        "fasteners": {"points": 1 if once else 5,
                      "why": (f"{' and '.join(sorted(once))} cannot be used again; 3 points if new ones come with the spare part" if once
                              else "all fasteners can be used again" if any_fastener else "no fasteners in the way")},
        "tools": {"points": 1 if special else 4 if tools else 5,
                  "why": (f"needs a tool that is not a basic one: {', '.join(sorted(special))}" if special
                          else "basic tools" if tools else "no tools")},
        "note": NOTE}
