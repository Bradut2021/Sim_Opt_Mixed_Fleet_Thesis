"""Hydrogen closures on the local service-road coordinates in the workbook."""

import math

import networkx as nx


class ServiceRoadUnavailableError(RuntimeError):
    """An otherwise connected service route is temporarily closed by safety zones."""


def road_blocking_gate_ids(airport):
    """Validate the stands whose large zones can close the trailer-parking link."""
    values = getattr(airport, "hydrogen_safety", {}).get(
        "service_road_blocking_gate_ids", ["A1"])
    if not isinstance(values, (list, tuple)) or any(
            not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError("Hydrogen service_road_blocking_gate_ids must be a list of stand IDs")
    normalized = [value.strip().upper() for value in values]
    if len(set(normalized)) != len(normalized):
        raise ValueError("Hydrogen service_road_blocking_gate_ids must not contain duplicate stand IDs")
    return frozenset(normalized)


def road_blocking_policy(airport):
    """Read the critical stands, diameter threshold and depot connection endpoints."""
    settings = getattr(airport, "hydrogen_safety", {})
    gates = road_blocking_gate_ids(airport)
    threshold = settings.get("service_road_blocking_min_diameter_m", 50.0)
    if (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold) or threshold <= 0):
        raise ValueError("Hydrogen service_road_blocking_min_diameter_m must be finite and positive")
    depots = settings.get("service_road_blocked_depot_ids")
    if "service_road_blocked_depot_ids" in settings and (
            not isinstance(depots, (list, tuple))
            or any(not isinstance(value, str) or not value.strip() for value in depots)
            or len(set(depots)) != len(depots)):
        raise ValueError("Hydrogen service_road_blocked_depot_ids must list distinct depot node IDs")
    return gates, float(threshold), depots


def road_safety_centre(airport, gate):
    """Locate the aircraft connection point above its road-entry reference node."""
    entry = getattr(airport, "service_locations", {}).get(getattr(gate, "service_node", None))
    if entry is None:
        return None
    offset = getattr(airport, "hydrogen_safety", {}).get(
        "service_road_reference_offset_m", [0.0, -10.0])
    if (not isinstance(offset, (list, tuple)) or len(offset) != 2
            or not all(isinstance(value, (int, float)) and not isinstance(value, bool)
                       and math.isfinite(value) for value in offset)):
        raise ValueError("Hydrogen service-road reference offset needs two finite metre values")
    return entry["x_m"] + offset[0], entry["y_m"] + offset[1]


def road_safety_footprint(airport, gate, diameter):
    """Identify the trailer-parking links closed by a stand's safety footprint."""
    diameter = float(diameter)
    if not math.isfinite(diameter) or diameter < 0:
        raise ValueError("Service-road safety diameter must be finite and nonnegative")
    gates, threshold, configured_depots = road_blocking_policy(airport)
    if getattr(gate, "gate_id", "").strip().upper() not in gates or diameter < threshold:
        return set(), set()
    locations = getattr(airport, "service_locations", {})
    depots = set(configured_depots) if configured_depots is not None else {
        node for node, item in locations.items() if item["node_type"] == "depot"}
    edges = {(origin, destination) for origin, destination in airport.service_network.edges
             if origin in depots or destination in depots}
    return set(), edges


def active_road_closures(airport, truck_id=None):
    """Block new entries while trucks already on the affected link clear it."""
    nodes, edges = set(), set()
    for cycle in getattr(airport, "safety_cycles", ()):
        clearing = getattr(cycle, "clearing_trucks", ())
        if truck_id in clearing and not cycle.active:
            continue
        nodes.update(getattr(cycle, "service_nodes", ()))
        edges.update(getattr(cycle, "service_edges", ()))
    return nodes, edges


def road_access_metrics(airport, gate, diameter):
    """Count directly closed roads and access pairs disconnected by the zone."""
    cache = getattr(airport, "_road_access_impact_cache", None)
    if cache is None:
        cache = airport._road_access_impact_cache = {}
    key = gate.gate_id, float(diameter)
    if key in cache:
        return cache[key]
    nodes, edges = road_safety_footprint(airport, gate, diameter)
    metrics = dict(blocked_node_count=len(nodes),
                   blocked_edge_count=len({tuple(sorted(edge)) for edge in edges}),
                   blocked_access_pairs=0, total_access_pairs=0, fraction=0.0)
    if not nodes and not edges:
        cache[key] = metrics
        return metrics
    original = airport.service_network
    remaining = original.copy()
    remaining.remove_nodes_from(nodes)
    remaining.remove_edges_from(edges)
    origins = [name for name, item in airport.service_locations.items()
               if item["node_type"] in {"depot", "parking"}]
    total = blocked = 0
    for origin in origins:
        reachable = nx.descendants(original, origin) | {origin}
        available = (nx.descendants(remaining, origin) | {origin}
                     if origin in remaining else set())
        for other in airport.gates:
            destination = getattr(other, "service_node", None)
            if other.gate_id == gate.gate_id or not other.assignable or destination not in reachable:
                continue
            total += 1
            blocked += destination not in available
    # Count disconnected access pairs independently of the road grid spacing.
    metrics.update(blocked_access_pairs=blocked, total_access_pairs=total,
                   fraction=blocked / total if total else 0.0)
    cache[key] = metrics
    return cache[key]


