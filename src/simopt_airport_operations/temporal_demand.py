"""Balance generated traffic by time of day without using simulated outcomes."""
from collections import Counter
import math

import networkx as nx

from .results import keyed_rng


def period_minutes(settings):
    """Return the configured clock-period length in minutes."""
    value = settings.get('temporal_spread', {}).get('period_minutes', 240)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0 or 1440 % value:
        raise ValueError('temporal_spread.period_minutes must be a positive integer dividing 1440')
    return value


def apportion(total, weights):
    """Allocate a fixed number of added visits by largest remainders."""
    total_weight = sum(weights.values())
    if total_weight <= 0:
        raise ValueError('No eligible time periods for added traffic')
    raw = {period: total * weight / total_weight for period, weight in weights.items()}
    result = {period: math.floor(value) for period, value in raw.items()}
    remaining = total - sum(result.values())
    for period in sorted(raw, key=lambda p: (-(raw[p] - result[p]), p))[:remaining]:
        result[period] += 1
    return result


def growth_periods(slots, extra, settings, start, end, durations):
    """Distribute added visits in proportion to retained arrival demand."""
    size = period_minutes(settings)
    counts = Counter(slot['time_period'] for slot in slots)
    minimum_duration = min(durations)
    available = {}
    for period in range(1440 // size):
        earliest = max(start, period * size)
        latest = min(end - minimum_duration, (period + 1) * size - 1)
        if latest >= earliest:
            available[period] = latest - earliest + 1
    weights = {p: counts.get(p, 0) for p in available}
    if not any(weights.values()):
        weights = available
    counts = apportion(extra, weights) if extra else {p: 0 for p in available}
    return [(period, rank, count) for period, count in sorted(counts.items())
            for rank in range(count)]


def balanced_matching(slots, tokens, seed):
    """Meet quotas exactly and minimise squared temporal allocation errors."""
    if len(slots) != len(tokens):
        raise ValueError('Fleet quota count differs from scheduled visit count')
    groups = list(dict.fromkeys(tokens))
    quotas = Counter(tokens)
    graph = nx.DiGraph()
    graph.add_node('source', demand=-len(slots))
    graph.add_node('sink', demand=len(slots))
    for index in range(len(slots)):
        graph.add_edge(('visit', index), 'sink', capacity=1, weight=0)
    for group_id, (kind, market) in enumerate(groups):
        quota = quotas[kind, market]
        group = ('quota', group_id)
        graph.add_edge('source', group, capacity=quota, weight=0)
        scope = [slot for slot in slots if market is None or slot['market'] == market]
        scope_counts = Counter(slot['time_period'] for slot in scope)
        for period, count in sorted(scope_counts.items()):
            eligible = [i for i, slot in enumerate(slots)
                        if slot['time_period'] == period and kind in slot['choices']
                        and (market is None or slot['market'] == market)]
            if not eligible:
                continue
            band = ('quota_period', group_id, period)
            target = quota * count / len(scope)
            # Use the marginal squared allocation error as the cost of each extra unit.
            for unit in range(1, min(quota, len(eligible)) + 1):
                node = ('unit', group_id, period, unit)
                cost = round((2 * unit - 1 - 2 * target) * 1_000_000_000)
                graph.add_edge(group, node, capacity=1, weight=cost)
                graph.add_edge(node, band, capacity=1, weight=0)
            for index in eligible:
                tie = keyed_rng(seed, 'temporal_assignment',
                    slots[index]['row']['Aircraft Registration'], kind, market).randrange(1000)
                graph.add_edge(band, ('visit', index), capacity=1, weight=tie)
    try:
        _, flow = nx.network_simplex(graph)
    except nx.NetworkXUnfeasible as error:
        raise ValueError('No complete mission-feasible temporal fleet allocation') from error
    token_indices = {group: [i for i, value in enumerate(tokens) if value == group] for group in groups}
    assignments = []
    for group_id, group in enumerate(groups):
        for node, outgoing in flow.items():
            if not isinstance(node, tuple) or node[:2] != ('quota_period', group_id):
                continue
            for visit, quantity in outgoing.items():
                if quantity:
                    assignments.append((visit[1], token_indices[group].pop()))
    if len(assignments) != len(slots):
        raise ValueError('Incomplete temporal fleet allocation')
    return sorted(assignments)


def temporal_audit(schedule, size, slots=(), tokens=()):
    """Export observed fleet percentages in each clock period, including zeros."""
    groups = {}
    for row in schedule:
        hour, minute = map(int, row['Arrival Time'][:5].split(':'))
        period = (60 * hour + minute) // size
        groups.setdefault(period, []).append(row)
    rows = []
    for period, visits in sorted(groups.items()):
        counts = Counter(row['Aircraft Type'] for row in visits)
        start, end = period * size, (period + 1) * size
        row=dict(period_start=f'{start//60:02d}:{start%60:02d}',
            period_end=f'{end//60:02d}:{end%60:02d}', total_visits=len(visits),
            added_visits=sum(row['Traffic Group'] == 'Added traffic' for row in visits),
            conventional=counts['Conventional'], hydrogen=counts['Hydrogen'],
            electric=counts['Electric'], hybrid=counts['Hybrid-electric'],
            hydrogen_share=counts['Hydrogen']/len(visits),
            electric_based_share=(counts['Electric']+counts['Hybrid-electric'])/len(visits))
        expected=Counter()
        eligible=Counter()
        for (kind,market),quota in Counter(tokens).items():
            scope=[slot for slot in slots if market is None or slot['market']==market]
            count=sum(slot['time_period']==period for slot in scope)
            expected[kind]+=quota*count/len(scope)
            eligible[kind]+=sum(slot['time_period']==period and kind in slot['choices'] for slot in scope)
        limited=[]
        for kind,label in (('Hydrogen','hydrogen'),('Electric','electric'),('Hybrid-electric','hybrid')):
            row[label+'_expected_by_scope']=expected[kind]
            row[label+'_eligible_visits']=eligible[kind]
            if expected[kind]>eligible[kind]+1e-9:
                limited.append(kind)
        row['feasibility_limited_carriers']=';'.join(limited)
        rows.append(row)
    return rows
