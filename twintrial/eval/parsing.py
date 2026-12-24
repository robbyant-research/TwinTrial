import json, math, re


def strip_fence(text):
    return re.sub(r'^```(?:json)?\s*|\s*```$', '', text.strip())


def parse(text):
    """Retain verdicts; surface logical inconsistencies rather than relabel."""
    j = json.loads(strip_fence(text))
    def number(x):
        return type(x) in (int, float) and math.isfinite(x)
    if type(j['success']) is not bool or not number(j['success_score']) or not 0 <= j['success_score'] <= 1:
        raise ValueError('Invalid success / success_score')
    if not isinstance(j['checks'], list) or not j['checks']:
        raise ValueError('Missing checks')
    for c in j['checks']:
        if type(c['met']) is not bool or not all(isinstance(c[k], str) for k in ['item', 'view', 'observation']):
            raise ValueError('Malformed check')
        if c['t'] is not None and not number(c['t']):
            raise ValueError('Invalid check timestamp')
    if j['best_moment_t'] is not None and not number(j['best_moment_t']):
        raise ValueError('Invalid best_moment_t')
    for k in ['initial_state', 'closest_near_miss', 'evidence', 'quality_evidence']:
        if not isinstance(j[k], str):
            raise ValueError('Invalid ' + k)
    if type(j['progress']) not in (int, float) or j['progress'] not in [0, 25, 50, 75, 100]:
        raise ValueError('Invalid progress')
    if j['simulation_quality'] not in ['credible', 'corrupt', 'uncertain'] or j['task_evidence'] not in ['established', 'uncertain'] or type(j['visual_invalid']) is not bool:
        raise ValueError('Invalid quality fields')
    flags = []
    if j['success'] != (all(c['met'] for c in j['checks']) and j['closest_near_miss'] == 'none'):
        flags.append('success_check_mismatch')
    if j['visual_invalid'] != (j['simulation_quality'] == 'corrupt'):
        flags.append('quality_mismatch')
    if (j['progress'] == 100) != j['success']:
        flags.append('progress_mismatch')
    return j, flags


DIMENSIONS = ('clarity', 'robot_integrity', 'object_permanence', 'physical_plausibility', 'view_consistency', 'judgeability')

def parse_fidelity(text, metric):
    def unique(pairs):
        out = {}
        for k, v in pairs:
            if k in out:
                raise ValueError('Duplicate JSON key')
            out[k] = v
        return out
    value = json.loads(strip_fence(text), object_pairs_hook=unique)
    if metric == 'perspectivity':
        if set(value) != {'Perspectivity'} or set(value['Perspectivity']) != {'score', 'reason'}:
            raise ValueError('Invalid Perspectivity schema')
        scores = [value['Perspectivity']['score']]
        strings = [value['Perspectivity']['reason']]
    elif metric == 'judgeability':
        if set(value) != set(DIMENSIONS) | {'worst_artifact', 'note'}:
            raise ValueError('Invalid judgeability schema')
        scores = [value[k] for k in DIMENSIONS]
        strings = [value['worst_artifact'], value['note']]
    else:
        raise ValueError('Unknown metric')
    if any(type(s) is not int or not 1 <= s <= 5 for s in scores) or any(not isinstance(s, str) for s in strings):
        raise ValueError('Invalid score/reason')
    return value
