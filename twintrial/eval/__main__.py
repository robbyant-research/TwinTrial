import argparse
import csv
import json
import os
import time
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from twintrial.eval.frames import extract, indices, smallest_size, trajectory_window, video_lengths
from twintrial.eval.metrics import cohort_fields, summarize
from twintrial.eval.parsing import parse, parse_fidelity
from twintrial.eval.requests import payload, success_payload


def post(client, endpoint, headers, body, retries):
    import httpx
    for attempt in range(retries + 1):
        try:
            response = client.post(endpoint, headers=headers, json=body)
        except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError):
            if attempt == retries:
                raise
        else:
            if attempt == retries or not (response.status_code == 429 or 500 <= response.status_code < 600):
                response.raise_for_status()
                return response
        time.sleep(2 ** min(attempt, 6))


def validate(cases):
    if not isinstance(cases, list) or not cases or not all(isinstance(c, dict) for c in cases):
        raise ValueError('Expected a nonempty case list')
    fields = cohort_fields(cases, ('cell', 'real_videos', 'real_times', 'task', 'camera_labels', 'perspective_size', 'effective_end_step'))
    if 'real_times' in fields and 'real_videos' not in fields:
        raise ValueError('real_times requires real_videos')
    cards = json.loads((Path(__file__).parent / 'resources/task_cards.json').read_text())['tasks']
    by_id = {}
    for case in cases:
        key = case.get('case_id')
        if not isinstance(key, str) or not key or key in by_id or type(case.get('label')) is not bool:
            raise ValueError('Expected unique case IDs and boolean labels')
        if not isinstance(case.get('instruction'), str) or ('task' in case and case['task'] not in cards):
            raise ValueError(f'Invalid instruction or task for {key}')
        size = case.get('perspective_size')
        if size is not None and (len(size) != 2 or any(type(n) is not int or n <= 0 for n in size)):
            raise ValueError(f'Invalid perspective_size for {key}')
        for prefix in (('', 'real_') if 'real_videos' in fields else ('',)):
            paths = case.get(prefix + 'videos')
            if not isinstance(paths, list) or len(paths) != 3 or not all(isinstance(p, str) and p for p in paths):
                raise ValueError(f'Expected three {prefix}videos for {key}')
            times = case.get(prefix + 'times', case['times'])
            if not isinstance(times, list):
                raise ValueError(f'Expected {prefix}times for {key}')
            indices(trajectory_window(times, case.get('effective_end_step'))[0])
        by_id[key] = case
    return by_id


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('videos', type=Path)
    parser.add_argument('labels', type=Path, help='JSON array of case_id, instruction, label, videos (three ordered paths), times; optional task (Franka task card key), cell, effective_end_step, perspective_size, camera_labels, real_videos, real_times')
    parser.add_argument('output', type=Path)
    parser.add_argument('--resume', action='store_true', help='Append unfinished cases and regenerate metrics')
    parser.add_argument('--retries', type=int, default=3, help='Retries per transient failure (default 3)')
    args = parser.parse_args()
    if args.retries < 0:
        parser.error('--retries must be nonnegative')
    cases = json.loads(args.labels.read_text())
    by_id = validate(cases)
    args.output.mkdir(parents=True, exist_ok=args.resume)
    path = args.output / 'verdicts.jsonl'
    results = []
    separator = ''
    if args.resume and path.exists():
        previous = path.read_text()
        results = [json.loads(line) for line in previous.splitlines()]
        if previous and not previous.endswith('\n'):
            separator = '\n'
        for row in results:
            case = by_id.get(row['case_id'])
            if (case is None or case['label'] != row['label']
                    or ('cell' in case) != ('cell' in row) or case.get('cell') != row.get('cell')
                    or any((k in row) != ('real_videos' in case) for k in ('delta_validity', 'delta_perspectivity'))
                    or 'validity' not in row or 'perspectivity' not in row):
                parser.error('Existing verdicts do not match this case list')
        if results:
            summarize(results)
    done = {row['case_id'] for row in results}
    import httpx
    endpoint = os.environ.get('OPENAI_BASE_URL', 'https://api.openai.com/v1').rstrip('/') + '/responses'
    with httpx.Client(timeout=600) as client, path.open('a' if args.resume else 'x') as log:
        for case in cases:
            if case['case_id'] in done:
                continue
            headers = {'Authorization': 'Bearer ' + os.environ['OPENAI_API_KEY']}
            videos = [args.videos / p for p in case['videos']]
            times, lengths = trajectory_window(case['times'], case.get('effective_end_step'))
            if any(n not in lengths for n in video_lengths(videos)):
                raise ValueError('Unexpected video length for ' + case['case_id'])
            with TemporaryDirectory() as tmp:
                frames = extract(videos, times, Path(tmp)/'frames', case.get('perspective_size') or smallest_size(videos), len(times))
                row = dict(**frames, instruction=case['instruction'], prompt=case['instruction'],
                           task=case.get('task'), images=frames['judgeability'], camera_labels=case.get('camera_labels'))
                def score(body):
                    response = post(client, endpoint, headers, body, args.retries)
                    return ''.join(part['text'] for message in response.json()['output']
                                   for part in message.get('content', []) if part['type'] == 'output_text')
                verdict, flags = parse(score(success_payload(row)))
                quality = parse_fidelity(score(payload(row, 'judgeability')), 'judgeability')
                views = [parse_fidelity(score(payload(row, 'perspectivity', i)), 'perspectivity') for i in range(3)]
                record = dict(case_id=case['case_id'], label=case['label'], **verdict, flags=flags,
                              quality=quality, views=views, validity=quality['judgeability'],
                              perspectivity=mean(v['Perspectivity']['score'] for v in views)/5)
                if 'real_videos' in case:
                    real = [args.videos / path for path in case['real_videos']]
                    real_times, allowed = trajectory_window(case.get('real_times', case['times']), case.get('effective_end_step'))
                    if any(n not in allowed for n in video_lengths(real)):
                        raise ValueError('Unexpected real video length for ' + case['case_id'])
                    ref = extract(real, real_times, Path(tmp)/'real', case.get('perspective_size') or smallest_size(videos), len(real_times))
                    ref.update(prompt=row['prompt'], camera_labels=row['camera_labels'])
                    real_q = parse_fidelity(score(payload(ref, 'judgeability')), 'judgeability')
                    real_p = [parse_fidelity(score(payload(ref, 'perspectivity', i)), 'perspectivity') for i in range(3)]
                    record.update(real_quality=real_q, real_views=real_p,
                                  delta_validity=record['validity']-real_q['judgeability'],
                                  delta_perspectivity=record['perspectivity']-mean(v['Perspectivity']['score'] for v in real_p)/5)
                if 'cell' in case:
                    record['cell'] = case['cell']
                log.write(separator + json.dumps(record)+'\n')
                separator = ''
                log.flush()
                results.append(record)
    metrics = summarize(results)
    with (args.output/'metrics.csv').open('w' if args.resume else 'x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics))
        writer.writeheader()
        writer.writerow(metrics)


if __name__ == '__main__':
    main()
