import base64
import json
from pathlib import Path

RESOURCE = Path(__file__).parent / 'resources'
CONFIG = dict(model='gpt-6.1-sol', reasoning=dict(effort='medium'), max_output_tokens=8192, store=False)
SYSTEM = (RESOURCE / 'system.txt').read_text().strip()


def success_payload(row):
    timeline = '\n'.join(f't={t:.3f}s <image>' for t in row['times'])
    if row.get('task') is not None:
        card = json.loads((RESOURCE / 'task_cards.json').read_text())['tasks'][row['task']]
        general = (RESOURCE / 'general_rules.txt').read_text()
        user = (f"Task instruction: {card['instruction']}\n"
                f"You see {len(row['images'])} chronological moments from one recorded episode (about 2 per second). "
                'Each image shows simultaneous views, left to right: external 1 (low side view), wrist, external 2 (high overview of the whole table).\n'
                + timeline + '\n\n\n== SUCCESS CRITERION FOR THIS TASK (authoritative; it overrides your own reading of the instruction) ==\n'
                + f"SUCCESS means: {card['success']}\nThese are NOT success (near misses; if the best moment matches any of them, success=false):\n"
                + '\n'.join('- ' + s for s in card['not_success']) + f"\nHow to check: {card['checks']}\n\n" + general + '\n\n')
    else:
        user = (f"Task instruction: {row['instruction']}\n"
                f"You see {len(row['images'])} chronological moments from one recorded episode (about 2 per second). "
                'Each image shows simultaneous views, left to right: left external camera, wrist camera, right external camera.\n'
                + timeline + '\n\n== SUCCESS CRITERION ==\n'
                'No task-specific criterion is provided. Derive the success state literally from the instruction: the physical end state or event it asks for, applied to the named target object(s). Write that success definition as the items of "checks".\n\n'
                + RESOURCE.joinpath('general_rules_generic.txt').read_text())
    parts = []
    chunks = user.split('<image>')
    if len(chunks) - 1 != len(row['images']):
        raise ValueError('Image placeholder mismatch')
    for i, chunk in enumerate(chunks):
        parts.append(dict(type='input_text', text=chunk))
        if i < len(row['images']):
            data = Path(row['images'][i]).read_bytes()
            mime = 'image/png' if data.startswith(b'\x89PNG') else 'image/jpeg'
            parts.append(dict(type='input_image', detail='original', image_url=f'data:{mime};base64,' + base64.b64encode(data).decode()))
    return dict(**CONFIG, instructions=(RESOURCE / 'system.txt').read_text(), input=[dict(role='user', content=parts)])


def payload(row, metric, view=None):
    template = (RESOURCE/('fidelity_'+metric+'.txt')).read_text()
    paths = row['judgeability'] if metric=='judgeability' else row['perspectivity'][view]
    if metric=='judgeability':
        template = template.replace('{prompt}',row['prompt']).replace('{n_frames}',str(len(paths)))
    if row.get('camera_labels') == 'left-right':
        template=template.replace('[exterior camera 1 | wrist camera | exterior camera 2]', '[left external camera | wrist camera | right external camera]')
    parts = [dict(type='input_text', text=template)]
    for i,p in enumerate(paths):
        if metric=='judgeability':
            parts.append(dict(type='input_text',text=f"t={row['times'][i]:.3f}s "))
        data = Path(p).read_bytes()
        mime = 'image/png' if data.startswith(b'\x89PNG') else 'image/jpeg'
        parts.append(dict(type='input_image',detail='original',image_url=f'data:{mime};base64,'+base64.b64encode(data).decode()))
    messages = ([dict(role='system',content=SYSTEM)] if metric=='judgeability' else []) + [dict(role='user',content=parts)]
    return dict(**CONFIG, input=messages)
