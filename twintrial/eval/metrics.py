from collections import defaultdict
from statistics import mean

import numpy as np

def cohort_fields(rows, fields):
    present = set()
    for field in fields:
        count = sum(field in row for row in rows)
        if count and count != len(rows):
            raise ValueError(f'Inconsistent {field} across cases')
        if count:
            present.add(field)
    if 'cell' in present:
        for row in rows:
            try:
                hash(row['cell'])
            except TypeError as exc:
                raise ValueError('Expected a hashable cell') from exc
    return present


def summarize(rows):
    if not rows or len({r['case_id'] for r in rows}) != len(rows):
        raise ValueError('Expected one row per case in one evaluator cohort')
    fields = cohort_fields(rows, ('cell', 'validity', 'perspectivity', 'delta_validity', 'delta_perspectivity'))
    if ('validity' in fields) != ('perspectivity' in fields):
        raise ValueError('Expected both validity and perspectivity')
    y = np.array([r['label'] for r in rows])
    p = np.array([r['success'] for r in rows])
    if y.dtype != bool or p.dtype != bool:
        raise ValueError('Expected boolean outcomes')
    scores = np.array([r['success_score'] for r in rows])
    negatives = np.sort(scores[~y])
    n = int(y.sum())
    m = len(y) - n
    tp, fp = int(sum(y & p)), int(sum(~y & p))
    result = dict(n=len(y), tp=tp, fp=fp, fn=n-tp, tn=m-fp,
                  agree=100*float(np.mean(y == p)), fsr=100*fp/m if m else None,
                  ffr=100*(n-tp)/n if n else None,
                  auroc=float((np.searchsorted(negatives,scores[y],'left') + np.searchsorted(negatives,scores[y],'right')).mean()/(2*m)) if m*n else None)
    if 'perspectivity' in fields:
        result.update(perspectivity=mean(r['perspectivity'] for r in rows),
                      validity=mean(r['validity'] for r in rows),
                      invalid=100*mean(r['validity'] <= 2 for r in rows))
    for field in ('delta_validity', 'delta_perspectivity'):
        if field in fields:
            result[field] = mean(r[field] for r in rows)
    if 'cell' in fields:
        groups = defaultdict(list)
        for r in rows:
            groups[r['cell']].append(r)
        real, pred = (np.array([mean(int(r[k]) for r in g) for g in groups.values()])
                      for k in ('label', 'success'))
        dy = real[:, None] - real
        dp = pred[:, None] - pred
        variable = len(set(real)) > 1 and len(set(pred)) > 1
        result.update(r=float(np.corrcoef(real,pred)[0,1]) if variable else None,
                      tau=float(np.sign(dy*dp).sum()/np.sqrt(np.count_nonzero(dy)*np.count_nonzero(dp))) if variable else None,
                      mmrv=float((abs(dy)*((dp<0)!=(dy<0))).max(axis=1).mean()),
                      mae=float(abs(pred-real).mean()), bias=float((pred-real).mean()))
    return result
