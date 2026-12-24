"""Ordinal video frames with explicit shared episode-clock mapping."""
import bisect
import math
from pathlib import Path

def indices(times):
    if not times or times[0] != 0 or any(not math.isfinite(t) for t in times) or any(a >= b for a,b in zip(times,times[1:])):
        raise ValueError('Expected full monotonic episode clock starting at zero')
    selected = {0, len(times)-1}
    for i in range(math.floor(times[-1]*2)+1):
        t=i/2
        k=bisect.bisect_left(times,t)
        selected.add(min({max(0,k-1),min(len(times)-1,k)},key=lambda j:(abs(times[j]-t),j)))
    return sorted(selected)

def extract(videos, times, output, perspective_size=None, frame_limit=None):
    """Requires three videos aligned ordinal-for-ordinal to the times array.

    frame_limit bounds decoding to the inclusive effective endpoint + 1.
    Caller validates total video lengths before supplying a limit.

    ext1,wrist,ext2 order. Caller must verify provenance of the mapping.
    Writes PNG at the supplied common size for Perspectivity (native if omitted),
    JPEG q95 for judgeability.
    """
    import cv2
    import numpy as np
    if frame_limit is not None and (type(frame_limit) is not int or frame_limit != len(times)):
        raise ValueError('Frame limit must equal evaluated clock length')
    output=Path(output)
    output.mkdir(parents=True, exist_ok=False)
    quality=indices(times)
    perspective=[int(i*len(times)/16) for i in range(16)] if len(times)>16 else list(range(len(times)))
    wanted=set(quality+perspective)
    if len(videos)!=3:
        raise ValueError('Three ordered views required')
    frames=[]
    for view,path in enumerate(videos):
        cap=cv2.VideoCapture(str(path)); found={}; n=0
        try:
            while frame_limit is None or n < frame_limit:
                ok,frame=cap.read()
                if not ok: break
                if n in wanted: found[n]=frame
                n+=1
        finally: cap.release()
        if n != len(times) or set(found)!=wanted:
            raise ValueError('Video/mapping length mismatch')
        frames.append(found)
    p=[]
    for view in range(3):
        paths=[]
        for j,k in enumerate(perspective):
            path=output/f'p{view}_{j:04d}.png'
            frame = frames[view][k]
            if perspective_size is not None and (frame.shape[1], frame.shape[0]) != tuple(perspective_size):
                frame = cv2.resize(frame, tuple(perspective_size), interpolation=cv2.INTER_AREA)
            if not cv2.imwrite(str(path),frame): raise OSError('PNG write failed')
            paths.append(str(path.resolve()))
        p.append(paths)
    q=[]
    for j,k in enumerate(quality):
        strip=np.concatenate([cv2.resize(v[k],(640,384),interpolation=cv2.INTER_AREA) for v in frames],axis=1)
        path=output/f'q_{j:04d}.jpg'
        if not cv2.imwrite(str(path),strip,[cv2.IMWRITE_JPEG_QUALITY,95]): raise OSError('JPEG write failed')
        q.append(str(path.resolve()))
    return dict(perspectivity=p, judgeability=q, times=[times[k] for k in quality], mapping_indices=quality, perspective_indices=perspective, perspective_times=[times[k] for k in perspective])


def smallest_size(videos):
    """Smallest pixel area, then width/height; source dimensions, no upscaling."""
    import cv2
    sizes = []
    for path in videos:
        cap = cv2.VideoCapture(str(path))
        try:
            size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            if not cap.isOpened() or min(size) <= 0:
                raise ValueError(f'Cannot inspect video dimensions: {path}')
            sizes.append(size)
        finally:
            cap.release()
    if not sizes:
        raise ValueError('Generated videos required to establish common resolution')
    return list(min(sizes, key=lambda size: (size[0]*size[1], *size)))


def video_lengths(videos):
    """Inspect container frame counts without decoding beyond the effective end."""
    import cv2
    lengths = []
    for path in videos:
        cap = cv2.VideoCapture(str(path))
        try:
            lengths.append(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0)
        finally:
            cap.release()
    return lengths
def trajectory_window(times, end):
    if end is not None and (type(end) is not int or not 0 <= end < len(times)):
        raise ValueError('Effective endpoint outside source trajectory')
    selected = times if end is None else times[:end+1]
    return selected, sorted({len(times), len(selected)})
