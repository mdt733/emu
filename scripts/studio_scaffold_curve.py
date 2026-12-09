"""Read-only, recent completed classroom lives; never invent unsampled heights."""
import json
from functools import lru_cache


def curve_from_windows(windows):
    if not windows:
        return None
    last=windows[-1]
    profile=last.get('uphill_profile')
    if profile not in ('scaffold-adaptive','scaffold-transfer','scaffold-control','scaffold-train'):
        return None
    heights=last.get('uphill_practice_heights_m',[])
    if len(heights)!=6:
        return None
    rows=[dict(height_mm=round(h*1000),unsupported=[0,0],supported=[0,0],
               doses={}) for h in heights]
    used=[]
    for raw in reversed(windows):
        if (raw.get('policy_epoch')!=last.get('policy_epoch') or
            raw.get('uphill_practice_heights_m')!=heights or
            raw.get('uphill_profile')!=profile or
            (used and raw.get('end_step')!=used[-1].get('start_step'))):
            break
        used.append(raw)
        if len(used)>=8:break
    for raw in used:
        cells=raw.get('cells',{})
        for i,row in enumerate(rows):
            if profile=='scaffold-control':
                cell=cells.get(f'practice_uphill/mission/{i}',{})
                row['unsupported'][0]+=cell.get('attempts',0)
                row['unsupported'][1]+=cell.get('passes',0)
            elif profile in ('scaffold-adaptive','scaffold-transfer'):
                prefix=f'scaffold_dose/{i}/'
                for key,cell in cells.items():
                    if not key.startswith(prefix) or not key.endswith('/mission'):continue
                    dose=int(key.split('/')[2])%25
                    tag='unsupported' if dose==0 else 'supported'
                    n,k=cell['attempts'],cell['passes']
                    row[tag][0]+=n;row[tag][1]+=k
                    pair=row['doses'].setdefault(str(dose),[0,0])
                    pair[0]+=n;pair[1]+=k
    for row in rows:
        # Supported line pools actual nonzero birth doses; preview most common.
        nonzero=[(v[0],int(k)) for k,v in row['doses'].items() if int(k)>0]
        d=max(nonzero)[1] if nonzero else 24
        row['preview_up']=d//5/4
        row['preview_forward']=d%5/4
    return dict(start_step=used[-1]['start_step'],end_step=last['end_step'],
                policy_epoch=last.get('policy_epoch'),points=rows,windows=len(used))


def read_curve(path):
    try:
        stat=path.stat()
        return _read_curve(path,stat.st_mtime_ns,stat.st_size)
    except OSError:return None


@lru_cache(maxsize=32)
def _read_curve(path,mtime,size):
    try:
        with path.open('rb') as stream:
            stream.seek(0,2);start=max(0,stream.tell()-2097152)
            stream.seek(start)
            if start:stream.readline()
            data=stream.read()
        windows=[]
        for line in data.splitlines(keepends=True):
            if not line.endswith(b'\n'):continue
            try:windows.append(json.loads(line))
            except (ValueError,UnicodeError):continue
        return curve_from_windows(windows)
    except (OSError,ValueError,KeyError,TypeError,IndexError):
        return None
