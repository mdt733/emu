"""Read-only chart data, no training, no device imports."""
from scripts.studio_scaffold_curve import curve_from_windows,read_curve
import json

def window(a,b,epoch=0,profile='scaffold-adaptive'):
    return dict(start_step=a,end_step=b,policy_epoch=epoch,uphill_profile=profile,
        uphill_practice_heights_m=[.028,.030,.032,.034,.038,.048],
        cells={'scaffold_dose/0/0/mission':{'attempts':4,'passes':1},
               'scaffold_dose/0/25/mission':{'attempts':3,'passes':2},
               'scaffold_dose/0/19/mission':{'attempts':5,'passes':4},
               'scaffold_dose/0/24/mission':{'attempts':2,'passes':1},
               'practice_uphill/mission/0':{'attempts':14,'passes':8}})

def test_doses_separate_and_empty_heights_unknown():
    c=curve_from_windows([window(0,1),window(1,2)])
    p=c['points'][0]
    assert p['unsupported']==[14,6] and p['supported']==[14,10]
    assert p['preview_up']==.75 and p['preview_forward']==1.
    assert c['points'][1]['unsupported']==c['points'][1]['supported']==[0,0]

def test_never_mix_rollback_epochs_or_gaps():
    for w in ([window(0,1),window(1,2,1)],[window(0,1),window(2,3)]):
        assert curve_from_windows(w)['windows']==1

def test_torn_tail_and_control(tmp_path):
    path=tmp_path/'segment.jsonl'
    w=window(0,1,profile='scaffold-control')
    path.write_text(json.dumps(w)+'\n{"incomplete":')
    c=read_curve(path)
    assert c['points'][0]['unsupported']==[14,8]
    assert c['points'][0]['supported']==[0,0]
