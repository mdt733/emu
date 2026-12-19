import numpy as np
import pytest
from emu.scaffold_transfer import audit_reset_geometry, variant_geometry


def fixture():
    ids=np.r_[np.arange(-1,6),np.full(27,6)]
    v=np.r_[np.full(7,-1),np.arange(27)]
    d,y,yaw=variant_geometry(np,v)
    q=np.zeros((len(ids),13),dtype=np.float32)
    q[:,0]=1-d;q[:,1]=.5+y
    q[:,3]=np.cos(np.deg2rad(yaw)/2);q[:,6]=np.sin(np.deg2rad(yaw)/2)
    q[0,:2]=0. # ordinary reset not audited for uphill pose
    return ids,v,q


def test_all_variants_and_fixed_reference():
    assert audit_reset_geometry(*fixture())==list(range(27))


@pytest.mark.parametrize('row,col,delta',[(1,0,.04),(2,1,.08),(9,0,.04),(10,1,.08),(11,6,.1)])
def test_pose_corruption(row,col,delta):
    ids,v,q=fixture();q[row,col]+=delta
    with pytest.raises(ValueError):audit_reset_geometry(ids,v,q)


def test_wrong_variant():
    ids,v,q=fixture();v[1]=1
    with pytest.raises(ValueError):audit_reset_geometry(ids,v,q)


def test_no_variation():
    ids,v,q=fixture();v[7:]=0;q[7:]=q[7]
    with pytest.raises(ValueError,match='Missing nominal or varied'):audit_reset_geometry(ids,v,q)
