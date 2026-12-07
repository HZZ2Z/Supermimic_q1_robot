import sys
from screen import DEV, OUT, np
from search import PRIOR, read, posture_rank
from gait import posture_measures

def score(d):
    rows=read(d/'rows.json')
    m=read(d/'metrics.json')
    proto=read(PRIOR/'posture-protocol.json')
    historical=bool(posture_rank(rows,[],proto['baseline'],proto['guard'])[0])
    form=all(m[k].get('torso_deg',100)<=3 and m[k].get('arms_deg',100)<=5 and m[k].get('legs_deg',100)<=5 for k in DEV[:2])
    v=posture_measures(rows)
    return dict(name=d.parent.name+'/'+d.name,steps=[rows[k]['steps'] for k in DEV],
                historical=historical,form=form,legs=[round(m[k].get('legs_deg',100),2) for k in DEV],
                pelvis=np.round(v['pelvis_spans'],2).tolist(),slip=round(v['slip_mean'],4),
                fraction=round(v['slip_fraction'],4))

if __name__=='__main__':
    for run in sys.argv[1:]:
        for p in sorted((OUT/run).glob('eval-*/metrics.json')):
            print(score(p.parent))
