"""Pair the selected parent touchdowns with the same landing in the locked policy."""
from diagnose import *


def main():
    torch.set_num_threads(1)
    lock=json.loads((OUT/'lock.json').read_text())
    assert digest(OUT/'candidate.pt')==lock['sha256']
    robot,_,cases,_=load_course_bundle(COURSE_ROOT/'pole_task/config.json',OUT/'refs',cache_dir=OUT/'cache')
    events=json.loads((OUT/'events.json').read_text())
    result={}
    for base in events:
        case=base['case']
        with np.load(OUT/'five'/f'{case}.npz') as t:
            actions,states=t['actions'],t['state']
        env=Recorded(cases[case],OUT/f'locked-{case}.xml',robot)
        env.log=[];env.reset(0)
        for i,a in enumerate(actions):
            nxt,_=env.step(a)
            np.testing.assert_array_equal(nxt,states[i+1])
        raw=np.asarray(env.log)
        hp=high(raw[:,2:4]);force=raw[:,:2]
        detected=landings(force)
        parent=np.load(OUT/f'{case}-aligned.npz')
        php=np.c_[parent['head_hp'],parent['shoulder_hp']]
        seen=set()
        pairs=[]
        for e in base['records']:
            pi=int(round(e['t_land']/.002))
            same=0 if e['foot']=='L' else 1
            ci,side=min((p for p in detected if p[1]==same),key=lambda p:abs(p[0]-pi))
            assert abs(ci-pi)<75 and ci not in seen
            seen.add(ci)
            def rms(z,i):
                return np.sqrt(np.mean(z[i-40:i+141]**2,axis=0)).tolist()
            pairs.append(dict(parent_land=e['t_land'],candidate_land=ci*.002,shift_ms=(ci-pi)*2,
                              parent_rms=rms(php,pi),candidate_rms=rms(hp,ci),
                              parent_peak_N=float(parent['substep'][pi:pi+40,same].max()),
                              candidate_peak_N=float(force[ci:ci+40,same].max())))
        np.savez_compressed(OUT/f'{case}-candidate-aligned.npz',signals=raw,highpass=hp,touchdown=detected)
        result[case]=pairs
    atomic_json(OUT/'paired-landings.json',result)
    for c,rows in result.items():
        print(c,[(round(r['parent_rms'][0],2),round(r['candidate_rms'][0],2)) for r in rows])


if __name__=='__main__':main()
