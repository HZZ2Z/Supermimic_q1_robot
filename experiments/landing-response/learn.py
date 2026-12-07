from search import *
import copy

def learn():
    torch.set_num_threads(1);torch.manual_seed(41755)
    sets=[[],[]]
    for f in sorted((OUT/'self-labels').glob('*/*.npz')):
        v=np.load(f)
        sets[int(int(v['seed'])==46006)].append([v[k] for k in ('x','raw','target')])
    assert len(sets[0])==24 and len(sets[1])==4
    train,val=[[torch.as_tensor(np.concatenate(x),dtype=torch.float32) for x in zip(*group)] for group in sets]
    actor,_=load_pole_actor(PARENT,'cpu')
    actor.enable_hip_preview(1.)
    x,raw,target=train
    actor.hip_preview_center.copy_(x.mean(0));actor.hip_preview_scale.copy_(x.std(0).clamp_min(.015))
    def features(x):return ((x-actor.hip_preview_center)/actor.hip_preview_scale).clamp(-6,6)
    x=features(x);xv=features(val[0])
    opt=torch.optim.AdamW(actor.hip_preview_net.parameters(),lr=.001)
    best=float('inf')
    for epoch in range(180):
        for ix in torch.randperm(len(x)).split(256):
            loss=(actor.hip_preview_net(x[ix])-target[ix]).square().mean()
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            loss=float((actor.hip_preview_net(xv)-val[2]).square().mean())
            if loss<best:
                best=loss;weights=copy.deepcopy(actor.hip_preview_net.state_dict());best_epoch=epoch
    actor.hip_preview_net.load_state_dict(weights)
    ck=torch.load(PARENT,weights_only=True,map_location='cpu')
    ck['config']['hip_preview_gain']=1.
    ck['identity'].update(parent=str(PARENT),parent_sha256=digest(PARENT),hip_preview_gain=1.,label_source='self_rollouts_lowpass')
    ck['actor']=actor.state_dict();atomic_save(ck,OUT/'learned.pt')
    atomic_json(OUT/'learned.json',dict(train=len(x),validation=len(xv),best_epoch=best_epoch,
                validation_rmse=best**.5,original_rmse=float((val[1]-val[2]).square().mean().sqrt())))
    print(read(OUT/'learned.json'))


if __name__=='__main__':learn()
