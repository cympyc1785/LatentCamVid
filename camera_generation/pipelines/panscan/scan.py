import numpy as np, json, os, sys, random
from multiprocessing import Pool
D='/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v6_full'
O='/data1/cympyc1785/LatentCamVid/camera_generation/dataset'
lists={'train':'seg_list_dynpose_train_v6.txt','test':'seg_list_dynpose_test_v6.txt','tru':'seg_list_dynpose_test_truall.txt'}
def up_for(v):
    roots=['out_trumans'] if v.startswith('tru_') else ['out_dynpose_v5nd','out_dynpose_v5']
    ups={}
    for r in roots:
        p=f'{O}/{r}/{v}/scene_graph.json'
        if os.path.exists(p):
            g=json.load(open(p)); ups[r]=(np.array(g['gravity']['up_world'],float),g['gravity'].get('method'))
    return ups
def angles(E,u):
    u=u/np.linalg.norm(u)
    R=np.linalg.inv(E.astype(np.float64))[:, :3,:3]  # c2w
    x,y,f=R[:,:,0],R[:,:,1],R[:,:,2]
    pitch=np.degrees(np.arcsin(np.clip(f@u,-1,1)))
    a=f[0]-(f[0]@u)*u
    if np.linalg.norm(a)<1e-6: a=np.array([1.,0,0])-u[0]*u
    e1=a/np.linalg.norm(a); e2=np.cross(e1,u)
    yaw=np.degrees(np.unwrap(np.arctan2(f@e2,f@e1)))
    roll=np.degrees(np.arctan2(x@u,-(y@u)))
    roll=np.degrees(np.unwrap(np.radians(roll)))
    return yaw,pitch,roll
def work(item):
    v,ks=item
    try:
        ups=up_for(v)
        if not ups: return [('noup',v,k) for k,_ in ks]
        src,(u,meth)=next(iter(ups.items()))
        alt=None
        if len(ups)>1:
            u2=list(ups.values())[1][0]; alt=float(np.degrees(np.arccos(np.clip(u@u2/np.linalg.norm(u)/np.linalg.norm(u2),-1,1))))
        t=np.load(f'{D}/dynpose/{v}/da3/target_poses.npz')
        keys=list(t['keys']); E=t['extrinsics']; vid=t['variant_id']
        out=[]
        for k,split in ks:
            i=keys.index(k)
            preset=str(vid[i]).split('__')[1]
            yaw,pitch,roll=angles(E[i],u)
            out.append(dict(v=v,k=k,split=split,preset=preset,meth=meth,src=src,alt=alt,
              p0=pitch[0],dyaw=yaw[-1]-yaw[0],dpitch=pitch[-1]-pitch[0],droll=roll[-1]-roll[0],
              myaw=np.abs(yaw-yaw[0]).max(),mpitch=np.abs(pitch-pitch[0]).max(),mroll=np.abs(roll-roll[0]).max(),
              pmax=np.abs(pitch).max()))
        return out
    except Exception as e:
        return [('err',v,repr(e))]
if __name__=='__main__':
    by={}
    for s,f in lists.items():
        for line in open(f'{D}/{f}'):
            line=line.strip()
            if not line: continue
            _,v,k=line.split('/')
            by.setdefault(v,[]).append((k,s))
    items=list(by.items())
    rows=[];bad=[]
    with Pool(24) as p:
        for r in p.imap_unordered(work,items,chunksize=8):
            for x in r:
                (rows if isinstance(x,dict) else bad).append(x)
    import pickle; pickle.dump((rows,bad),open('/data1/cympyc1785/LatentCamVid/tmp/panscan/rows.pkl','wb'))
    print(len(rows),len(bad),bad[:5])
