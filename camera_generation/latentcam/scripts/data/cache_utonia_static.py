"""이 코드가 답하는 질문: 사전학습 point encoder (Utonia, PTv3) 가 본 우리 장면 정적 점 (scene_points4d static, FPS 순) 의 점별 특징은?

R1038 (사용자 11-18 "point encoder … Utonia" · "권장대로" — pc4d 가 depth 영상보다 밀리면 정적 점 토큰에 사전학습 특징을 더한 판).
- 입력: `<corpus>/dynpose/<v>/da3/scene_points4d.npz` 의 static (FPS 순 4096) 중 valid 전부 → ÷ S (CineSync camera.npz, 장면 크기) → Utonia (color·normal = 0, flash 없음).
- 출력: 점별 특징 (모든 계층 upcast concat, utonia = 1386-d) 의 **앞 --keep 점** (학습 pc_static_n 이하) 을 fp16 으로
  `<out>/feat.npy` (V, keep, D) memmap 한 파일 + `<out>/keys.json` (scene_key → 행) — 영상당 파일을 만들지 않는다 (파일 수 한도).
- 행 i 는 scene_points4d static[i] 와 같은 점. invalid 행은 0. 조각 (--shard/--nshard) 은 `<out>/part_<k>.npy`·`keys_<k>.json` 로 쓰고 --merge 로 합친다.
env latentcam (spconv · torch_scatter). 사용: python cache_utonia_static.py --shard k --nshard n --gpu G ; python cache_utonia_static.py --merge --nshard n"""
import argparse, json, os, sys, time
import numpy as np

C6 = "/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v6_full"; CS = "/data1/cympyc1785/data/CineSync/_v1/v6"   # [12-02] v1 store
UT = "/data1/cympyc1785/pipeline/utonia"


def scene_keys(root, lists):
    ks = set()
    for f in lists:
        for l in open(os.path.join(root, f)):
            l = l.strip()
            if l:
                ks.add(l.rsplit("/", 1)[0])
    return sorted(ks)   # "dynpose/<v>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=C6); ap.add_argument("--out", default=f"{C6}/utonia_static")
    ap.add_argument("--lists", default="seg_list_dynpose_train_v6.txt,seg_list_dynpose_test_v6.txt,seg_list_dynpose_test.txt")
    ap.add_argument("--model", default="utonia"); ap.add_argument("--scale", type=float, default=1.0); ap.add_argument("--keep", type=int, default=512)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1); ap.add_argument("--gpu", default=None)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.merge:
        keys, parts = {}, []
        for k in range(a.nshard):
            kk = json.load(open(f"{a.out}/keys_{k}.json")); p = np.load(f"{a.out}/part_{k}.npy", mmap_mode="r")
            for s, i in kk.items():
                keys[s] = (k, i)
            parts.append(p)
        order = sorted(keys); D = parts[0].shape[-1]
        tmp = f"{a.out}/feat.npy.tmp.{os.getpid()}"
        mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(len(order), a.keep, D))
        for r, s in enumerate(order):
            k, i = keys[s]; mm[r] = parts[k][i]
        mm.flush(); del mm; os.replace(tmp, f"{a.out}/feat.npy")
        json.dump({s: r for r, s in enumerate(order)}, open(f"{a.out}/keys.json", "w"))
        json.dump(dict(model=a.model, scale=a.scale, keep=a.keep, dim=int(D), n=len(order), src="scene_points4d.npz static ÷ S (CineSync camera.npz)"), open(f"{a.out}/meta.json", "w"), indent=1)
        print(f"merged {len(order)} → {a.out}/feat.npy ({len(order)}, {a.keep}, {D})"); return
    if a.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    import torch
    sys.path.insert(0, UT); import utonia
    model = utonia.load(f"{UT}/ckpt/{a.model}.pth", custom_config=dict(enc_patch_size=[1024] * 5, enable_flash=False)).cuda().eval()
    tf = utonia.transform.default(scale=a.scale)
    ks = scene_keys(a.root, a.lists.split(","))[a.shard::a.nshard]
    if a.limit:
        ks = ks[:a.limit]
    D = None; out = None; keys = {}; t0 = time.time()
    for n, sk in enumerate(ks):
        v = sk.split("/", 1)[1]
        z = np.load(f"{a.root}/{sk}/da3/scene_points4d.npz"); val = z["static_valid"].astype(bool)
        cf = f"{CS}/{v}/camera.npz"
        if not os.path.isfile(cf):   # TRUMANS (val 목록) 은 CineSync trumans/ 에 있다
            cf = f"{os.path.dirname(CS)}/trumans/{v}/camera.npz"
        S = float(np.load(cf)["S"])
        P = z["static"].astype(np.float32)[val] / S
        f = None
        if len(P) >= 8:
            pt = utonia.data.collate_fn([tf(dict(coord=P.copy(), color=np.zeros_like(P), normal=np.zeros_like(P)))])
            for k in pt:
                if isinstance(pt[k], torch.Tensor):
                    pt[k] = pt[k].cuda(non_blocking=True)
            with torch.inference_mode():
                o = model(pt)
                while "pooling_parent" in o.keys():
                    par = o.pop("pooling_parent"); inv = o.pop("pooling_inverse"); par.feat = torch.cat([par.feat, o.feat[inv]], -1); o = par
                f = o.feat[o.inverse].float().cpu().numpy()
        if D is None:
            D = f.shape[1] if f is not None else 1386
            out = np.lib.format.open_memmap(f"{a.out}/part_{a.shard}.npy.tmp", mode="w+", dtype=np.float16, shape=(len(ks), a.keep, D))
        row = np.zeros((a.keep, D), np.float16)
        if f is not None:
            idx = np.nonzero(val)[0]; m = idx < a.keep
            row[idx[m]] = f[m].astype(np.float16)
        out[n] = row; keys[sk] = n
        if n == 0 or (n + 1) % 200 == 0:
            print(f"[utonia s{a.shard}] {n + 1}/{len(ks)} {(time.time() - t0) / (n + 1):.2f}s/scene pts {len(P)} D {D}", flush=True)
    out.flush(); del out
    os.replace(f"{a.out}/part_{a.shard}.npy.tmp", f"{a.out}/part_{a.shard}.npy")
    json.dump(keys, open(f"{a.out}/keys_{a.shard}.json", "w"))
    print(f"=== R1038 utonia shard {a.shard} DONE {len(ks)} in {time.time() - t0:.0f}s ===", flush=True)


if __name__ == "__main__":
    main()
