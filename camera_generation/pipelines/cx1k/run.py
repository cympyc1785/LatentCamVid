"""(cx1k, R1083) 이 코드가 답하는 질문: CamxTime 1k (R997 labels_final 997 카메라 · 694 unit) 를 ReCam x2100 (rcx2) 과 같은 r998 규약 코퍼스로 만들어
multi-seed SOTA 비교 (ms5 --set cxk · mspost --set cxk) 에 태우려면?
사용자 11-20 "camxtime도 1k 카메라 구축 끝나면 multi-seed sota compare 돌리고".
입력 (읽기만): /data1/cympyc1785/data/r997_camxtime_full (graph · eval · gt · label/labels_final.tsv) + tmp/r1083 (R982 규칙 VLM 문장 · subject 지칭구, unit 단위)
출력 루트 OUT (r998 --out 과 같은 배치):
  select.json (r998 scenes() 형식, pool P2 · n_old 0) · work/subject.json · eval/metadata.csv
  graph/<v>/ (scene_graph.json · geocalib_gravity.json 복사) · eval/eval_data/{recon_and_seg,seg_instances}/<v> (r997 원본 폴더 링크 — rcx2 와 같은 방식)
  gt/<v>.npz (src_c2w · tgt_c2w (k 배) · keys · K) · corpus/ (pose · target_poses · track·box (+_oc · _oc_relab) · prompts*.json · avg_scale · images_4 · meta · seg 목록)
이름: unit SceneNNN_tK → 영상 cxkNNNtK ('_' 금지 규약), key = unit 안 0.. (labels_final 순서). key ↔ path eNNN 은 prompts 의 camxtime 필드.
GT 경로 = r997 stage_label 과 같다: idx_t = rint(t·e/48), cams[idx] 위치 × k (k = DA3 source 궤적 최소제곱, labels_final k 열과 대조).
preset = CamxTime 라벨을 v6 이름으로 (crane_X 가 orbit·dolly 와 섞인 것 → pedestal_X 판, 순서 = v6 표기). v6 에 없는 조합은 CamxTime 이름 그대로 (preset_cx 에 원 라벨).
aim = group (oc → look_at · free → free). 문장 = tmp/r1083/captions.tsv text 를 prompts.json · prompts_v2(_relab).json · prompts_vlm(_relab).json 모두에 (VLM 한 판).
사용: python run.py --stage build [--limit N]   (CPU)"""
import argparse, csv, json, os, shutil, sys, time
import numpy as np
R = "/data1/cympyc1785/LatentCamVid"; DS = f"{R}/camera_generation/dataset"
X = "/data1/cympyc1785/data/r997_camxtime_full"; CAP = f"{R}/tmp/r1083/captions.tsv"; SUBJ = f"{R}/tmp/r1083/subject.json"
NF = 49; T0 = 0
PRESET_V6 = {   # CamxTime 라벨 → v6 PRESETS 이름 (같은 동작, 표기만). 목록에 없는 라벨은 그대로.
    "orbit_left_crane_down": "orbit_left_pedestal_down", "orbit_left_crane_up": "orbit_left_pedestal_up",
    "orbit_right_crane_down": "orbit_right_pedestal_down", "orbit_right_crane_up": "orbit_right_pedestal_up",
    "dolly_in_pedestal_down": "pedestal_down_dolly_in", "dolly_in_pedestal_up": "pedestal_up_dolly_in",
    "dolly_out_pedestal_down": "pedestal_down_dolly_out", "dolly_out_pedestal_up": "pedestal_up_dolly_out"}
a = None


def log(m):
    m = time.strftime("[%m-%d %H:%M] ") + m; print(m, flush=True)
    os.makedirs(f"{a.out}/work", exist_ok=True); open(f"{a.out}/work/run.out", "a").write(m + "\n")


def vname(u):
    s, t = u.rsplit("_t", 1); return f"cxk{int(s[len('Scene'):]):03d}t{int(t)}"


def stage_build():
    import imageio.v3 as iio
    from PIL import Image
    sys.path.insert(0, DS); sys.path.insert(0, f"{DS}/fit/bank"); import export_target_track as XT
    from lbm.presets import PRESETS
    O = a.out; COR = f"{O}/corpus"
    rows = list(csv.DictReader(open(CAP), delimiter="\t")); subj = json.load(open(SUBJ))
    units = list(dict.fromkeys(r["unit"] for r in rows))[: a.limit or None]
    for d in (f"{COR}/dynpose", f"{O}/graph", f"{O}/gt", f"{O}/eval/eval_data/recon_and_seg", f"{O}/eval/eval_data/seg_instances", f"{O}/work"):
        os.makedirs(d, exist_ok=True)
    sel, segs, meta, oov, kdev = [], [], [], 0, []
    for u in units:
        v = vname(u); mine = [r for r in rows if r["unit"] == u]
        gs = f"{X}/graph/{u}"; os.makedirs(f"{O}/graph/{v}", exist_ok=True)
        for fn in ("scene_graph.json", "geocalib_gravity.json", "instance_desc.json"):
            if os.path.isfile(f"{gs}/{fn}"):
                shutil.copyfile(f"{gs}/{fn}", f"{O}/graph/{v}/{fn}")
        for sub in ("recon_and_seg", "seg_instances"):
            dst = f"{O}/eval/eval_data/{sub}/{v}"
            if not os.path.lexists(dst):
                os.symlink(f"{X}/eval/eval_data/{sub}/{u}", dst)
        g = json.load(open(f"{gs}/scene_graph.json")); S = float(g["scale"]["S"])
        C = np.asarray(g["cameras"]["cam_c2w_world"], float); assert np.allclose(C[0], np.eye(4), atol=1e-5), u
        G0 = np.load(f"{X}/gt/{u}.npz")["cams"]; Pg = G0[T0:T0 + NF, :3, 3]; Pd = C[:, :3, 3]
        k = float((Pd * Pg).sum() / max((Pg * Pg).sum(), 1e-12)); kdev.append(max(abs(k - float(r["k"])) for r in mine))
        node = [n for n in g["nodes"] if n["id"].startswith("dyn")][0]; Twg = np.asarray(g["frames"]["T_wg"])
        tr = np.asarray(XT.node_track_world(node, Twg, NF), np.float32); bx = np.asarray(XT.node_box_axes_world(node, Twg, NF), np.float32)
        K = np.asarray(g["cameras"]["K"], float)[0].copy(); K[:2] *= 0.5                              # 1280x720 → 640x360 (R651·cxsota)
        d = f"{COR}/dynpose/{v}/da3"; img = f"{COR}/dynpose/{v}/images_4"; os.makedirs(d, exist_ok=True); os.makedirs(img, exist_ok=True)
        if len(os.listdir(img)) != NF:
            fr = iio.imread(f"{X}/eval/eval_data/recon_and_seg/{u}/video.mp4", plugin="FFMPEG"); assert len(fr) == NF, (u, len(fr))
            for i, f in enumerate(fr):
                iio.imwrite(f"{img}/{i:05d}.png", np.asarray(Image.fromarray(f).resize((640, 360), Image.BICUBIC)))
        np.savez(f"{d}/pose.npz", extrinsics=np.linalg.inv(C)[:, :3, :4].astype(np.float32), intrinsics=np.repeat(K[None], NF, 0).astype(np.float32))
        keys, tg, Pm = [], [], {}
        for i, r in enumerate(mine):
            key = str(i); keys.append(key); e = int(r["path"][1:])
            idx = np.rint(np.arange(NF) * e / (NF - 1)).astype(int); Pt = G0[idx].copy(); Pt[:, :3, 3] *= k; tg.append(Pt)
            oc = r["group"] == "oc"; pv = PRESET_V6.get(r["preset"], r["preset"]); oov += pv not in PRESETS
            t = r["text"]
            Pm[key] = {"frame_idx": [0, NF], "prompt_camera_with_scene_video": {"concise": t}, "variant_id": f"{node['id']}__{pv}__cx{r['path']}",
                       "preset": pv, "preset_raw": pv, "preset_cx": r["preset"], "aim": "look_at" if oc else "free", "anchor_label": node.get("label") or "person",
                       "caption_fields": {"target": node.get("label") or "person", "target_text": subj.get(u, "") if oc else "", "motion": t[0].lower() + t[1:].rstrip(".") if t else ""},
                       "camxtime": {"unit": u, "scene": r["scene"], "traj": r["traj"], "path": r["path"], "group": r["group"], "k": k, "S": S},
                       "caption_source": f"r982 VLM (Qwen/Qwen3-VL-30B-A3B-Instruct) combo={r['combo']} (tmp/r1083)",
                       "source": f"CamxTime_full {u} camera path {r['path']} (R997 labels_final · R1083 VLM text)"}
            segs.append(f"dynpose/{v}/{key}")
        tg = np.stack(tg); V = len(keys); la = np.array([Pm[kk]["aim"] == "look_at" for kk in keys])
        np.savez(f"{d}/target_poses.npz", extrinsics=np.linalg.inv(tg).astype(np.float32), intrinsics=np.repeat(K[None, None], V, 0).repeat(NF, 1).astype(np.float32),
                 keys=np.array(keys), variant_id=np.array([Pm[kk]["variant_id"] for kk in keys]))
        src = G0[T0:T0 + NF].copy(); src[:, :3, 3] *= k
        np.savez(f"{O}/gt/{v}.npz", src_c2w=src, tgt_c2w=tg, keys=np.array(keys), K=K)
        for fn, val in (("target_track.npz", np.ones(V, bool)), ("target_track_oc.npz", la), ("target_track_oc_relab.npz", la)):
            np.savez(f"{d}/{fn}", track_world=np.repeat(tr[None], V, 0), valid=val, keys=np.array(keys), anchor_id=np.array([node["id"]] * V))
        for fn, val in (("subject_box.npz", np.ones(V, bool)), ("subject_box_oc.npz", la), ("subject_box_oc_relab.npz", la)):
            np.savez(f"{d}/{fn}", axes_world=np.repeat(bx[None], V, 0), valid=val, keys=np.array(keys), anchor_id=np.array([node["id"]] * V))
        for fn in ("prompts.json", "prompts_v2.json", "prompts_v2_relab.json", "prompts_vlm.json", "prompts_vlm_relab.json"):
            json.dump(Pm, open(f"{d}/{fn}", "w"), ensure_ascii=False, indent=1)
        for sub in ("avg_scale_context_first_cam", "avg_scale"):
            os.makedirs(f"{d}/{sub}", exist_ok=True)
            for kk in keys:
                json.dump(S, open(f"{d}/{sub}/{kk}.json", "w"))
        meta.append([f"dynpose/{v}", 360, 640, NF])
        sel.append(dict(scene_id=u, scene=v, pool="P2", src=u, tgts=[r["path"] for r in mine], sel_label=[Pm[kk]["preset"] for kk in keys], n_old=0))
    with open(f"{COR}/meta_dynpose.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["chunk", "height", "width", "num_images"]); w.writerows(meta)
    for side in ("train", "test"):
        open(f"{COR}/seg_list_dynpose_{side}.txt", "w").write("\n".join(segs) + "\n")
    open(f"{COR}/seg_list_dynpose_test_new.txt", "w").write("\n".join(segs) + "\n")
    json.dump(sel, open(f"{O}/select.json", "w"), indent=0)
    json.dump({vname(u): subj.get(u, "") for u in units}, open(f"{O}/work/subject.json", "w"), indent=1, ensure_ascii=False)
    open(f"{O}/eval/metadata.csv", "w").write("video,dynamic\n" + "".join(f"{s['scene']},person\n" for s in sel))
    open(f"{O}/work/videos.txt", "w").write("\n".join(s["scene"] for s in sel) + "\n")
    log(f"build 영상 {len(sel)} · 세그 {len(segs)} · v6 밖 preset {oov} · k 재계산 최대 차 {max(kdev):.2e}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True); ap.add_argument("--out", default="/data1/cympyc1785/data/cx1k_first49")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    for st in a.stage.split(","):
        globals()[f"stage_{st}"]()
