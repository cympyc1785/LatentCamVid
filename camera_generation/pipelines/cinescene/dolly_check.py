"""CineScene x600 의 dolly_in 과 dolly_in_look_at 이 섞였나? — 칸별 회전·subject 각·화면 속 사람 위치를 수치로 갈라 본다 (사용자 11-13).

라벨 규칙 (R665 pivot_axes, r651src/r651/run.py:385): forward 가 있고 spec(e)["centered_frac"] >= 0.9 → centered → dolly_in_look_at.
centered_frac (r661src/r661/run.py:64-67) = track 점이 |x|<=0.25·W, |y|<=0.25·H 인 프레임 비율. x600 근사 라벨의 track = 장면 7 대 광축 수렴점 pivot (고정).
사람 위치는 x600 에 SAM3/graph 가 없어서 (recon dynamic_mask 는 전부 0) target 영상 13 프레임 (0,4,..,48) 에서 CPU torchvision
Faster R-CNN (COCO person) 박스 중심으로 잰다. 칸 번호 = results/20261113_cinescene_preset_check/index.tsv.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import collections, csv, json, sys, importlib.util
from multiprocessing import Pool
import numpy as np, cv2

RES = "/data1/cympyc1785/LatentCamVid/results/20261113_cinescene_preset_check"
FR = list(range(0, 49, 4))
VW, VH = 672, 384; FX = 24.0 / 23.76 * VW   # 영상 실제 해상도 기준 (24 mm, 센서 23.76 mm 가정 = R651)
_det = None


def detect(path):
    global _det
    import torch, torchvision
    torch.set_num_threads(4)
    if _det is None:
        _det = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None)
        _det.load_state_dict(torch.load(os.path.expanduser("~/.cache/torch/hub/checkpoints/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth"), map_location="cpu"))
        _det.eval()
    c = cv2.VideoCapture(path); out = []; t = 0
    while t <= FR[-1]:
        ok, f = c.read()
        if not ok: break
        if t in FR:
            x = torch.from_numpy(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255
            with torch.no_grad():
                r = _det([x])[0]
            k = (r["labels"] == 1) & (r["scores"] >= 0.6)
            if k.any():
                b = r["boxes"][k]; s = r["scores"][k]; ar = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
                i = int(torch.argmax(ar * s)); bb = b[i].tolist()
                out.append((t, (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2, bb[3] - bb[1]))
            else:
                out.append((t, None, None, None))
        t += 1
    return out


def ang_px(u, v):
    return float(np.degrees(np.arctan(np.hypot((u - VW / 2) / FX, (v - VH / 2) / FX))))


def work(row):
    det = detect(row["tgt_video"])
    ok = [d for d in det if d[1] is not None]
    r = dict(n_det=len(ok))
    if ok:
        f, l = ok[0], ok[-1]
        r.update(p_u0=round(f[1] / VW - .5, 3), p_v0=round(f[2] / VH - .5, 3), p_u1=round(l[1] / VW - .5, 3), p_v1=round(l[2] / VH - .5, 3),
                 p_ang0=round(ang_px(f[1], f[2]), 1), p_ang1=round(ang_px(l[1], l[2]), 1),
                 p_angmax=round(max(ang_px(d[1], d[2]) for d in ok), 1),
                 p_cfrac=round(np.mean([abs(d[1] - VW / 2) <= .25 * VW and abs(d[2] - VH / 2) <= .25 * VH for d in ok]), 2),
                 p_h_ratio=round(l[3] / max(f[3], 1e-6), 2), p_t0=f[0], p_t1=l[0])
    return row["cell"], r


def geom(rows):
    sys.path.insert(0, "/data1/cympyc1785/LatentCamVid/camera_generation/pipelines/cinescene")
    sp = importlib.util.spec_from_file_location("csrun", "/data1/cympyc1785/LatentCamVid/camera_generation/pipelines/cinescene/run.py"); CS = importlib.util.module_from_spec(sp)
    src = open(sp.origin).read().split('\nif __name__ == "__main__":')[0]; exec(compile(src, sp.origin, "exec"), CS.__dict__)
    M661 = CS._lab_tools(); cS = json.load(open(f"{CS.T}/approx.json"))["cS"]; MSD, RX = CS.MSD, CS.RX
    up = np.array([0, 0, 1.0]); out = {}
    for row in rows:
        sid = row["scene_id"]; names, C = MSD.cams(MSD.cam_dir({"scene_id": sid})); C = {n: C[n][:49] for n in names}
        src = [n for n in names if n.startswith(row["src_cam"])][0]; tg = [n for n in names if n.startswith(row["tgt_cam"])][0]
        c = C[tg]; pv = RX.ST.pivot(list(C.values()))
        f = c[:, :3, 2]; p = c[:, :3, 3]
        Rw = c[-1, :3, :3] @ c[0, :3, :3].T; rot = float(np.degrees(np.arccos(np.clip((np.trace(Rw) - 1) / 2, -1, 1))))
        yaw = np.degrees(np.unwrap(np.arctan2(f[:, 1], f[:, 0]))); pit = np.degrees(np.arcsin(np.clip(f @ up, -1, 1)))
        dv = pv[None] - p; dv /= np.linalg.norm(dv, axis=1, keepdims=True)
        a = np.degrees(np.arccos(np.clip((f * dv).sum(1), -1, 1)))
        # 라벨러와 같은 e (src frame0 기준 상대 좌표, K 는 R651 640x360 규약)
        inv0 = np.linalg.inv(C[src][0]); q = (inv0 @ np.r_[pv, 1])[:3]; cc = inv0[None] @ c
        fx = 24.0 / 23.76 * 640; K = np.array([[fx, 0, 320], [0, fx, 180], [0, 0, 1.0]])
        e = dict(c2w=cc, K=K, track=np.repeat(q[None], 49, 0), S=cS * float(np.linalg.norm(q)))
        ax, dbg = MSD.pivot_axes(e, M661); s = M661.spec(e)
        # pivot 의 화면 위치 → 박스 비율 (1 = centered 박스 경계)
        br = []
        for t in range(49):
            x = (np.linalg.inv(cc[t]) @ np.r_[q, 1])[:3]
            br.append(max(abs(K[0, 0] * x[0] / x[2]) / (0.5 * K[0, 2]), abs(K[1, 1] * x[1] / x[2]) / (0.5 * K[1, 2])) if x[2] > 0 else 9.9)
        out[row["cell"]] = dict(rot=round(rot, 1), dyaw=round(float(yaw[-1] - yaw[0]), 1), dpitch=round(float(pit[-1] - pit[0]), 1),
                                piv_ang0=round(float(a[0]), 1), piv_ang1=round(float(a[-1]), 1), piv_dang=round(float(a[-1] - a[0]), 1), piv_angmax=round(float(a.max()), 1),
                                cfrac=s["centered_frac"], box_ratio_max=round(float(max(br)), 2), dist_ratio=dbg["dist_ratio"], cam_L=dbg["cam_L"],
                                relabel=MSD.v2_preset(ax), L_m=round(dbg["L"], 2), daz=dbg["orbit_deg"], right_L=dbg["right_L"], fwd_L=dbg["fwd_L"], up_L=dbg["up_L"],
                                yaw_c0=dbg["yaw"], move_vs_axis=round(float(np.degrees(np.arccos(np.clip(abs((p[-1] - p[0]) @ f[0]) / max(np.linalg.norm(p[-1] - p[0]), 1e-9), 0, 1)))), 1),
                                toward=round(float(a[0] - a[-1]), 1))
    return out


def relabel(A):
    """사용자 11-13 기준으로 근사 라벨을 다시 붙인다 (새 파일만: select_relabel.json · relabel.tsv · relabel_summary.json).
    truck_X: |yaw_c0|>=5° 이고 subject (pivot) 쪽으로 돎 (yaw 부호 = -이동 방향) → orbit_X.
    dolly_in / dolly_in_look_at: centered 를 사람 (detector) 으로 — n_det>=10 이고 p_angmax<=10°·drift<=3° → look_at,
    drift>5° 또는 p_angmax>14° → dolly_in, 그 사이·검출 부족 → pivot 라벨 유지 + 보류."""
    D = {(r["preset"], r["cell"]): r for r in csv.DictReader(open(f"{RES}/dolly_check.tsv"), delimiter="\t")}
    T = {(r["preset"], r["cell"]): r for r in csv.DictReader(open(f"{RES}/truck_check.tsv"), delimiter="\t")}
    idx = {(r["scene"], r["seg"].split("/")[1]): r for r in csv.DictReader(open(f"{RES}/index.tsv"), delimiter="\t")}
    sel = json.load(open(f"{A.data}/select.json")); rows = []
    for o in sel:
        new = []
        for i, l in enumerate(o["sel_label"]):
            ir = idx[(o["scene"], str(i + 1))]; k = (l, ir["cell"]); n, why, hold = l, "", ""
            if k in T:
                t = T[k]; y = float(t["yaw_c0"]); sg = 1 if l == "truck_right" else -1
                if abs(y) >= 5 and np.sign(y) == -sg: n, why = l.replace("truck", "orbit"), f"yaw={y:+.1f} toward subject"
                else: why = f"yaw={y:+.1f} keep"
            elif k in D:
                d = D[k]
                if int(d["n_det"]) < 10: hold, why = "보류", f"n_det={d['n_det']}"
                else:
                    a0, a1, am = float(d["p_ang0"]), float(d["p_ang1"]), float(d["p_angmax"])
                    if am <= 10 and a1 - a0 <= 3: n = "dolly_in_look_at"
                    elif a1 - a0 > 5 or am > 14: n = "dolly_in"
                    else: hold = "보류"
                    why = f"person ang {a0}->{a1} max {am}"
            new.append(n)
            rows.append([o["scene"], f"{o['scene']}/{i + 1}", o["src"], o["tgts"][i], l, ir["cell"], n, int(n != l), hold, why])
        o2 = dict(o, sel_label=new, sel_label_old=o["sel_label"]); o.clear(); o.update(o2)
    json.dump(sel, open(f"{A.data}/select_relabel.json", "w"), indent=1)
    with open(f"{RES}/relabel.tsv", "w") as f:
        f.write("scene\tseg\tsrc\ttgt\told_label\told_cell\tnew_label\tchanged\thold\twhy\n")
        for r in rows: f.write("\t".join(map(str, r)) + "\n")
    mv = collections.Counter((r[4], r[6]) for r in rows if r[7]); dist = collections.Counter(r[6] for r in rows)
    summ = dict(n=len(rows), changed=sum(r[7] for r in rows), hold=sum(1 for r in rows if r[8]), moves={f"{a}->{b}": c for (a, b), c in mv.most_common()},
                dist=dict(dist.most_common()), over35={k: v - 35 for k, v in dist.items() if v > 35})
    json.dump(summ, open(f"{RES}/relabel_summary.json", "w"), indent=1, ensure_ascii=False); print(json.dumps(summ, ensure_ascii=False))


def relabel2(A):
    """사용자 11-13 "dolly in look at 에 orbit 이 섞여 있어": relabel 결과 (select_relabel.json) 위에서 dolly_in·dolly_in_look_at 칸에
    truck 과 같은 orbit 문턱 (|daz|>=5° 이고 yaw 가 subject 쪽, |yaw|>=5°) 이면 push_in_arc_{dir} (v2_preset:396 orbit + forward in).
    새 파일 select_relabel2.json · relabel2.tsv · relabel2_summary.json."""
    idx = [r for r in csv.DictReader(open(f"{RES}/index.tsv"), delimiter="\t") if r["preset"] in ("dolly_in", "dolly_in_look_at")]
    for r in idx: r["cell"] = f"{r['preset']}#{r['cell']}"
    G = geom(idx); byseg = {r["seg"]: (r, G[r["cell"]]) for r in idx}
    sel = json.load(open(f"{A.data}/select_relabel.json")); rows = []
    for o in sel:
        new = []
        for i, l in enumerate(o["sel_label"]):
            seg = f"{o['scene']}/{i + 1}"; n, why = l, ""
            if l in ("dolly_in", "dolly_in_look_at") and seg in byseg:
                r, g = byseg[seg]; y, dz, lat = g["yaw_c0"], g["daz"], g["right_L"]
                why = f"daz={dz:+.1f} yaw={y:+.1f} lat={lat:+.3f}"
                if abs(dz) >= 5 and abs(y) >= 5 and np.sign(y) == -np.sign(lat):
                    n = "push_in_arc_" + ("right" if lat > 0 else "left")
                rows.append([o["scene"], seg, o["tgts"][i], o["sel_label_old"][i], r["cell"], l, n, int(n != l), why])
            new.append(n)
        o["sel_label_r1"] = o["sel_label"]; o["sel_label"] = new
    json.dump(sel, open(f"{A.data}/select_relabel2.json", "w"), indent=1)
    with open(f"{RES}/relabel2.tsv", "w") as f:
        f.write("scene\tseg\ttgt\torig_label\torig_cell\tr1_label\tnew_label\tchanged\twhy\n")
        for r in rows: f.write("\t".join(map(str, r)) + "\n")
    dist = collections.Counter(l for o in sel for l in o["sel_label"])
    mv = collections.Counter((r[5], r[6]) for r in rows if r[7])
    summ = dict(checked=len(rows), changed=sum(r[7] for r in rows), moves={f"{a}->{b}": c for (a, b), c in mv.most_common()},
                dist=dict(dist.most_common()), over35={k: v - 35 for k, v in dist.items() if v > 35})
    json.dump(summ, open(f"{RES}/relabel2_summary.json", "w"), indent=1, ensure_ascii=False); print(json.dumps(summ, ensure_ascii=False))


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--mode", default="dolly", choices=["dolly", "truck", "relabel", "relabel2"])
    ap.add_argument("--data", default="/data1/cympyc1785/data/cs_first49_x600"); A = ap.parse_args()
    if A.mode == "relabel":
        return relabel(A)
    if A.mode == "relabel2":
        return relabel2(A)
    PS = ("dolly_in", "dolly_in_look_at") if A.mode == "dolly" else ("truck_left", "truck_right")
    rows = [r for r in csv.DictReader(open(f"{RES}/index.tsv"), delimiter="\t") if r["preset"] in PS]
    for r in rows: r["cell"] = f"{r['preset']}#{r['cell']}"
    G = geom(rows)
    with Pool(16) as P:
        D = dict(P.map(work, rows))
    cols = ["preset", "cell", "scene", "src_cam", "tgt_cam", "rot", "dyaw", "dpitch", "piv_ang0", "piv_ang1", "piv_dang", "piv_angmax", "cfrac",
            "box_ratio_max", "dist_ratio", "cam_L", "L_m", "relabel", "n_det", "p_ang0", "p_ang1", "p_angmax", "p_u0", "p_v0", "p_u1", "p_v1", "p_cfrac",
            "p_h_ratio", "border", "flag"]
    if A.mode == "truck":
        cols = ["preset", "cell", "scene", "src_cam", "tgt_cam", "rot", "dyaw", "yaw_c0", "dpitch", "daz", "right_L", "fwd_L", "up_L", "cam_L", "L_m",
                "move_vs_axis", "piv_ang0", "piv_ang1", "toward", "relabel", "n_det", "p_ang0", "p_ang1", "p_u0", "p_u1", "p_cfrac", "border", "flag"]
    with open(f"{RES}/{A.mode}_check.tsv", "w") as fo:
        fo.write("\t".join(cols) + "\n")
        for r in rows:
            g, d = G[r["cell"]], D[r["cell"]]
            lab = r["preset"]; pc = d.get("p_cfrac")
            if A.mode == "truck":
                # 문턱 ±30%: orbit |daz| 15° → [10.5, 19.5] · side |right_L| 0.1 → [0.07, 0.13] · pan/yaw 15° (truck 은 yaw 를 안 봄) 
                border = int(10.5 <= abs(g["daz"]) <= 19.5 or 0.07 <= abs(g["right_L"]) <= 0.13)
                sgn = 1 if lab == "truck_right" else -1
                # orbit 성분: 이동 방향 반대쪽으로 yaw (pivot 쪽으로 돎) 이고 |yaw| >= 5° 또는 subject 각이 줄어듦 (toward >= 5°)
                flag = "orbit_like" if (abs(g["yaw_c0"]) >= 5 and np.sign(g["yaw_c0"]) == -sgn) or g["toward"] >= 5 else ("rot" if g["rot"] >= 5 else "")
                v = dict(r, **g, **d, preset=lab, cell=r["cell"].split("#")[1], border=border, flag=flag)
                fo.write("\t".join(str(v.get(k, "")) for k in cols) + "\n"); continue
            border = int(0.63 <= g["cfrac"] < 1.0 or 0.7 <= g["box_ratio_max"] <= 1.3)   # 문턱 ±30% (cfrac 0.9, 박스 0.25)
            # 섞임 후보: look_at 인데 사람이 중앙 박스를 벗어남 (p_cfrac < 0.9) / dolly_in 인데 사람이 계속 중앙 (p_cfrac >= 0.9)
            flag = ("" if pc is None else "look_at_but_person_off" if lab == "dolly_in_look_at" and pc < 0.9 else
                    "dolly_in_but_person_centered" if lab == "dolly_in" and pc >= 0.9 else "")
            v = dict(r, **g, **d, preset=lab, cell=r["cell"].split("#")[1], border=border, flag=flag)
            fo.write("\t".join(str(v.get(k, "")) for k in cols) + "\n")
    print("done", len(rows))


if __name__ == "__main__":
    main()
