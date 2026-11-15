"""이 코드가 답하는 질문: TRUMANS test 의 pan_*·tilt_* GT 카메라를 월드 축 회전 (pan = 중력 up 둘레, tilt = 수평 right 둘레, 위치 고정) 으로 다시 만들면 어떻게 되나?
(11-12 사용자 "trumans pan, tilt 는 ... camera centric 으로 다시 만들면 안 되나?")
원본 target_poses.npz 는 그대로. 새 파일 = <TRUMANS-Lite 원본 da3>/target_poses_ptworld.npz (바뀐 scene 만 실파일) +
v6_full da3/target_poses_ptworld.npz 링크 (바뀐 게 없는 truall scene 은 원래 target_poses.npz 실경로로 링크).
회전량: pan = 원본의 월드 yaw Δ_f (unwrap, 프레임별 = 시간 프로파일·총 각도 그대로), tilt = 원본의 수직면 pitch Δ_f (극 통과도 unwrap 으로 연속).
극 통과 tilt (|pitch| 가 90 을 넘는 것) 는 프로파일 모양을 유지한 채 배율 s 로 줄여 정점 |pitch| = CAP (85°).
stage (--stage 쉼표): gen · verify · refs · warp
  gen    : 새 npz + tmp/trupt/segs.json (세그별 원본·새 각도)
  verify : 월드 yaw/pitch/roll 분해 표 (tmp/trupt/verify.json)
  refs   : R970 Ours eval 폴더 ref json 을 같은 규약 (J_f = Q R_f G, 위치 그대로) 으로 바꾼 새 ref → tmp/trupt/ref_ptworld/test/
  warp   : depth warp 전/후 (results/20261112_trumans_examples/pantilt_world_*.mp4), GPU 는 CUDA_VISIBLE_DEVICES 로
"""
import argparse, glob, json, os, sys
import numpy as np

R_ = "/data1/cympyc1785/LatentCamVid"; W = f"{R_}/tmp/trupt"; DS = f"{R_}/camera_generation/dataset"
C6 = "/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v6_full"; SPLIT = f"{C6}/seg_list_dynpose_test_truall.txt"
NEW = "target_poses_ptworld.npz"; CAP = 85.0
PT = ("pan_left", "pan_right", "tilt_up", "tilt_down")
EV_OURS = (f"{R_}/camera_generation/latentcam/eval_my/20261109_223712_dsv6only_vlm_nodyn_nodrop_TSG_molmo2_l21_noprobe_fm_vaeCrepenclin_zstd_track3d_box3d_mmdit_dense_dp_trackxattn_oc"
           "__last__seed42__truall_vlm")
OUT = f"{R_}/results/20261112_trumans_examples"
G = np.diag([1.0, -1.0, -1.0])


def up_of(v):
    u = np.asarray(json.load(open(f"{DS}/out_trumans/{v}/scene_graph.json"))["gravity"]["up_world"], float)
    return u / np.linalg.norm(u)


def rodrigues(a, th):   # a (3,) 단위, th (T,) rad → (T,3,3)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    s, c = np.sin(th)[:, None, None], np.cos(th)[:, None, None]
    return np.eye(3)[None] + s * K[None] + (1 - c) * (K @ K)[None]


def angles(R, u):   # c2w R (T,3,3) → yaw/pitch/roll (deg) — camera_generation/pipelines/panscan/scan.py angles 와 같은 정의, pitch 는 수직면 unwrap 판도 같이
    x, y, f = R[:, :, 0], R[:, :, 1], R[:, :, 2]
    pitch = np.degrees(np.arcsin(np.clip(f @ u, -1, 1)))
    a = f[0] - (f[0] @ u) * u
    e1 = a / np.linalg.norm(a); e2 = np.cross(e1, u)
    yaw = np.degrees(np.unwrap(np.arctan2(f @ e2, f @ e1)))
    roll = np.degrees(np.unwrap(np.arctan2(x @ u, -(y @ u))))
    pv = np.degrees(np.unwrap(np.arctan2(f @ u, f @ e1)))   # e1 (수평 전방0)–u 수직면 각: 극을 넘어도 연속
    return yaw, pitch, roll, pv


def geo(R):   # frame0 대비 측지 회전각 (deg)
    c = (np.einsum("ji,fjk->fik", R[0], R).trace(axis1=1, axis2=2) - 1) / 2
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def segs():
    by = {}
    for l in open(SPLIT):
        l = l.strip()
        if l:
            _, v, k = l.split("/"); by.setdefault(v, []).append(k)
    return by


def remake(c2w, u, preset):
    R = c2w[:, :3, :3]; yaw, pitch, roll, pv = angles(R, u)
    info = dict(p0=float(pitch[0]), s=1.0, cross=False)
    if preset.startswith("pan"):
        phi = np.radians(yaw - yaw[0]); Rn = rodrigues(-u, phi) @ R[0]
    else:
        d = pv - pv[0]; peak = int(np.argmax(np.abs(pv))); info["pv_peak"] = float(pv[peak])
        if abs(pv[peak]) > 90.0:   # 극 통과 → 정점 |pitch| = CAP 로 배율
            info["cross"] = True; info["s"] = float((np.sign(pv[peak]) * CAP - pv[0]) / d[peak]); d = d * info["s"]
        h = np.cross(R[0][:, 2], u); h /= np.linalg.norm(h)
        Rn = rodrigues(h, np.radians(d)) @ R[0]
    out = c2w.copy(); out[:, :3, :3] = Rn
    return out, info


def st_gen(a):
    rows = []; nsc = nlink = 0
    for v, ks in sorted(segs().items()):
        d6 = f"{C6}/dynpose/{v}/da3"; src = os.path.realpath(f"{d6}/target_poses.npz"); lnk = f"{d6}/{NEW}"
        t = np.load(src, allow_pickle=True); keys = [str(x) for x in t["keys"]]; vid = [str(x) for x in t["variant_id"]]
        sel = [k for k in ks if vid[keys.index(k)].split("__")[1] in PT]
        if not sel:
            if not os.path.lexists(lnk):
                os.symlink(src, lnk)
            nlink += 1; continue
        u = up_of(v); E = t["extrinsics"].astype(np.float64).copy()
        for k in sel:
            i = keys.index(k); preset = vid[i].split("__")[1]
            c2w = np.linalg.inv(E[i]); n, info = remake(c2w, u, preset); E[i] = np.linalg.inv(n)
            rows.append(dict(v=v, k=k, preset=preset, variant_id=vid[i], **info))
        dst = os.path.join(os.path.dirname(src), NEW)
        assert not os.path.exists(dst) or a.force, f"이미 있다 {dst} (--force)"
        np.savez(dst, extrinsics=E.astype(np.float32), intrinsics=t["intrinsics"], keys=t["keys"], variant_id=t["variant_id"],
                 ptworld_keys=np.array(sel), ptworld_note=np.array("camera_generation/pipelines/trupt/make_ptworld.py: pan=Rot(-up,dyaw_f)@R0, tilt=Rot(right0,dpitch_f)@R0, pos 고정, 극통과 tilt 정점 85deg 배율"))
        if not os.path.lexists(lnk):
            os.symlink(dst, lnk)
        nsc += 1
    json.dump(rows, open(f"{W}/segs.json", "w"), indent=0)
    print(f"gen: 세그 {len(rows)} · 실파일 scene {nsc} · 원본 링크 scene {nlink} · 극 통과 {sum(r['cross'] for r in rows)}")


def st_verify(a):
    rows = json.load(open(f"{W}/segs.json")); out = []
    for r in rows:
        d6 = f"{C6}/dynpose/{r['v']}/da3"; u = up_of(r["v"])
        o, n = (np.load(f"{d6}/{f}", allow_pickle=True) for f in ("target_poses.npz", NEW))
        i = [str(x) for x in o["keys"]].index(r["k"])
        Co, Cn = np.linalg.inv(o["extrinsics"][i].astype(np.float64)), np.linalg.inv(n["extrinsics"][i].astype(np.float64))
        yo, po, ro, pvo = angles(Co[:, :3, :3], u); yn, pn, rn, pvn = angles(Cn[:, :3, :3], u)
        out.append(dict(v=r["v"], k=r["k"], preset=r["preset"], cross=r["cross"], s=r["s"],
                        new_mix_pitch=float(np.abs(pn - pn[0]).max()), new_mix_yaw=float(np.abs(yn - yn[0]).max()),
                        new_roll=float(np.abs(rn - rn[0]).max()), new_roll0=float(abs(rn[0])),
                        old_mix_pitch=float(np.abs(po - po[0]).max()), old_mix_yaw=float(np.abs(yo - yo[0]).max()),
                        dyaw_old=float(yo[-1] - yo[0]), dyaw_new=float(yn[-1] - yn[0]), dpv_old=float(pvo[-1] - pvo[0]), dpv_new=float(pvn[-1] - pvn[0]),
                        prof_err=float(np.abs((yn - yn[0]) - (yo - yo[0])).max() if r["preset"].startswith("pan") else np.abs((pvn - pvn[0]) - r["s"] * (pvo - pvo[0])).max()),
                        geo_old=float(geo(Co[:, :3, :3])[-1]), geo_new=float(geo(Cn[:, :3, :3])[-1]),
                        pos_diff=float(np.abs(Cn[:, :3, 3] - Co[:, :3, 3]).max()), pos_spread=float(np.ptp(Cn[:, :3, 3], 0).max()),
                        intr_same=bool(np.array_equal(o["intrinsics"][i], n["intrinsics"][i])),
                        other_rows_same=bool(np.array_equal(np.delete(o["extrinsics"], [list(n["keys"]).index(x) for x in n["ptworld_keys"]], 0),
                                                            np.delete(n["extrinsics"], [list(n["keys"]).index(x) for x in n["ptworld_keys"]], 0))),
                        pmax_new=float(np.abs(pn).max())))
    json.dump(out, open(f"{W}/verify.json", "w"), indent=0)
    P = lambda xs: "/".join(f"{np.percentile(xs, q):.4f}" for q in (50, 90, 99)) + f" (max {np.max(xs):.4f})"
    for grp in ("pan", "tilt"):
        g = [x for x in out if x["preset"].startswith(grp)]
        print(f"== {grp} n={len(g)}  cross={sum(x['cross'] for x in g)}")
        for key in ("old_mix_pitch", "new_mix_pitch", "old_mix_yaw", "new_mix_yaw", "new_roll", "new_roll0", "prof_err", "pos_diff", "pos_spread", "pmax_new"):
            print(f"  {key:14s} p50/p90/p99 {P([x[key] for x in g])}")
        dg = [x["geo_new"] - x["geo_old"] for x in g if not x["cross"]]
        print(f"  geo_new-geo_old (비극통과 n={len(dg)}) p50/p90/p99 {P(np.abs(dg))}  mean signed {np.mean(dg):.4f}")
        print(f"  intr_same {sum(x['intr_same'] for x in g)}/{len(g)}  other_rows_same {sum(x['other_rows_same'] for x in g)}/{len(g)}")


def st_refs(a):
    rows = json.load(open(f"{W}/segs.json")); od = f"{W}/ref_ptworld/test"; os.makedirs(od, exist_ok=True); err = []
    for r in rows:
        d6 = f"{C6}/dynpose/{r['v']}/da3"; nm = f"dynpose_{r['v']}_{r['k']}"
        o, n = (np.load(f"{d6}/{f}", allow_pickle=True) for f in ("target_poses.npz", NEW)); i = [str(x) for x in o["keys"]].index(r["k"])
        Ro = np.linalg.inv(o["extrinsics"][i].astype(np.float64))[:, :3, :3]; Rn = np.linalg.inv(n["extrinsics"][i].astype(np.float64))[:, :3, :3]
        js = json.load(open(f"{EV_OURS}/test/{nm}_transforms_ref.json")); J = np.array([f["transform_matrix"] for f in js["frames"]], float)
        Q = J[0, :3, :3] @ G @ Ro[0].T
        err.append(max(np.abs(Q @ Ro[f] @ G - J[f, :3, :3]).max() for f in range(len(J))))   # 원본 규약 재현 오차
        for f, fr in enumerate(js["frames"]):
            M = J[f].copy(); M[:3, :3] = Q @ Rn[f] @ G; fr["transform_matrix"] = M.tolist()
        json.dump(js, open(f"{od}/{nm}_transforms_ref.json", "w"))
    print(f"refs: {len(rows)} → {od} · 원본 ref 재현 오차 max {max(err):.2e}")


def st_warp(a):
    sys.path.insert(0, DS)
    import imageio.v2 as iio
    from lbm.render import open_renderer
    from lbm.overlay import label_tile, contact_sheet
    from viz.render_bank_videos import render_variant, write_video
    ED = "/data1/cympyc1785/data/TRUMANS-Lite"; os.makedirs(OUT, exist_ok=True)
    rows = {(r["v"], r["k"]): r for r in json.load(open(f"{W}/verify.json"))}
    for sk in a.segs.split(","):
        v, k = sk.split("/"); r = rows[(v, k)]
        ren, _ = open_renderer(argparse.Namespace(video=v, cloud_source="memory", eval_data=ED, device="cuda", allow_empty_dynamic_mask=True),
                               f"{DS}/out_trumans", fixed_focal=True)
        src = np.stack([iio.imread(f"{C6}/dynpose/{v}/images_4/{f:05d}.png")[..., :3] for f in range(49)])
        vids = {}
        for tag, fn in (("before (local axis)", "target_poses.npz"), ("after (world axis)", NEW)):
            z = np.load(f"{C6}/dynpose/{v}/da3/{fn}", allow_pickle=True); i = [str(x) for x in z["keys"]].index(k)
            _, fr = render_variant(ren, np.linalg.inv(z["extrinsics"][i].astype(np.float64)), 270, 480, 1, temporal_persistence=True); vids[tag] = np.stack(fr).astype(np.uint8)
        cap = {"before (local axis)": f"dyaw {r['dyaw_old']:+.1f} | pitch mix {r['old_mix_pitch']:.1f} | yaw mix {r['old_mix_yaw']:.1f}",
               "after (world axis)": f"dyaw {r['dyaw_new']:+.1f} | pitch mix {r['new_mix_pitch']:.2f} | yaw mix {r['new_mix_yaw']:.2f}"}
        frames = [contact_sheet([label_tile(np.ascontiguousarray(src[f]).copy(), "source", f"{v} f{f}")] +
                                [label_tile(np.ascontiguousarray(vids[t][f]).copy(), f"{r['preset']} {t}", cap[t]) for t in vids], columns=3) for f in range(49)]
        p = f"{OUT}/pantilt_world_{v}_{k}.mp4"; assert not os.path.exists(p), p
        write_video(p, frames, 10.0); print("warp", p, flush=True)
        del ren
        import torch; torch.cuda.empty_cache()
    json.dump(dict(segs=a.segs.split(","), script="camera_generation/pipelines/trupt/make_ptworld.py warp", warp="lbm.render memory cloud, fixed_focal, temporal_persistence, 480x270",
                   before="da3/target_poses.npz", after=f"da3/{NEW}"), open(f"{OUT}/pantilt_world_config.json", "w"), indent=1)


R970 = f"{R_}/tmp/r970"
ARMS = {"ours_truall": (EV_OURS, "score"), "etA_truall": (f"{R970}/eval/etA_raw", "score"), "etAbox_truall": (f"{R970}/eval/etAbox_raw", "score"),
        "etrel_truall": (f"{R970}/eval/etrel_raw", "score"), "gdrel_truall": (f"{R970}/eval/gdrel_raw", "score_gd"), "gdcs_truall": (f"{R970}/eval/gdcs_ev", "score_gdcs"),
        "gdv_truall": (f"{R970}/eval/gdv_ev", "score_gdv"), "etrel_tag_truall": (f"{R970}/eval/etrel_tag_raw", "score_tag"), "gdrel_tag_truall": (f"{R970}/eval/gdrel_tag_raw", "score_tag"),
        "etrel_tagllm_truall": (f"{R970}/eval/etrel_tagllm_raw", "score_tagllm"), "gdrel_tagllm_truall": (f"{R970}/eval/gdrel_tagllm_raw", "score_tagllm")}
CLATR_CK = f"{R_}/camera_generation/latentcam/main/evaluate/CLaTr/results/clatr_dynpose_v6_full_vlm/2026-11-06-15-42-37/trajectory-clip/70aw7py9/checkpoints/last.ckpt"   # r878 CKPTS v6vlm


def st_rescore(a):   # arm 마다: 거울 폴더 (test/ 링크, 751 ref 만 ref_ptworld) → r878 clatr 와 같은 명령 → 링크 정리는 main 몫 (agent 는 안 지움)
    import subprocess
    newref = {os.path.basename(f) for f in glob.glob(f"{W}/ref_ptworld/test/*_transforms_ref.json")}
    for lab in (a.arms.split(",") if a.arms else ARMS):
        src, sc = ARMS[lab]; d = f"{W}/rescore{a.tag}/{lab}"; os.makedirs(f"{d}/test", exist_ok=True)
        names = open(f"{src}/test_valid.txt").read().split() if os.path.isfile(f"{src}/test_valid.txt") else \
            sorted(os.path.basename(f)[:-len("_transforms_pred.json")] for f in glob.glob(f"{src}/test/*_transforms_pred.json"))
        names = [n for n in names if n.startswith("dynpose_tru_")]
        if a.seg_list:   # [11-12] 예 truall_trackh01 (10,914) — 이 목록 세그만
            keep = {"dynpose_" + "_".join(l.strip().split("/")[1:]) for l in open(a.seg_list) if l.strip()}; names = [n for n in names if n in keep]
        names = names[: a.limit or None]
        sys.path.insert(0, "/data1/cympyc1785/LatentCamVid/camera_generation/latentcam/scripts/eval"); import evsrc as _E
        if os.environ.get("LCV_NOLINK") == "1":   # [11-15] 매니페스트 (symlink 없음) — src 가 매니페스트 view (steer C25x4) 여도 실경로로
            sm = {k: {} for k in ("pred", "ref", "caption")}
            for n in names:
                for k, suf in (("pred", "_transforms_pred.json"), ("ref", "_transforms_ref.json"), ("caption", "_caption.json")):
                    b = f"{n}{suf}"; sm[k][n] = f"{W}/ref_ptworld/test/{b}" if (k == "ref" and b in newref) else os.path.realpath(_E.path(src, n, k))
            _E.write_paths(d, names, sm, valid=names)
        else:
            for n in names:
                for suf in ("_transforms_pred.json", "_transforms_ref.json", "_caption.json"):
                    q = f"{d}/test/{n}{suf}"; b = f"{n}{suf}"
                    if not os.path.lexists(q):
                        os.symlink(f"{W}/ref_ptworld/test/{b}" if b in newref else os.path.realpath(f"{src}/test/{b}"), q)
        open(f"{d}/test_valid.txt", "w").write("\n".join(names) + "\n")
        part = f"{R970}/{sc}/parts/{lab}@vlm/ev_tru"   # 같은 캡션의 CLIP 캐시 (11,331) 재사용 → 새 파일 안 만듦
        if not glob.glob(f"{part}/seq/test/*_caption.npy"):   # 캐시가 비었으면 (gdv·tagllm) 캡션이 Ours 와 같을 때만 Ours 캐시
            bad = [n for n in names if json.load(open(_E.path(src, n, "caption"))) != json.load(open(f"{EV_OURS}/test/{n}_caption.json"))]
            assert not bad, f"{lab} 캡션이 Ours 와 다름 {len(bad)} 예 {bad[:2]}"
            part = f"{R970}/score/parts/ours_truall@vlm/ev_tru"; print(f"[rescore] {lab} 캡션 = Ours ({len(names)}) → Ours CLIP 캐시", flush=True)
        for sub in ("seq", "token"):
            if not os.path.lexists(f"{d}/{sub}"):
                os.symlink(f"{part}/{sub}", f"{d}/{sub}")
        n_new = sum(f"{n}_transforms_ref.json" in newref for n in names)
        print(f"[rescore] {lab} n={len(names)} 새 ref {n_new}", flush=True)
        subprocess.check_call([f"/data1/cympyc1785/miniconda3/envs/latentcam/bin/python", "scripts/eval/clatr_score_dir.py", f"{lab}@vlm={d}", "--ckpt", CLATR_CK,
                               "--standardization", "dynpose49_d200", "--force", "--out_json", f"{W}/rescore{a.tag}/v6vlm__{lab}@vlm.json"],
                              cwd=f"{R_}/camera_generation/latentcam", env={**os.environ, "PYTHONPATH": ".:main"})


TROWS = [("E.T. release", "etrel_tagllm_truall", "ET_release_tagllm", "tru_etrel_tagllm", "_tagllm", f"{R970}/meshsif_tagllm"),
         ("E.T. CineSync A+OBB", "etAbox_truall", "ET_Abox", "tru_etAbox", "", f"{R_}/tmp/r994/meshvis"),
         ("GenDoP release", "gdrel_tagllm_truall", "GenDoP_release_tagllm", "tru_gdrel_tagllm", "_tagllm", f"{R970}/meshsif_tagllm"),
         ("GenDoP 영상 CineSync ep50", "gdv_truall", "GenDoP_video_CS50", "tru_gdv", "_gdv", f"{R_}/tmp/r994/meshvis"),
         ("Ours (T+S+G)", "ours_truall", "Ours_TSG", "tru_ours", "", f"{R_}/tmp/r994/meshvis")]
INV = [f"{R970}/inview_tru_00", f"{R970}/inview_tru_01", f"{R970}/inview_tru_gdv_00", f"{R970}/inview_tru_tagllm"]


def st_table(a):   # 기존 per-entry 를 목록 (a.seg_list, 없으면 truall 전체) 으로 다시 평균 + rescore json (FD·Cov·CLaTr·F1). --tag 가 없으면 FD 등은 r970 원 json (검산용)
    import csv
    seg = a.seg_list or SPLIT
    keep = {"dynpose_" + "_".join(l.strip().split("/")[1:]) for l in open(seg) if l.strip()}
    M = lambda xs: (sum(xs) / len(xs), len(xs)) if xs else (None, 0)
    def rows_csv(p):
        return list(csv.DictReader(open(p)))
    inv = {}
    for d in INV:   # (arm, name) 중복은 뒤 파일 우선이 아니라 첫 값 유지
        for r in rows_csv(f"{d}/rows.csv"):
            inv.setdefault((r["arm"], r["name"]), float(r["inview_mean"]))
    coll = {}
    for sc in ("score", "score_gdv", "score_tagllm"):
        for m in ("esdf", "mesh"):
            for r in rows_csv(f"{R970}/{sc}/tru/scene_vlm/coll_{m}/per_entry.csv"):
                if not r.get("error"): coll.setdefault((m, r["arm"], r["entry"]), r)
    box = {}
    for d in ("boxsif", "boxsif_gdv", "boxsif_tagllm"):
        for r in rows_csv(f"{R970}/{d}/rows.csv"): box.setdefault((r["arm"], r["name"]), r)
    mesh = {}
    for d in {t[5] for t in TROWS}:
        for r in json.load(open(f"{d}/sifmesh/chunk_all.json"))["rows"]: mesh.setdefault((d, r["arm"], r["name"]), r)
    def collcols(arm):
        out, ns = [], []
        for m in ("esdf", "mesh"):
            X = [v for (mm, aa, e), v in coll.items() if mm == m and aa == arm and e in keep]; ns.append(len(X))
            out += [M([float(x["coll_any"]) for x in X])[0], M([float(float(x["coll_static_frac"]) > 0) for x in X])[0], M([float(float(x["coll_dyn_frac"]) > 0) for x in X])[0]]
        return out, ns
    pc = lambda v: "-" if v is None else f"{100 * v:.2f}"; f4 = lambda v: "-" if v is None else f"{v:.4f}"
    H = ["model", "n", "FD", "Coverage", "CLaTr", "CLaTr-Tag", "F1", "SiF rate", "SiF frac", "SiF visible", "SiF mesh rate", "SiF mesh frac", "SiF mesh visible",
         "ESDF all", "ESDF static", "ESDF dyn", "mesh all", "mesh static", "mesh dyn"]
    out = [H]; ninfo = {}
    for name, lab, iv, tg, sfx, md in TROWS:
        cj = f"{W}/rescore{a.tag}/v6vlm__{lab}@vlm.json" if a.tag else None
        if cj:
            c = json.load(open(cj))[f"{lab}@vlm"]
        else:
            sc = ARMS[lab][1]; c = json.load(open(f"{R970}/{sc}/tru/clatr/v6vlm__{lab}@vlm.json"))[f"{lab}@vlm"]
        pcf = [r for r in rows_csv(f"{R_}/tmp/r931/ev/{tg}@tag/preds_pcf.csv") if r["filename"][5:-len("_transforms_ref.")] in keep]
        ctag, nt = M([float(r["captions/score"]) for r in pcf])
        B = [v for (aa, n), v in box.items() if aa == lab and n in keep]
        Ms = [v for (d, aa, n), v in mesh.items() if d == md and aa == f"{lab}@vlm" and n in keep]
        V = [v for (aa, n), v in inv.items() if aa == iv and n in keep]
        cc, ncs = collcols(f"{lab}@vlm")
        out.append([name, str(c["n"]), f4(c["clatr/fcd"]), f4(c["clatr/coverage"]), f4(c["clatr/clatr_score"]), f4(ctag), f4(c["captions/fscore"]),
                    pc(M([float(x["sif_rate_b80"]) for x in B])[0]), pc(M([float(x["sif_frac_b80"]) for x in B])[0]), pc(M(V)[0]),
                    pc(M([float(x["sif_rate_b80"]) for x in Ms])[0]), pc(M([float(x["sif_frac_b80"]) for x in Ms])[0]),
                    pc(M([float(x["sif_visible_mesh"]) for x in Ms if "sif_visible_mesh" in x])[0]), *map(pc, cc)])
        ninfo[name] = dict(clatr=c["n"], tag=nt, box=len(B), mesh=len(Ms), vis=len(V), esdf=ncs[0], mesh_coll=ncs[1])
    B = [v for (aa, n), v in box.items() if aa == "gt" and n in keep]; V = [v for (aa, n), v in inv.items() if aa == "GT" and n in keep]; cc, ncs = collcols("GT")
    out.append(["GT", str(len(keep)), "-", "-", "-", "-", "-", pc(M([float(x["sif_rate_b80"]) for x in B])[0]), pc(M([float(x["sif_frac_b80"]) for x in B])[0]), pc(M(V)[0]),
                "-", "-", "-", *map(pc, cc)])
    ninfo["GT"] = dict(box=len(B), vis=len(V), esdf=ncs[0], mesh_coll=ncs[1])
    for r in out: print("\t".join(r))
    print(json.dumps(ninfo, ensure_ascii=False))
    if a.out:
        assert not os.path.exists(a.out), f"이미 있다 {a.out}"
        csv.writer(open(a.out, "w", newline="", encoding="utf-8"), delimiter="\t").writerows(out)
        json.dump(dict(seg_list=seg, gt="target_poses_ptworld (ref_ptworld 751)", clatr_dir=f"{W}/rescore{a.tag}", n=ninfo, script="camera_generation/pipelines/trupt/make_ptworld.py --stage table"),
                  open(a.out[:-4] + "_inputs.json", "w"), ensure_ascii=False, indent=1); print("→", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True); ap.add_argument("--force", action="store_true")
    ap.add_argument("--segs", default="tru_3a9bdb50_c09_f01305_k189_p1_g20/7")
    ap.add_argument("--arms", default=""); ap.add_argument("--tag", default=""); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--seg_list", default=""); ap.add_argument("--out", default="")   # rescore · table: arm 일부 · 출력 폴더 접미사 · smoke 용 앞 n 개
    a = ap.parse_args()
    for st in a.stage.split(","):
        globals()[f"st_{st}"](a)
