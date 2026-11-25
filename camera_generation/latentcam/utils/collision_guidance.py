"""이 코드가 답하는 질문: 추론 (sample()) 중에 예측 x0 를 world 카메라로 풀어 scene 충돌 (ESDF·knn 정적 점·동적 점·depth shell, 선택 unknown) 쪽 기울기로 밀면 충돌이 얼마나 줄고 무엇을 잃나? (R893 C)

두 부분.
  build (vista4d env, CPU): pred_collision_rate 의 esdf 캐시 + source recon 으로 scene 당 guidance 텐서 npz 를 굽는다 (S 단위).
      python utils/collision_guidance.py build --entries <names.txt> --out <dir> [--workers 8]
      판정 기준은 tmp/r889/project_b.py (B2 opt_loss) 와 같은 식: 정적 SDF (esdf − edt(occ)), knn 정적 점 (vox_frac·S 격자 대표점),
      동적 점 (시간 맞춘 프레임), shell = behind_surface_frames 의 z_cam > depth + 0.02 S (static 채널 전 소스 프레임 · dynamic 채널은 시간 맞춘 한 장).
      depth 는 용량 때문에 --pool 배 min-pool (가까운 표면 = 보수적) 로 줄여 저장한다 — 채점은 원래 해상도 그대로 (pred_collision_rate).
  runtime (latentcam env, torch): SceneBank(dir) · make_guide(...) → train_latent_cam_dm.sample(guide=...) 가 부르는 x0 보정 함수.
      입력만 쓴다 (source recon·ESDF 캐시 = 입력 영상에서 유도). E0 (GT 첫 pose) 는 평가 규약 그대로.
"""
import argparse, json, math, os, os.path as osp, sys
import numpy as np

DS = "/data1/cympyc1785/LatentCamVid/camera_generation/dataset"
PARTS = {"v6": (f"{DS}/out_dynpose_v5nd", "/data1/cympyc1785/data/DynPose-100K-nd"),       # tmp/r878/run.py PARTS 와 같은 값
         "tru": (f"{DS}/out_trumans", "/data1/cympyc1785/data/TRUMANS-Lite")}


# [timing-bench] 구간별 벽시계 (env LCV_CG_TIMING=1 일 때만, 구간 양끝 cuda.synchronize). 미설정이면 _tm 은 아무것도 안 한다 = 예전 동작.
_TIM_ON = bool(os.environ.get("LCV_CG_TIMING")); _TIM = {}
_NO_SG = bool(os.environ.get("LCV_CG_NO_STATS_GRAD"))   # [timing-v2] 계측용 stats_grad (항별 기울기 노름) 끄기 — 미설정 = 예전 그대로


class _tm:
    def __init__(self, key):
        self.key = key

    def __enter__(self):
        if _TIM_ON:
            import time, torch
            torch.cuda.synchronize(); self.t0 = time.perf_counter()

    def __exit__(self, *exc):
        if _TIM_ON:
            import time, torch
            torch.cuda.synchronize(); _TIM[self.key] = _TIM.get(self.key, 0.0) + time.perf_counter() - self.t0
            _TIM[self.key + "_n"] = _TIM.get(self.key + "_n", 0) + 1
        return False


def timing_reset():
    _TIM.clear()


def timing_get():
    return dict(_TIM)


def video_of(name):   # dynpose_<video>_<k>
    return name[len("dynpose_"):name.rfind("_")]


# ============================== build (vista4d env) ==============================
def _build_scene(job):
    video, out, pool = job[:3]
    roots = job[3] if len(job) > 3 else None   # [gj3 rc/cs] (esdf_cache, graph_root, eval_data) — None = PARTS 자동 (예전 그대로)
    p = osp.join(out, f"{video}.npz")
    if osp.isfile(p):
        return video, "skip"
    sys.path.insert(0, DS); sys.path.insert(0, f"{DS}/eval")
    import pred_collision_rate as pcr
    from scipy.ndimage import distance_transform_edt
    if roots:
        c_, g, e = roots
    else:
        g, e = PARTS["tru" if video.startswith("tru_") else "v6"]; c_ = g
    pcr.ARGS = pcr.build_parser().parse_args(["--out", out, "--method", "esdf", "--esdf_cache", c_, "--graph_root", g, "--eval_data", e,
                                              "--cache_build_missing", "0"])
    try:
        c = pcr._read_cache(video)
        recon, K, S = pcr._load_scene(video)
    except Exception as ex:  # noqa: BLE001
        return video, f"error {type(ex).__name__}: {str(ex)[:80]}"
    lo, vox, r = np.asarray(c["lo"], np.float64), float(c["vox"]), float(c["r"])
    occ = c["occ"]
    sdf = c["esdf"].astype(np.float32) - (distance_transform_edt(occ).astype(np.float32) if occ.any() else 0)   # voxel, 안쪽 음수
    free = c["free0"] & ~occ
    dfree = distance_transform_edt(~free).astype(np.float32) if free.any() else np.zeros(occ.shape, np.float32)
    dq = float(c["dyn_q"]); dP = c["dyn_pts"].astype(np.float64); dP = (dP + 0.5) * dq + lo if dq > 0 else dP
    _, _, _, _, _, Pst = pcr._cloud(recon, K); q = pcr.ARGS.vox_frac * S
    ij = np.unique(np.floor(Pst / q).astype(np.int64), axis=0) if len(Pst) else np.zeros((0, 3), np.int64)
    kpts = ij * q + q / 2
    D = np.asarray(recon["depths"], np.float32); sky = np.asarray(recon["sky_mask"], bool); dyn = np.asarray(recon["dynamic_mask"], bool)
    ok = np.isfinite(D) & (D > 0) & ~sky
    Ns, H, W = D.shape; h, w = H // pool, W // pool

    def mp(x):   # min-pool, inf = 판정 안 함
        return x[:, :h * pool, :w * pool].reshape(Ns, h, pool, w, pool).min((2, 4))
    Ds = mp(np.where(ok & ~dyn, D, np.inf)) / S; Dd = mp(np.where(ok & dyn, D, np.inf)) / S
    Kp = np.asarray(K, np.float64).copy(); Kp[:, :2, :] /= pool
    w2c = np.linalg.inv(np.asarray(recon["cam_c2w"], np.float64)); w2c[:, :3, 3] /= S
    tmp = osp.join(out, f"{video}.tmp{os.getpid()}.npz")
    np.savez_compressed(tmp, S=np.float64(S), lo=lo / S, vox=np.float64(vox / S), r=np.float64(r / S), dims=np.asarray(c["dims"], np.int64),
                        sdf=(sdf * vox / S).astype(np.float16), dfree=(dfree * vox / S).astype(np.float16),
                        kpts=(kpts / S).astype(np.float32), dyn_pts=(dP / S).astype(np.float32), dyn_cnt=np.asarray(c["dyn_cnt"], np.int64),
                        Ds=Ds.astype(np.float16), Dd=Dd.astype(np.float16), K=Kp.astype(np.float32), w2c=w2c.astype(np.float32),
                        T=np.int64(c["meta"]["T"]), pool=np.int64(pool))
    os.replace(tmp, p)
    return video, "ok"


def build_main(a):
    from multiprocessing import Pool
    os.makedirs(a.out, exist_ok=True)
    vids = sorted({video_of(l.strip()) for l in open(a.entries) if l.strip()})
    st = {}
    roots = (a.esdf_cache or a.graph_root, a.graph_root, a.eval_data) if getattr(a, "graph_root", None) else None   # [gj3 rc/cs] 기본 None = PARTS (예전 그대로)
    with Pool(a.workers) as pool:
        for i, (v, s) in enumerate(pool.imap_unordered(_build_scene, [(v, a.out, a.pool) + ((roots,) if roots else ()) for v in vids])):
            st[v] = s
            if i % 25 == 0 or s.startswith("error"):
                print(f"[{i + 1}/{len(vids)}] {v} {s}", flush=True)
    json.dump(st, open(osp.join(a.out, "build_status.json"), "w"), indent=0)
    print(json.dumps({"n": len(st), "ok": sum(s in ("ok", "skip") for s in st.values()), "error": sum(s.startswith("error") for s in st.values())}))


# ============================== runtime (torch) ==============================
class SceneBank:
    """scene npz → GPU 텐서 (LRU). 배치가 seg 순서라 같은 scene 이 연속해서 온다."""

    def __init__(self, root, device, keep=4):
        self.root, self.device, self.keep, self.c = root, device, keep, {}

    def get(self, video):
        with _tm("scene_get"):
            return self._get(video)

    def _get(self, video):
        import torch
        if video in self.c:
            self.c[video] = self.c.pop(video); return self.c[video]
        p = osp.join(self.root, f"{video}.npz")
        if not osp.isfile(p):
            self.c[video] = None
        else:
            z = np.load(p); d = self.device; f32 = lambda x: torch.from_numpy(np.asarray(x, np.float32)).to(d)
            o = dict(S=float(z["S"]), lo=f32(z["lo"]), vox=float(z["vox"]), r=float(z["r"]), dims=f32(z["dims"]),
                     sdf=f32(z["sdf"])[None, None], dfree=f32(z["dfree"])[None, None], kpts=f32(z["kpts"]),
                     Ds=f32(z["Ds"]), Dd=f32(z["Dd"]), K=f32(z["K"]), w2c=f32(z["w2c"]), T=int(z["T"]))
            cnt = z["dyn_cnt"]; o["dyn_pts"] = f32(z["dyn_pts"]); o["dyn_fid"] = torch.from_numpy(np.repeat(np.arange(len(cnt)), cnt)).to(d)
            # 프레임별로 채운 (T, Nmax, 3) — 빈 칸은 먼 점 (1e6). scene_loss 가 그 프레임 점만 본다 (전 프레임 cdist 보다 빠름, 값은 같다)
            pad = np.full((len(cnt), max(int(cnt.max()) if len(cnt) else 0, 1), 3), 1e6, np.float32)
            for t, (a_, c_) in enumerate(zip(np.concatenate([[0], np.cumsum(cnt)[:-1]]), cnt)):
                pad[t, :c_] = z["dyn_pts"][a_:a_ + c_]
            o["dyn_pad"] = f32(pad)
            self.c[video] = o
        while len(self.c) > self.keep:
            self.c.pop(next(iter(self.c)))
        return self.c[video]


def scene_loss(x, o, terms, clear_vox=3.0, dyn_clear=1.5, shell_eps=0.01, unknown=False, clear_r=0.0):
    """x (Tp,3) 카메라 중심 (S 단위, world/S). 프레임별 hinge² 합 (Tp,). 기준은 tmp/r889/project_b.py opt_loss 와 같다.
    terms 원소는 'name' 또는 'name:가중치' (예 knn:1,dyn:0.5; 없으면 1). clear_r > 0 이면 ESDF 목표 여유 = clear_r·r (평가 반경 기준, 기본 0 = clear_vox·vox)."""
    import torch, torch.nn.functional as F
    tw = {t.split(":")[0]: (float(t.split(":")[1]) if ":" in t else 1.0) for t in terms}
    Tp = x.shape[0]; r = o["r"]; L = x.new_zeros(Tp)
    q = (x - o["lo"]) / o["vox"]; g = (2 * q / o["dims"] - 1)[:, [2, 1, 0]].view(1, 1, 1, Tp, 3)
    if "esdf" in tw:
        sdf = F.grid_sample(o["sdf"], g, mode="bilinear", padding_mode="border", align_corners=False).view(Tp)
        h = torch.relu((clear_r * r if clear_r > 0 else clear_vox * o["vox"]) - sdf) ** 2
        L = L + (h if tw["esdf"] == 1.0 else tw["esdf"] * h)
    if "knn" in tw and len(o["kpts"]):
        d = torch.cdist(x[None], o["kpts"][None])[0].min(1).values
        h = torch.relu(dyn_clear * r - d) ** 2
        L = L + (h if tw["knn"] == 1.0 else tw["knn"] * h)
    if "dyn" in tw and len(o["dyn_pts"]):
        fm = torch.tensor([int(round(f * (o["T"] - 1) / max(Tp - 1, 1))) for f in range(Tp)], device=x.device)
        if "dyn_pad" in o:
            d = torch.cdist(x[:, None], o["dyn_pad"][fm])[:, 0].min(1).values
        else:
            d = torch.cdist(x[None], o["dyn_pts"][None])[0]
            d = torch.where(o["dyn_fid"][None] == fm[:, None], d, torch.full_like(d, 1e9)).min(1).values
        h = torch.relu(dyn_clear * r - d) ** 2
        L = L + (h if tw["dyn"] == 1.0 else tw["dyn"] * h)
    if "shell" in tw:
        cam = torch.einsum("tij,fj->tfi", o["w2c"][:, :3, :3], x) + o["w2c"][:, None, :3, 3]          # (Ns,Tp,3)
        z = cam[..., 2]; zc = z.clamp(min=1e-6)
        u = (o["K"][:, None, 0, 0] * cam[..., 0] / zc + o["K"][:, None, 0, 2]).detach().floor().long()
        v = (o["K"][:, None, 1, 1] * cam[..., 1] / zc + o["K"][:, None, 1, 2]).detach().floor().long()
        Ns, H, W = o["Ds"].shape
        ins = (z.detach() > 0.02) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        uu, vv = u.clamp(0, W - 1), v.clamp(0, H - 1); tt = torch.arange(Ns, device=x.device)[:, None].expand(Ns, Tp)
        ds = o["Ds"][tt, vv, uu]; m = ins & torch.isfinite(ds)
        hs = torch.where(m, torch.relu(z - torch.where(m, ds, torch.zeros_like(ds)) - 0.02 + shell_eps), torch.zeros_like(z))
        L = L + (hs ** 2).sum(0)
        fm = torch.tensor([int(round(f * (Ns - 1) / max(Tp - 1, 1))) for f in range(Tp)], device=x.device); fi = torch.arange(Tp, device=x.device)
        dd = o["Dd"][fm, vv[fm, fi], uu[fm, fi]]; md = ins[fm, fi] & torch.isfinite(dd)
        L = L + torch.where(md, torch.relu(z[fm, fi] - torch.where(md, dd, torch.zeros_like(dd)) - 0.02 + shell_eps), torch.zeros_like(dd)) ** 2
    if "shellseg" in tw and Tp > 1:   # [R893 d] 연속 프레임 사이 선분 (중점) 도 정적 shell 로 — 얇은 면을 프레임 사이에서 건너뛰는 것까지 벌점, 다음 프레임에 더함
        xm = 0.5 * (x[1:] + x[:-1]); camm = torch.einsum("tij,fj->tfi", o["w2c"][:, :3, :3], xm) + o["w2c"][:, None, :3, 3]
        zm = camm[..., 2]; zmc = zm.clamp(min=1e-6)
        um = (o["K"][:, None, 0, 0] * camm[..., 0] / zmc + o["K"][:, None, 0, 2]).detach().floor().long()
        vm = (o["K"][:, None, 1, 1] * camm[..., 1] / zmc + o["K"][:, None, 1, 2]).detach().floor().long()
        Ns, H, W = o["Ds"].shape
        insm = (zm.detach() > 0.02) & (um >= 0) & (um < W) & (vm >= 0) & (vm < H)
        tm = torch.arange(Ns, device=x.device)[:, None].expand(Ns, Tp - 1)
        dsm = o["Ds"][tm, vm.clamp(0, H - 1), um.clamp(0, W - 1)]; mm = insm & torch.isfinite(dsm)
        hm = torch.where(mm, torch.relu(zm - torch.where(mm, dsm, torch.zeros_like(dsm)) - 0.02 + shell_eps), torch.zeros_like(zm))
        L = torch.cat([L[:1], L[1:] + (hm ** 2).sum(0)])
    if unknown:   # free (free0 ∧ ¬occ) 까지 거리 + 격자 밖이면 상자까지 거리
        df = F.grid_sample(o["dfree"], g, mode="bilinear", padding_mode="border", align_corners=False).view(Tp)
        out = ((torch.relu(-q) + torch.relu(q - o["dims"])) ** 2).sum(1).add(1e-12).sqrt() * o["vox"]
        L = L + (df + out) ** 2
    return L


def subject_tracks(root, names, prompts_name="prompts.json"):
    """entry 별 subject 중심 world (T,3) — box_sif 와 같은 파일·키 (<root>/<video>/da3/target_track_oc.npz track_world · valid).
    track 이 없거나 valid False 거나 aim == free (prompts_name, box_sif 의 aim 열과 같은 파일) 면 None (framing 항 0)."""
    out, cache = [], {}
    for n in names:
        v, k = video_of(n), n.rsplit("_", 1)[1]
        if v not in cache:
            p = osp.join(root, v, "da3", "target_track_oc.npz"); q = osp.join(root, v, "da3", prompts_name)
            cache[v] = (np.load(p, allow_pickle=True) if osp.isfile(p) else None, json.load(open(q)) if osp.isfile(q) else {})
        tr, pr = cache[v]
        if tr is None or str(pr.get(k, {}).get("aim", "")) == "free":
            out.append(None); continue
        tk = {str(x): i for i, x in enumerate(tr["keys"].tolist())}
        i = tk.get(k)
        out.append(tr["track_world"][i].astype(np.float32) if (i is not None and tr["valid"][i]) else None)
    return out


def make_guide(bank, names, decode_fn, w, k_last, iters, terms, unknown=False, stats=None, stop=0, smooth=0.0, mode="mpgd", sched="const",
               lam_z=0.0, lam_p=0.0, lam_f=0.0, frame_box=0.8, track_root=None, opt="norm", lam_vel=0.0, struct="none", final_iters=0, lam_rot=0.0, lam_rotvel=0.0, window="last", norm_reg=False, lam_vacc=0.0, lam_wacc=0.0, lam_orb=0.0, orb_target="x2", orb_mode="end", orb_k=4, **kw):
    """sample(guide=...) 용 guidance. decode_fn(x0) → dict(C (B,Tp,3) world 카메라 중심, w2c (B,Tp,4,4), fx·fy (B,Tp) px, W·H (B,)).
    energy E(x0) = 표본별 scene_loss 합 (S 단위 hinge²). 적용 구간 = 마지막 k_last 스텝 중 마지막 stop 스텝 제외. sched=ramp 면 구간 안에서
    세기를 1/k → 1 로 선형 증가 (const = 일정). 손대는 표본 = 그 스텝에 들어온 x0 의 E > 0 인 표본뿐.
    mode
      mpgd   (기본, C2) : 깨끗한 공간 보정 후 sample() 이 v' = (x_t − x0')/τ 로 다시 써서 다음 τ 로 재노이즈 (MPGD 식, 모델 Jacobian 없음).
                          opt=norm (기본) : x0 ← x0 − w·∇J/‖∇J‖ 를 iters 번 (J = E [+ smooth·가속도 차²]).
                                            [R1000] norm_reg=True 이면 J 에 λ_f·F 를 더하고 (정규화 전), 그 걸음 뒤 x1 에서 energy 와 같은
                                            속도·회전 속도 reg 보정 한 걸음 x1 −= η·e0·∇(λ_vel·Σ((Δp−Δp_in)/S)²/e0 + λ_rotvel·Σ‖ΔR−ΔR_in‖²),
                                            η = w/‖∇J‖ (충돌 걸음과 같은 보폭), 보정량 노름 ≤ w 로 자름. 기본 False = λ 들 무시 (예전 그대로).
                                            [R1003] norm_reg="joint_acc" 이면 joint J = E + λ_f·F + λ_vacc·Σ‖Δp_{t+1}−Δp_t‖²/S² + λ_wacc·Σ‖ΔR_{t+1}−ΔR_t‖_F²
                                            (ΔR_t = R_{t+1}R_tᵀ, 절대 가속도 — 입력 대비 아님; 충돌 표본만) 로 x0 ← x0 − w·∇J/‖∇J‖ 한 번 (보정 걸음·자르기 없음).
                                            stats 에 항별 단위 기울기 노름 (ja_gc 충돌 · ja_gf framing · ja_gv 위치 가속 · ja_gw 회전 가속, 충돌 표본별 목록) 을 남긴다.
                          opt=prox        : Adam (lr w) iters 번으로 J = E/e0 + λ_z‖x−x_in‖² + λ_p(‖x‖²−‖x_in‖²) + smooth·Σ((acc−acc_in)/S)²/e0 + λ_f·F/e0
                                            + λ_vel·Σ((Δp−Δp_in)/S)²/e0  (e0 = 0.02² = 프레임 하나가 0.02 S 파고든 hinge²; F = subject 중심 투영 framing hinge).
                          struct (prox 전용, 충돌 항을 바꾼다; 기본 none = E/e0):
                            shrink    : 시작 프레임 기준 이동량 축소 p0 + s·(p_in − p0), s ∈ {1, .9, …, 0} 중 E = 0 인 가장 큰 s (없으면 E 최소) 를 목표로
                                        위치 fit Σ‖p−p_s‖²/(S² e0) + 회전 유지 Σ‖R−R_in‖²/0.01.
                            timewarp  : 충돌 프레임 (±2 확장) 에서 진행 속도를 (1−β) 로 줄인 재매개변수화 p_in(φ(t)) (경로 유지·덜 전진), β ∈ {0, .25, .5, .75, 1}
                                        중 E = 0 인 가장 작은 β (없으면 E 최소) 를 목표로 같은 fit.
                            antimotion: 충돌 기울기 (위치 공간) 를 그 프레임 진행 방향 성분으로만 남기고 (뒤로 물러나는 쪽만), 선형 대리 ⟨g', p⟩/e0 로.
      energy (C3)       : v' = v + w·τ·∇_{x0}J (정규화 없음, identity Jacobian, 스텝당 1 회; J = E + λ_p‖x‖² + λ_f·F). x0' = x0 − w·τ²·∇J.
                          λ_z > 0 이면 근접 선형화 보폭 x0' = x0 − w·τ·∇J/(2 λ_z e0).
      dps    (C1)       : ∇_{x_t} J(x0(x_t)) 를 모델을 거쳐 (autograd) 계산, Euler 스텝 뒤 x_{t'} −= w·g/‖g‖ (DPS, 스텝당 1 회).
                          λ_z > 0 이면 x_{t'} −= w·g/(2 λ_z e0).
    framing F: subject 중심 (target_track_oc track_world, 입력) 을 예측 카메라 (예측 fx·fy, 중심 = 화면 중앙) 로 투영,
               relu(|u|−b)² + relu(|v|−b)² (u,v ∈ [−1,1], b = frame_box) + 카메라 뒤면 relu(0.05 − z/S)².
    [R1125] orbit 항 (opt=norm 전용, lam_orb > 0): θ = subject 중심 (track_root) 둘레 카메라 중심의 수평 방위각 누적 (rad, 첫 카메라 up 기준 수평면),
               O = relu(θ_t − sgn·θ)², sgn = 처음 guidance 가 걸린 스텝의 θ 부호, θ_t = orb_target ("x<k>" = 그때 |θ| 의 k 배 · 숫자 = 도).
               충돌 항에 λ_orb·O 를 더해 같은 정규화 한 걸음으로 민다 (O > 0 인 표본도 active). 기본 0 = 예전 그대로.
               orb_mode="end" (첫 판): θ = 증분 합 = 끝 프레임 각 − 첫 프레임 각 (telescoping) 이라 기울기가 **끝 프레임에만** 걸려 뒤 1/4 에서 급가속.
               orb_mode="profile" [R1125b]: 프레임별 누적각 θ(f) 마다 목표 θ_t(f) = 처음 걸린 스텝의 누적 곡선 × (θ_t / |θ_in|)
               (|θ_in| < 5° 면 선형 램프 θ_t·f/(N−1)), O = mean_f relu(θ_t(f) − sgn·θ(f))² — 앞 증분이 뒤 누적각을 다 올려서 기울기가 **앞쪽에** 몰린다 (smoke 확인).
               orb_mode="velocity" [R1125c]: 프레임별 증분 Δθ(f) 에 목표 Δθ_t(f) = θ_t · (½ 균등 + ½ 처음 스텝의 sgn·Δθ_in⁺ 정규화) — 기울기가 그 프레임에만 걸려 고르게 분배.
               O = mean_f relu(Δθ_t(f) − sgn·Δθ(f))² · (N−1)² (각속도 단위를 총각 단위로). (smoke: 앞쪽 가속·떨림 커서 기각)
               orb_mode="rotref" [R1125d]: 처음 걸린 스텝의 궤적 (C_in, R_in) 을 subject 중심 p(f) 의 수직축 둘레로 α(f) 만큼 더 돌린 목표 궤적
               C_ref = p + Rα(C_in − p), R_ref = Rα·R_in (c2w) 에 맞춘다: O = mean_f ‖C − C_ref‖²/S² + mean_f ‖R − R_ref‖_F².
               orb_mode="interval" [R1125e]: 첫 카메라부터 일정 간격 카메라 K+1 개 (f_0=0 … f_K=N−1) 로 구간 증분 Δθ_i = θ(f_{i+1}) − θ(f_i) 를 재고
               목표 Δθ_t,i = θ_t · (½/K + ½·처음 스텝의 구간 몫), O = Σ_i relu(Δθ_t,i − sgn·Δθ_i)² · K — 구간마다 따로 부족분만 민다 (끝 프레임만 X, 누적 X).
               α(f) = (θ_t/|θ_in| − 1)·sgn·θ_in(f) (누적각 비례 = 원래 속도 모양 그대로, |θ_in| < 5° 면 α = sgn·θ_t·f/(N−1)). 방향도 같이 돌려 look-at 구도 유지.
    기본값 (mode=mpgd, opt=norm, sched=const, stop=0, smooth=0, λ=0) 이면 R893 첫 판과 같은 동작."""
    import torch
    import torch.nn.functional as F_
    scenes = [bank.get(video_of(n)) for n in names]
    acc = lambda C: C[:, 2:] - 2 * C[:, 1:-1] + C[:, :-2]
    bshape = lambda g: (-1, *[1] * (g.dim() - 1))
    E0 = 0.02 ** 2
    nr1 = norm_reg is True or str(norm_reg) in ("1", "r1000")   # [R1000] 보정 걸음 판
    ja = str(norm_reg) == "joint_acc"                            # [R1003] joint 한 걸음 판
    subj = None
    if (lam_f > 0 or lam_orb > 0) and track_root:
        with _tm("subject_tracks"):
            subj = subject_tracks(track_root, names)

    orb_t = {}   # [R1125] 표본별 (sgn, θ_t) — 처음 걸린 스텝에서 고정

    def orb_theta(d):
        out = []
        for b, X in enumerate(subj):
            if X is None:
                out.append(d["C"][b].sum() * 0); continue
            Xt = torch.as_tensor(X, device=d["C"].device, dtype=d["C"].dtype); Tn = min(len(Xt), d["C"].shape[1])
            r = d["C"][b, :Tn] - Xt[:Tn]; up = -d["w2c"][b, 0, 1, :3].detach()          # 첫 카메라 up (OpenCV y 아래 → −y), world 좌표
            h = r - (r @ up)[:, None] * up[None]
            c = (h[1:] * h[:-1]).sum(-1); sn = (torch.cross(h[:-1], h[1:], dim=-1) * up).sum(-1)
            inc = torch.atan2(sn, c)
            out.append(torch.cat([inc.new_zeros(1), torch.cumsum(inc, 0)]) if orb_mode == "profile" else inc if orb_mode in ("velocity", "interval") else inc.sum())
        if orb_mode in ("profile", "velocity", "interval"):
            Tm = min(len(o) for o in out)
            return torch.stack([o[:Tm] for o in out])          # (B, T) 프레임별 누적각
        return torch.stack(out)

    def _rotref_target(d, b, X, tt):
        C = d["C"][b].detach(); Rw = d["w2c"][b, :, :3, :3].detach(); Tn = min(len(C), len(X)); C = C[:Tn]; Rc = Rw[:Tn].transpose(-1, -2)   # c2w 회전
        up = -Rw[0, 1, :3]; up = up / up.norm(); p = X[:Tn]
        r = C - p; h = r - (r @ up)[:, None] * up[None]
        inc = torch.atan2((torch.cross(h[:-1], h[1:], dim=-1) * up).sum(-1), (h[1:] * h[:-1]).sum(-1))
        cum = torch.cat([inc.new_zeros(1), torch.cumsum(inc, 0)]); t0 = float(cum[-1]); sg = 1.0 if t0 >= 0 else -1.0
        tgt = abs(t0) * float(str(orb_target)[1:]) if str(orb_target).startswith("x") else math.radians(float(orb_target))
        if abs(t0) > math.radians(5):
            al = (tgt / abs(t0) - 1.0) * cum
        else:
            al = sg * tgt * torch.linspace(0, 1, Tn, device=C.device, dtype=C.dtype)
        K = torch.tensor([[0, -up[2], up[1]], [up[2], 0, -up[0]], [-up[1], up[0], 0]], device=C.device, dtype=C.dtype)
        Ra = torch.eye(3, device=C.device, dtype=C.dtype)[None] + torch.sin(al)[:, None, None] * K[None] + (1 - torch.cos(al))[:, None, None] * (K @ K)[None]
        Cr = p + torch.einsum("fij,fj->fi", Ra, C - p); Rr = Ra @ Rc
        st("orb_theta0_deg_sum", math.degrees(abs(t0)))
        return Cr, Rr

    def orb_loss(d):
        if orb_mode == "rotref":
            out = []
            for b, X in enumerate(subj):
                if X is None:
                    out.append(d["C"][b].sum() * 0); continue
                Xt = torch.as_tensor(X, device=d["C"].device, dtype=d["C"].dtype)
                if b not in orb_t:
                    orb_t[b] = _rotref_target(d, b, Xt, None)
                Cr, Rr = orb_t[b]; Tn = len(Cr); Sb = scenes[b]["S"] if scenes[b] is not None else 1.0
                Rc = d["w2c"][b, :Tn, :3, :3].transpose(-1, -2)
                out.append(((d["C"][b, :Tn] - Cr) ** 2).sum(-1).mean() / Sb ** 2 + ((Rc - Rr) ** 2).sum((-1, -2)).mean())
            return torch.stack(out)
        th = orb_theta(d)
        if orb_mode == "interval":
            K = int(orb_k); n_ = th.shape[1] + 1
            idx = [round(i * (n_ - 1) / K) for i in range(K + 1)]
            cum = torch.cat([th.new_zeros(th.shape[0], 1), torch.cumsum(th, 1)], 1)
            seg = torch.stack([cum[:, idx[i + 1]] - cum[:, idx[i]] for i in range(K)], 1)     # (B, K)
            for b in range(th.shape[0]):
                if b not in orb_t:
                    sg_ = seg[b].detach(); t0 = float(sg_.sum()); sg = 1.0 if t0 >= 0 else -1.0
                    tt = abs(t0) * float(str(orb_target)[1:]) if str(orb_target).startswith("x") else math.radians(float(orb_target))
                    pos = (sg * sg_).clamp(min=0)
                    w_ = 0.5 / K + (0.5 * pos / pos.sum() if float(pos.sum()) > 1e-6 else 0.5 / K)
                    orb_t[b] = (sg, tt * w_); st("orb_theta0_deg_sum", math.degrees(abs(t0)))
            sg = torch.tensor([orb_t[b][0] for b in range(th.shape[0])], device=th.device, dtype=th.dtype).view(-1, 1)
            tt = torch.stack([orb_t[b][1] for b in range(th.shape[0])])
            return (torch.relu(tt - sg * seg) ** 2).sum(1) * K
        if orb_mode == "velocity":
            for b in range(th.shape[0]):
                if b not in orb_t:
                    inc = th[b].detach(); t0 = float(inc.sum()); sg = 1.0 if t0 >= 0 else -1.0
                    tt = abs(t0) * float(str(orb_target)[1:]) if str(orb_target).startswith("x") else math.radians(float(orb_target))
                    pos = (sg * inc).clamp(min=0); n_ = len(inc)
                    w_ = 0.5 / n_ + (0.5 * pos / pos.sum() if float(pos.sum()) > 1e-6 else 0.5 / n_)
                    orb_t[b] = (sg, tt * w_); st("orb_theta0_deg_sum", math.degrees(abs(t0)))
            sg = torch.tensor([orb_t[b][0] for b in range(th.shape[0])], device=th.device, dtype=th.dtype).view(-1, 1)
            tt = torch.stack([orb_t[b][1] for b in range(th.shape[0])])
            return (torch.relu(tt - sg * th) ** 2).mean(1) * (th.shape[1] ** 2)
        if orb_mode == "profile":
            for b in range(th.shape[0]):
                if b not in orb_t:
                    cum = th[b].detach(); t0 = float(cum[-1]); sg = 1.0 if t0 >= 0 else -1.0
                    tt = abs(t0) * float(str(orb_target)[1:]) if str(orb_target).startswith("x") else math.radians(float(orb_target))
                    ramp = torch.linspace(0, 1, len(cum), device=cum.device, dtype=cum.dtype)
                    shape = (sg * cum / abs(t0)).clamp(min=0) if abs(t0) > math.radians(5) else ramp
                    orb_t[b] = (sg, tt * shape); st("orb_theta0_deg_sum", math.degrees(abs(t0)))
            sg = torch.tensor([orb_t[b][0] for b in range(th.shape[0])], device=th.device, dtype=th.dtype).view(-1, 1)
            tt = torch.stack([orb_t[b][1] for b in range(th.shape[0])])
            return (torch.relu(tt - sg * th) ** 2).mean(1)
        for b in range(len(th)):
            if b not in orb_t:
                t0 = float(th[b].detach()); sg = 1.0 if t0 >= 0 else -1.0
                tt = abs(t0) * float(str(orb_target)[1:]) if str(orb_target).startswith("x") else math.radians(float(orb_target))
                orb_t[b] = (sg, tt); st("orb_theta0_deg_sum", math.degrees(abs(t0)))
        sg = torch.tensor([orb_t[b][0] for b in range(len(th))], device=th.device, dtype=th.dtype)
        tt = torch.tensor([orb_t[b][1] for b in range(len(th))], device=th.device, dtype=th.dtype)
        return torch.relu(tt - sg * th) ** 2

    def coll(d):
        C = d["C"]
        return torch.stack([scene_loss(C[b] / o["S"], o, terms, unknown=unknown, **kw).sum() if o is not None else C[b].sum() * 0
                            for b, o in enumerate(scenes)])

    def framing(d):
        out = []
        for b, X in enumerate(subj):
            if X is None or scenes[b] is None:
                out.append(d["C"][b].sum() * 0); continue
            Xt = torch.as_tensor(X, device=d["C"].device)
            Tn = min(len(Xt), d["w2c"].shape[1])
            pc = torch.einsum("tij,tj->ti", d["w2c"][b, :Tn, :3, :3], Xt[:Tn]) + d["w2c"][b, :Tn, :3, 3]
            z = pc[:, 2]; zc = z.clamp(min=1e-6)
            u = d["fx"][b, :Tn] * pc[:, 0] / zc / (d["W"][b] / 2); v = d["fy"][b, :Tn] * pc[:, 1] / zc / (d["H"][b] / 2)
            out.append((torch.relu(u.abs() - frame_box) ** 2 + torch.relu(v.abs() - frame_box) ** 2).sum()
                       + (torch.relu(0.05 - z / scenes[b]["S"]) ** 2).sum() * 100)
        return torch.stack(out)

    def target(P, act):
        """[struct] 충돌 표본의 목표 위치 궤적 (B,Tp,3) — shrink / timewarp (위치 공간 E 로 축/β 선택)."""
        out = P.clone()
        for b, o in enumerate(scenes):
            if o is None or not bool(act[b]):
                continue
            p = P[b]
            if struct == "shrink":
                cands = [p[:1] + s_ * (p - p[:1]) for s_ in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0)]
            else:
                hit = (scene_loss(p / o["S"], o, terms, unknown=unknown, **kw) > 0).float()
                hit = F_.max_pool1d(hit[None, None], 5, 1, 2)[0, 0]          # ±2 프레임 확장
                cands = []
                for beta in (0.0, 0.25, 0.5, 0.75, 1.0):
                    phi = torch.cat([hit.new_zeros(1), torch.cumsum(1 - beta * hit[:-1], 0)])      # φ(t) ≤ t
                    i0 = phi.floor().long().clamp(max=len(p) - 1); i1 = (i0 + 1).clamp(max=len(p) - 1); fr = (phi - i0).view(-1, 1)
                    cands.append(p[i0] * (1 - fr) + p[i1] * fr)
            Es = [float(scene_loss(c / o["S"], o, terms, unknown=unknown, **kw).sum()) for c in cands]
            j = next((k for k, e in enumerate(Es) if e <= 0), int(np.argmin(Es)))
            out[b] = cands[j]; st(f"{struct}_pick_{j}", 1)
        return out

    def active(i, n):
        if window == "first":                      # [R917] 초반 k 스텝 (0 ≤ i < k) 에만
            return i < k_last
        return n - k_last <= i < n - stop

    def scale(i, n):
        if window == "first":
            return 1.0 if sched == "const" else (k_last - i) / max(k_last, 1)
        return 1.0 if sched == "const" else (i - (n - k_last) + 1) / max(k_last - stop, 1)

    def st(key, v):
        if stats is not None:
            stats[key] = stats.get(key, 0) + v

    def extra(x, d):   # energy·dps 의 reg (λ_p prior · λ_f framing), 표본별
        r = torch.zeros(x.shape[0], device=x.device)
        if lam_p > 0:
            r = r + lam_p * x.flatten(1).pow(2).sum(1)
        if subj is not None:
            r = r + lam_f * framing(d)
        return r

    class Guide:
        needs_xt = mode == "dps"

        def __call__(self, x0, i, n, x_t=None, v=None, tau=None):
            if not active(i, n):
                return None
            with _tm("guide_total"):
                return self._call(x0, i, n, x_t=x_t, v=v, tau=tau)

        def _call(self, x0, i, n, x_t=None, v=None, tau=None):
            ww = w * scale(i, n)
            if mode == "energy":
                with torch.enable_grad():
                    xr = x0.detach().clone().requires_grad_(True); d = decode_fn(xr); Lv = coll(d)
                    act = Lv.detach() > 0
                    if not act.any():
                        return None
                    gr, = torch.autograd.grad((Lv + extra(xr, d)).sum(), xr)
                gr = gr * act.float().view(bshape(gr))
                st("steps", int(act.sum())); st("gnorm_sum", float(gr.flatten(1).norm(dim=1).sum()))
                if lam_z > 0:   # 근접 선형화: argmin_x ⟨∇J/e0, x−x0⟩ + λ_z‖x−x0‖² = x0 − ∇J/(2 λ_z e0), 세기 w·τ (velocity 에 τ 배로 더하는 꼴)
                    x1 = (x0 - ww * tau * gr / (2 * lam_z * E0)).detach()
                else:
                    x1 = (x0 - ww * tau * tau * gr).detach()
                if lam_vel > 0 or lam_rotvel > 0:   # [R925] single-step 에선 '입력 유지' reg 의 기울기가 x0 에서 0 → 충돌 한 걸음 뒤 x1 에서 속도 보정 한 걸음
                    C_in = d["C"].detach(); R_in_ = d["w2c"][..., :3, :3].detach()
                    Sv = torch.tensor([o["S"] if o is not None else 1.0 for o in scenes], device=x0.device).view(-1, 1, 1)
                    with torch.enable_grad():
                        xr = x1.clone().requires_grad_(True); d1 = decode_fn(xr); Rg = 0
                        if lam_vel > 0:
                            Rg = Rg + lam_vel * ((((d1["C"][:, 1:] - d1["C"][:, :-1]) - (C_in[:, 1:] - C_in[:, :-1])) / Sv) ** 2).flatten(1).sum(1) / E0
                        if lam_rotvel > 0:
                            Rw = d1["w2c"][..., :3, :3]
                            Rg = Rg + lam_rotvel * ((Rw[:, 1:] @ Rw[:, :-1].transpose(-1, -2) - R_in_[:, 1:] @ R_in_[:, :-1].transpose(-1, -2)) ** 2).flatten(1).sum(1)
                        g2, = torch.autograd.grad(Rg.sum(), xr)
                    g2 = g2 * act.float().view(bshape(g2))
                    x1 = (x1 - ww * tau * g2 / (2 * max(lam_z, 1e-8))).detach() if lam_z > 0 else (x1 - ww * tau * tau * g2 * E0).detach()
                return x1
            x_in = x0.detach().clone(); x = x_in.clone()
            A0 = None
            if smooth > 0:
                with torch.no_grad():
                    A0 = acc(decode_fn(x_in)["C"])
            Sv = torch.tensor([o["S"] if o is not None else 1.0 for o in scenes], device=x.device).view(-1, 1, 1)
            if opt == "prox":
                with torch.no_grad():
                    d_in = decode_fn(x_in); act = coll(d_in) > 0
                if not act.any():
                    return None
                m = act.float().view(bshape(x))
                P_in = d_in["C"]; R_in = d_in["w2c"][..., :3, :3]; V_in = P_in[:, 1:] - P_in[:, :-1]
                tgt = target(P_in, act) if struct in ("shrink", "timewarp") else None
                xv = x_in.clone().requires_grad_(True); o_ = torch.optim.Adam([xv], lr=ww)
                n_it = iters + (final_iters if i == n - 1 else 0)          # [final_iters] 마지막 스텝은 더 돌리고, 충돌 항이 전부 0 이면 멈춘다
                for it_ in range(n_it):
                    with torch.enable_grad():
                        xm = x_in + (xv - x_in) * m                       # 충돌 없는 표본은 그대로
                        with _tm("decode"):
                            d = decode_fn(xm)
                        if it_ >= iters and tgt is None and struct != "antimotion" and not bool((coll(d).detach()[act] > 0).any()):
                            break
                        if tgt is not None:
                            J = (((d["C"] - tgt) / Sv) ** 2).flatten(1).sum(1) / E0 + ((d["w2c"][..., :3, :3] - R_in) ** 2).flatten(1).sum(1) / 0.01
                        elif struct == "antimotion":
                            Cg = d["C"].detach().requires_grad_(True)
                            gp, = torch.autograd.grad(coll({**d, "C": Cg}).sum(), Cg)
                            u = torch.cat([V_in[:, :1], V_in], 1); u = u / u.norm(dim=-1, keepdim=True).clamp(min=1e-9)
                            gu = (gp * u).sum(-1, keepdim=True); gp = torch.relu(gu) * u      # 하강 방향 −g' = 뒤로 (−u) 성분만
                            J = (gp.detach() * d["C"]).flatten(1).sum(1) / E0
                        else:
                            J = coll(d) / E0
                        J = J + lam_z * (xm - x_in).flatten(1).pow(2).sum(1)
                        if lam_rot > 0:   # 충돌은 위치만의 함수 — 회전은 들어온 x0 의 것을 유지 (Σ‖R−R_in‖_F²)
                            J = J + lam_rot * ((d["w2c"][..., :3, :3] - R_in) ** 2).flatten(1).sum(1)
                        if lam_rotvel > 0:   # [R916] 회전 속도 유지: 프레임 간 상대 회전 R_{t+1}R_tᵀ 를 들어온 x0 의 것과 맞춘다 (Σ‖ΔR−ΔR_in‖_F², 절대 방향은 자유)
                            Rw = d["w2c"][..., :3, :3]
                            dR = Rw[:, 1:] @ Rw[:, :-1].transpose(-1, -2); dR_in = R_in[:, 1:] @ R_in[:, :-1].transpose(-1, -2)
                            J = J + lam_rotvel * ((dR - dR_in) ** 2).flatten(1).sum(1)
                        if lam_vel > 0:
                            J = J + lam_vel * (((d["C"][:, 1:] - d["C"][:, :-1] - V_in) / Sv) ** 2).flatten(1).sum(1) / E0
                        if lam_p > 0:
                            J = J + lam_p * (xm.flatten(1).pow(2).sum(1) - x_in.flatten(1).pow(2).sum(1))
                        if A0 is not None:
                            J = J + smooth * (((acc(d["C"]) - A0) / Sv) ** 2).flatten(1).sum(1) / E0
                        if subj is not None:
                            J = J + lam_f * framing(d) / E0
                        if ja:   # [camsteer Adam] prox + norm_reg=joint_acc: norm 판 joint J 와 같은 절대 가속도 reg 를 같은 상대 가중 (÷E0) 으로 더하고,
                            #        𝒥_coll = 0 이 된 표본은 그 자리에서 멈춘다 (live 마스크, 다시 안 움직임). 전부 멈추면 종료. 예전 prox (ja 아님) 는 그대로.
                            Vp = d["C"][:, 1:] - d["C"][:, :-1]; Rw_ = d["w2c"][..., :3, :3]; dR_ = Rw_[:, 1:] @ Rw_[:, :-1].transpose(-1, -2)
                            J = J + (lam_vacc * (((Vp[:, 1:] - Vp[:, :-1]) / Sv) ** 2).flatten(1).sum(1) + lam_wacc * ((dR_[:, 1:] - dR_[:, :-1]) ** 2).flatten(1).sum(1)) / E0
                            live = (live if it_ else act.clone()) & (coll(d).detach() > 0)
                            if not bool(live.any()):
                                break
                        with _tm("backward"):
                            o_.zero_grad(); J.sum().backward()
                        if it_ == 0:   # 첫 반복의 기울기 노름 (충돌 표본 합) — 계측용
                            st("gnorm_sum", float(xv.grad.flatten(1).norm(dim=1)[act].sum()))
                        with _tm("update"):
                            if ja:
                                x_prev = xv.detach().clone(); o_.step()
                                with torch.no_grad():
                                    xv.copy_(torch.where(live.view(bshape(xv)), xv, x_prev))
                            else:
                                o_.step()
                st("steps", int(act.sum()) * (it_ + 1))
                return (x_in + (xv.detach() - x_in) * m).detach()
            for _ in range(iters):
                with torch.enable_grad():
                    xr = x.requires_grad_(True)
                    with _tm("decode"):
                        d = decode_fn(xr)
                    with _tm("loss_coll"):
                        Lv = coll(d)
                        if lam_orb > 0 and subj is not None:   # [R1125] orbit 부족분도 같은 '위반' 으로 (활성 마스크·joint reg 공유)
                            Lv = Lv + lam_orb * orb_loss(d)
                    if not (Lv.detach() > 0).any():
                        break
                    _lt = _tm("loss_reg"); _lt.__enter__()
                    Lt = Lv.sum()
                    if A0 is not None:
                        Lt = Lt + smooth * (((acc(d["C"]) - A0) / Sv) ** 2).sum()
                    if nr1 and subj is not None:   # [R1000] framing 을 정규화 전 J 에 (충돌 표본만)
                        Lt = Lt + (lam_f * framing(d) * (Lv.detach() > 0).float()).sum()
                    if ja:   # [R1003] joint J: 충돌 + framing + 절대 위치·회전 가속도 (충돌 표본만)
                        mk = (Lv.detach() > 0).float(); Cc = d["C"]; Vp = Cc[:, 1:] - Cc[:, :-1]
                        ap = (((Vp[:, 1:] - Vp[:, :-1]) / Sv) ** 2).flatten(1).sum(1)
                        Rw = d["w2c"][..., :3, :3]; dR = Rw[:, 1:] @ Rw[:, :-1].transpose(-1, -2)
                        aw = ((dR[:, 1:] - dR[:, :-1]) ** 2).flatten(1).sum(1)
                        fr = framing(d) if subj is not None else None
                        _lt.__exit__(); _lt = _tm("loss_reg")
                        if stats is not None and not _NO_SG:   # 항별 단위 기울기 노름 (λ 보정 근거). [timing-v2] env LCV_CG_NO_STATS_GRAD=1 이면 건너뜀 (결과 궤적 불변, 미설정 = 예전 그대로)
                          with _tm("stats_grad"):
                            idx = mk.bool()
                            for key, term in (("ja_gc", Lv), ("ja_gv", ap), ("ja_gw", aw), ("ja_gf", fr)):
                                if term is None:
                                    continue
                                gg, = torch.autograd.grad(term.sum(), xr, retain_graph=True)
                                stats.setdefault(key, []).extend(gg.flatten(1).norm(dim=1)[idx].tolist())
                        _lt.__enter__()
                        Lt = Lt + (mk * (lam_vacc * ap + lam_wacc * aw + (lam_f * fr if fr is not None else 0))).sum()
                    _lt.__exit__()
                    with _tm("backward"):
                        gr, = torch.autograd.grad(Lt, xr)
                with _tm("update"):
                    nrm = gr.flatten(1).norm(dim=1).clamp(min=1e-12).view(bshape(gr))
                    act = (Lv.detach() > 0).float().view(bshape(gr))
                    x = (x - ww * act * gr / nrm).detach()
                if nr1 and (lam_vel > 0 or lam_rotvel > 0):   # [R1000] energy 와 같은 속도 reg 보정 한 걸음, 보폭 η = w/‖∇J‖
                    C_in = d["C"].detach(); R_in_ = d["w2c"][..., :3, :3].detach()
                    with torch.enable_grad():
                        xr = x.clone().requires_grad_(True); d1 = decode_fn(xr); Rg = 0
                        if lam_vel > 0:
                            Rg = Rg + lam_vel * ((((d1["C"][:, 1:] - d1["C"][:, :-1]) - (C_in[:, 1:] - C_in[:, :-1])) / Sv) ** 2).flatten(1).sum(1) / E0
                        if lam_rotvel > 0:
                            Rw = d1["w2c"][..., :3, :3]
                            Rg = Rg + lam_rotvel * ((Rw[:, 1:] @ Rw[:, :-1].transpose(-1, -2) - R_in_[:, 1:] @ R_in_[:, :-1].transpose(-1, -2)) ** 2).flatten(1).sum(1)
                        g2, = torch.autograd.grad(Rg.sum(), xr)
                    dx = act * (ww / nrm) * E0 * g2
                    dn = dx.flatten(1).norm(dim=1).view(bshape(dx))
                    dx = dx * torch.clamp(ww / dn.clamp(min=1e-12), max=1.0)
                    st("reg_clip", int((dn.flatten() > ww).sum())); st("reg_dx_sum", float(dn.sum()))
                    x = (x - dx).detach()
                st("steps", int(act.sum()))
            return x

        def dps(self, model_fn, x_t, tau, dtau, i, n):
            """[C1] Euler 스텝까지 끝낸 x_{t'} 를 돌려준다 (guidance 구간 밖이면 None → 호출부가 평소대로)."""
            if not active(i, n):
                return None
            ww = w * scale(i, n)
            with torch.enable_grad():
                xr = x_t.detach().clone().requires_grad_(True)
                v = model_fn(xr)
                x0 = xr - tau * v
                d = decode_fn(x0); Lv = coll(d)
                act = (Lv.detach() > 0)
                g = torch.autograd.grad((Lv + extra(x0, d)).sum(), xr)[0] if act.any() else None
            x_next = (x_t + dtau * v.detach())
            if g is not None:
                nrm = g.flatten(1).norm(dim=1).clamp(min=1e-12).view(bshape(g))
                step = g / (2 * lam_z * E0) if lam_z > 0 else g / nrm      # λ_z > 0: 근접 선형화 보폭 (정규화 없음)
                x_next = x_next - ww * act.float().view(bshape(g)) * step
                st("steps", int(act.sum()))
            return x_next.detach()
    return Guide()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["build"])
    ap.add_argument("--entries", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--pool", type=int, default=4)
    # [gj3 rc/cs] PARTS (v6·tru) 밖 코퍼스: --graph_root <B>/graph --eval_data <B>/eval [--esdf_cache <pred_collision_rate build_cache 출력>]. 비우면 예전 그대로 PARTS
    ap.add_argument("--graph_root", default=None); ap.add_argument("--eval_data", default=None); ap.add_argument("--esdf_cache", default=None)
    build_main(ap.parse_args())
