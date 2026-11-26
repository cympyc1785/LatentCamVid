"""(ms5) 이 코드가 답하는 질문: v6 test 6,027 에서 생성 모델 5 arm 을 seed 5 개 ({42,0,1,2,3}) 로 돌리면 지표 mean ± std 와 seed 간 diversity 는 얼마인가?
사용자 11-13 확정. 기존 결과는 재사용 (Ours·E.T. = seed 42, GenDoP 두 arm = seed 0), 나머지 4 seed 만 새로 생성.
arm (기존 드라이버를 _load 해서 seed·출력 폴더만 바꿔 끼운다, 기본 동작은 각 드라이버에 옵션 분기로만 추가):
  ours     Ours (T+S+G, guidance 없음) — eval_meta argv 그대로 + --sample-seed · --out · test_seg_list=v6 샤드 · --batch-size · --noise-per-entry (샤드·batch 무관 x_T)
  et_rel   E.T. release tag (r960 infer_et/build_et, 문장 = tagtext_r10m concise = r960 et_rel_tagllm 과 같은 문장 6,027/6,027 확인)
  et_ss300 E.T. A+OBB scene-scale ep300 (etss300 st_infer, --seed 분기)
  gd_rel   GenDoP release tag (r820 gendop(seed=) → r960 adapt_gd · build_gd)
  gdv54    GenDoP 영상 CineSync ep50 (gdv54 gd(seed=, do=))
  pm3      [11-13] VLM+MathPreset (혼합판 PresetMath3: R943 mgen R943_MODE=knob · 예측 = tmp/r981/pred_vlmvid_r1def_s<seed>.jsonl, 목록 밖 → 정지)
           → tmp/r943/eval/PresetMath3_vlm_ms<seed> (기존 PresetMath3_vlm 은 안 건드림). CPU 생성, 결정적 → seed 차이 = VLM preset 선택 차이만
  vlmfit   [11-13] VLM+fitting (참고행, R1002 v6 경로: 맞은 preset = GT 카메라 · 틀린 preset = 뱅크 fit (limited 는 마지막 카메라) · 목록 밖/fit 실패 = TrackHold)
           예측 = 같은 pred_vlmvid_r1def_s<seed>.jsonl. camera_generation/pipelines/r1002/run.py --pred_file · --tag ms<seed> 분기 → tmp/r1002/eval/VLMFit_r1002_ms<seed>.
           기존 r3_once 판이 이미 fit 한 (영상, anchor, preset) 은 재사용, 새 조합만 공유 세대 hole_bank_r1002v_vlm_ms (단계 vbank) → 실패 재fit hole_bank_r1002vfix_vlm_ms (단계 vfix)
  ref 행  gt (pred = ref) · srccam (tmp/camsteer/srccam_full/eval) — seed "ref" 하나, diversity 없음
단계 (--stage 쉼표): vbank · vfix ([11-13] vlmfit 뱅크) · pvar ([11-13] VLM preset seed 간 변동 → vlm_preset_variance.csv, CPU) · prep · infer (--part i --nparts n) · merge · score · inview (--part, 큐에 안 올림) · div · table · collide · clean
출력: tmp/ms5/<arm>/s<seed>/{eval,score,res,boxsif} · results/20261113_multiseed_v6/
사용: python camera_generation/pipelines/ms5/run.py --arm ours --seed 1 --stage infer --part 0 --nparts 3 --gpu 0 [--limit 30 = smoke: tmp/ms5/smoke/ 아래로만]"""
import argparse, csv, glob, importlib.util, json, os, shutil, subprocess, sys, time
import numpy as np
sys.path.insert(0, "/data1/cympyc1785/LatentCamVid/camera_generation/latentcam/scripts/eval"); import evsrc as _E   # [11-14] 기본 = 매니페스트 (LCV_NOLINK=0 이면 예전 symlink)

R = "/data1/cympyc1785/LatentCamVid"; M = f"{R}/tmp/ms5"; DS = f"{R}/camera_generation/dataset"; LC = f"{R}/camera_generation/latentcam"
sys.path.insert(0, f"{DS}/cinesync"); import cs_paths as CSP   # [11-26] CineSync 이전 경로표
DL = "/data1/cympyc1785/data/DynPose-LBM"; C6 = CSP.CORPUS; V6 = f"{C6}/seg_list_dynpose_test_v6.txt"
PG, PV, PL = (f"/data1/cympyc1785/miniconda3/envs/{e}/bin/python" for e in ("GenDoP", "vista4d", "latentcam"))
OUT = f"{R}/results/20261113_multiseed_v6"
RUN = "20261109_223712_dsv6only_vlm_nodyn_nodrop_TSG_molmo2_l21_noprobe_fm_vaeCrepenclin_zstd_track3d_box3d_mmdit_dense_dp_trackxattn_oc"
OURS42 = f"{LC}/eval_my/{RUN}__last__seed42__v6full_vlm"
def _seeds():   # [11-14 사용자 확정] 기본 seed 3 개 (42,0,1) — --seeds 42,0,1,2,3 이면 5 개 (예전)
    v = sys.argv[sys.argv.index("--seeds") + 1] if "--seeds" in sys.argv else "42,0,1"
    return [int(x) for x in v.split(",")]


SEEDS = _seeds()
ARMS = ["ours", "et_rel", "et_ss300", "gd_rel", "gdv54", "pm3", "vlmfit"]; REFS = ["gt", "srccam"]
LABEL = {"ours": "Ours (T+S+G)", "et_rel": "E.T. release (tag)", "et_ss300": "E.T. CineSync A+OBB ss ep300", "gd_rel": "GenDoP release (tag)",
         "gdv54": "GenDoP 영상 CineSync ep50", "pm3": "VLM+MathPreset (PresetMath3, VLM r1def)",
         "vlmfit": "VLM+fitting (참고행: 맞은 preset = GT 카메라, VLM r1def)", "gt": "GT camera", "srccam": "Source camera"}
# [11-13] gd_rel s0 도 같은 식 (pred = r960 gendop_rel_tagllm). et_rel s42 = tmp/ms5/et_rel/s42/eval (pred = r960 et_rel_tagllm, 거기엔 pred 만 있어 ref·caption 은 s0 와 같은 r844 링크)
EXIST = {("ours", 42): OURS42, ("et_rel", 42): f"{R}/tmp/ms5/et_rel/s42/eval", ("et_ss300", 42): f"{R}/tmp/etss300/v6/eval/et_ft_raw",
         ("gd_rel", 0): f"{R}/tmp/ms5/gd_rel/s0/eval", ("gdv54", 0): f"{R}/tmp/gdv54/v6/eval/gdv54", ("srccam", "ref"): f"{R}/tmp/camsteer/srccam_full/eval"}
PM3_PRED = f"{R}/tmp/r981/pred_vlmvid_r1def_s{{}}.jsonl"   # [11-13] camera_generation/pipelines/r1002/vlm_multiseed_job.sh (R981_NAME=vlmvid_r1def R981_SEED=<s>, rules 1 · temperature 서버 기본)
TXT = f"{M}/text_tagllm"            # tagtext_r10m prompts_tagtext.json[k].prompt_camera_with_scene_video.concise (eval 모양)
SUB1000 = f"{OUT}/sif_subset1000.txt"; OC = f"{R}/tmp/r891/entries_oc_v6test.txt"
INV_ENTS = OC   # [11-13 사용자 확정] SiF visible = subject-centric 전체 3,515 (subset1000 아님)
# [11-13] 이미 전체 SiF visible 이 있는 행 (SOTA 표 행의 inview rows, 같은 pred·같은 3,515 entries, ref = OURS42) 재사용 — (rows.csv glob, arm 라벨)
INV_REUSE = {("ours", 42): (f"{R}/tmp/r948/inview_sota_[AB]/rows.csv", "Ours_TSG"), ("et_rel", 42): (f"{R}/tmp/r960/inviewllm/rows.csv", "et_rel_tagllm"),
             ("gd_rel", 0): (f"{R}/tmp/r960/inviewllm/rows.csv", "gendop_rel_tagllm"), ("et_ss300", 42): (f"{R}/tmp/etss300/v6/inv/c*/rows.csv", "ET_Abox_ss300"),
             ("gdv54", 0): (f"{R}/tmp/gdv54/v6/inv/c*/rows.csv", "GenDoP_video_gdv54")}
INV_NP = 3   # arm-seed 당 조각 수
OURS_BS = 32                        # smoke 실측으로 정함 (8 → 32, --noise-per-entry 라 batch 무관 확인)
a = None
INV_T = os.environ.get("LCV_INV_THREADS", "12")   # [11-15 가속] SiF inview 의 CPU 단계 (점군 굽기) 스레드 4 → 12 (서버 124 코어, load ~22)


# ------------------------------------------------------------------ 경로
def base(arm=None, seed=None):
    arm = arm or a.arm; seed = a.seed if seed is None else seed
    return f"{M}/smoke/{arm}/s{seed}" if a.limit else f"{M}/{arm}/s{seed}"


def ev(arm=None, seed=None):
    arm = arm or a.arm; seed = a.seed if seed is None else seed
    if (arm, seed) in EXIST and not a.limit:
        return EXIST[(arm, seed)]
    if arm == "pm3":   # [11-13] R943 mgen 출력 폴더 (smoke 는 _smk 접미사)
        return f"{R}/tmp/r943/eval/{pm3_name(seed)}"
    if arm == "vlmfit":   # [11-13] R1002 llmfit 출력 폴더 (smoke 없음)
        return f"{R1002}/eval/VLMFit_r1002_ms{seed}"
    return f"{base(arm, seed)}/eval/et_ft_raw" if arm == "et_ss300" else f"{base(arm, seed)}/eval"


def pm3_name(seed):
    return f"PresetMath3_vlm_ms{seed}{'_smk' if a.limit else ''}"


def lab(arm=None, seed=None):
    arm = arm or a.arm; seed = a.seed if seed is None else seed
    return f"{'smk_' if a.limit else ''}{arm}_s{seed}"


def tagname(arm=None, seed=None):   # r931 tagclatr 이름 — ms5 접두사로 기존 캐시와 안 겹치게
    return f"ms5{'smk' if a.limit else ''}_{arm or a.arm}_s{a.seed if seed is None else seed}"


def seeds_of(arm):
    return ["ref"] if arm in REFS else SEEDS


def log(m):
    m = time.strftime("[%m-%d %H:%M] ") + f"[{a.arm} s{a.seed}{' smoke' if a.limit else ''}] " + str(m); print(m, flush=True)
    open(f"{M}/run.out", "a").write(m + "\n")


def sh(tag, cmd, cwd=DS, env=None, gpu=True):
    os.makedirs(f"{M}/logs", exist_ok=True); t0 = time.time()
    lf = f"{M}/logs/{lab()}{'' if a.nparts == 1 else f'_p{a.part}'}_{tag}.log"; log(f"start {tag} GPU {a.gpu}")
    e = {**os.environ, "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "OMP_NUM_THREADS": "4", **({"CUDA_VISIBLE_DEVICES": a.gpu} if gpu else {}), **(env or {})}
    rc = subprocess.call(cmd, cwd=cwd, env=e, stdout=open(lf, "w"), stderr=subprocess.STDOUT)
    log(f"{tag} rc={rc} {time.time() - t0:.0f}s")
    if rc:
        raise SystemExit(f"{tag} 실패 → {lf}")


def _load(name, path):   # = camera_generation/pipelines/gdv54/run.py _load (__main__ 블록 제외)
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp)
    exec(compile(open(path).read().split('\nif __name__ == "__main__":')[0], path, "exec"), m.__dict__); return m


def v6_lines():
    sys.path.insert(0, "/data1/cympyc1785/LatentCamVid/camera_generation/dataset/cinesync"); import source as _CS   # [11-14] 기본 = CineSync splits/v6_test (줄 순서까지 같음), LCV_DATA_SRC=legacy 면 예전 목록
    return [l.strip() for l in open(_CS.seg_file("v6_test") if _CS.use() else V6) if l.strip()]


def shard_file():
    """v6 6,027 줄 → nparts 조각 중 part 번째 (줄 순서 i::n). smoke 는 앞 limit 줄만."""
    ls = v6_lines()[: a.limit] if a.limit else v6_lines()
    os.makedirs(f"{M}/shards", exist_ok=True)
    f = f"{M}/shards/v6{'_smk%d' % a.limit if a.limit else ''}_p{a.part}of{a.nparts}.txt"
    if not os.path.isfile(f):
        open(f, "w").write("\n".join(ls[a.part:: a.nparts]) + "\n")
    return f


def write_valid(d):
    ns = sorted(os.path.basename(x)[:-len("_transforms_pred.json")] for x in glob.glob(f"{d}/test/*_transforms_pred.json"))
    open(f"{d}/test_valid.txt", "w").write("\n".join(ns) + "\n"); return len(ns)


# ------------------------------------------------------------------ prep (CPU, 한 번)
def st_prep():
    os.makedirs(f"{TXT}/test", exist_ok=True); os.makedirs(OUT, exist_ok=True); c = {}; n = 0
    for l in v6_lines():
        _, v, k = l.split("/"); q = f"{TXT}/test/dynpose_{v}_{k}_caption.json"
        if os.path.isfile(q):
            continue
        if v not in c:
            c[v] = json.load(open(f"{DL}/tagtext_r10m/dynpose/{v}/da3/prompts_tagtext.json"))
        json.dump({"Concise Interaction": c[v][k]["prompt_camera_with_scene_video"]["concise"]}, open(q, "w")); n += 1
    log(f"prep text_tagllm 새로 {n} (총 {len(os.listdir(f'{TXT}/test'))})")
    if not os.path.isfile(SUB1000):
        oc = [x for x in open(OC).read().split() if x]; rng = np.random.default_rng(0)
        sub = sorted(rng.choice(oc, 1000, replace=False).tolist()); open(SUB1000, "w").write("\n".join(sub) + "\n")
        log(f"prep SiF visible subset {len(sub)}/{len(oc)} (numpy default_rng(0).choice) → {SUB1000}")
    g = f"{M}/gt/sref/eval"   # GT camera 행: pred = ref (Ours seed42 v6 의 ref·caption 링크)
    if not os.path.isfile(f"{g}/test_valid.txt"):
        os.makedirs(f"{g}/test", exist_ok=True)
        for l in v6_lines():
            _, v, k = l.split("/"); nm = f"dynpose_{v}_{k}"; src = os.path.realpath(f"{OURS42}/test/{nm}_transforms_ref.json")
            for suf, s in (("_transforms_pred.json", src), ("_transforms_ref.json", src), ("_caption.json", os.path.realpath(f"{OURS42}/test/{nm}_caption.json"))):
                if _E.nolink():
                    _E.put(g, nm, suf, s)
                elif not os.path.lexists(f"{g}/test/{nm}{suf}"):
                    os.symlink(s, f"{g}/test/{nm}{suf}")
        if _E.nolink():
            ns_ = [f"dynpose_{l.split('/')[1]}_{l.split('/')[2]}" for l in v6_lines()]; _E.flush(g, ns_); log(f"prep GT eval (매니페스트) {len(ns_)} → {g}")
        else:
            log(f"prep GT eval {write_valid(g)} → {g}")


# ------------------------------------------------------------------ infer
def infer_ours():
    meta = json.load(open(f"{OURS42}/eval_meta.json")); argv = list(meta["argv"][1:]); out = f"{base()}/p{a.part}"
    def setv(flag, val):
        i = argv.index(flag); argv[i + 1] = val
    setv("--sample-seed", str(a.seed)); setv("--out", out); setv("--gpu", a.gpu)
    argv = [x if not x.startswith("test_seg_list=") else f"test_seg_list={shard_file()}" for x in argv]
    argv += ["--batch-size", str(a.bs or OURS_BS), "--noise-per-entry"]
    os.makedirs(base(), exist_ok=True)
    sh("infer", [PL, "-u", "scripts/eval_testset.py", *argv], cwd=LC, gpu=False)   # --gpu 가 CUDA_VISIBLE_DEVICES 를 정한다


def infer_et_rel():
    R9 = _load("r960", f"{R}/camera_generation/pipelines/r960/run.py"); R9.sh = lambda tag, cmd, cwd=R, env=None: sh(tag, cmd, cwd, env); R9.log = log
    R9.TXT = TXT; R9.ET_SEED = str(a.seed); R9.PRED_ET = f"{base()}/pred"; R9.SPLIT_V6 = shard_file()
    R9.EV = {**R9.EV, "et": ev()}
    R9.infer_et(a)
    if a.nparts == 1:   # 샤드면 merge 단계에서
        R9.build_et(a)


def infer_et_ss300():
    ES = _load("etss300", f"{R}/camera_generation/pipelines/etss300/run.py"); ES.a = argparse.Namespace(set="v6", tagx="", gpu=a.gpu, seed=a.seed, limit=0)
    ES.D = lambda *x: os.path.join(base(), *x); ES.sh = lambda tag, cmd, cwd=DS, env=None: sh(tag, cmd, cwd, env); ES.log = log
    ES.st_infer()   # 데이터 폴더 (et_dynpose_v6only_vlm_test_Abox_ss) 6,027 전량 — 샤드 없음 (실측 296 s)


def infer_gd_rel():
    os.environ["R820_W"] = f"{base()}/w820"; os.environ["R820_SA"] = shard_file()
    R8 = _load("r820", f"{R}/camera_generation/pipelines/r820/run.py"); R8.TXT = TXT; R8.sh = lambda tag, cmd, gpu, env=None: sh(tag, cmd, DS, env)
    R8.gendop(a.gpu, seed=a.seed)   # → <base>/w820/pred_gendop (샤드끼리 같은 폴더, 세그 npz 단위)


def infer_gdv54():
    GD = _load("gdv54", f"{R}/camera_generation/pipelines/gdv54/run.py"); GD.sh = lambda tag, cmd, cwd=DS, env=None: sh(tag, cmd, cwd, env)
    GD.gd(shard_file(), f"{GD.W820}/gendop/text_motion", f"{GD.W820}/text_vlmfin", f"{GD.W820}/gendop/rgbd", GD.CACHE0, GD.REF_V6, f"{C6}/dynpose",
          f"{base()}/pred", ev(), seed=str(a.seed), do=("infer",))


def infer_pm3():   # [11-13] R943 mgen (PresetMath3 = knob, 정규화 기본판) 을 seed 별 VLM 예측으로. CPU, 샤드 없음
    env = {"R943_MODE": "knob", "R943_PRED": PM3_PRED.format(a.seed), "R943_PM": pm3_name(a.seed)}
    if a.limit:
        env["R943_TEST_LIST"] = shard_file()
    sh("mgen", [PV, "-u", "camera_generation/pipelines/r943/preset_baseline.py", "mgen"], cwd=R, env=env, gpu=False); log(f"mgen pm3 → {ev()} ({len(open(f'{ev()}/test_valid.txt').read().split())} 세그)")


R1002 = f"{R}/tmp/r1002"; MSEEDS = ",".join(map(str, SEEDS))


def r1002(tag, *args):   # camera_generation/pipelines/r1002/run.py 를 --src vlm (v6) 으로 부른다
    sh(tag, [PV, "-u", f"{R1002}/run.py", "--src", "vlm", "--gpu", a.gpu, "--ms_seeds", MSEEDS, *args], cwd=R, gpu=False)


def infer_vlmfit():   # [11-13] 뱅크 (vbank·vfix) 가 끝난 뒤: seed 예측으로 llmfit (use_fix 1) — GPU 안 씀
    assert not a.limit, "vlmfit smoke 없음"
    r1002("llmfit", "--stage", "llmfit", "--pred_file", PM3_PRED.format(a.seed), "--tag", f"ms{a.seed}", "--use_fix", "1")
    log(f"llmfit vlmfit → {ev()} ({len(open(f'{ev()}/test_valid.txt').read().split())} 세그)")


def st_vbank():   # [11-13] 새 조합 fit — r1002 msprep 이 쓴 cfg_<rt>_vlm_ms.json · videos_<rt>_vlm_ms.txt, rt 별 --part/--nparts 샤드
    for rt in ("nd", "v5"):
        vf = f"{R1002}/videos_{rt}_vlm_ms.txt"
        if open(vf).read().strip():
            sh(f"vbank_{rt}", [PV, "exec/run_bank.py", "--config", f"{R1002}/cfg_{rt}_vlm_ms.json", "--videos", vf, "--log_dir", f"{R1002}/bank_logs_vlm_ms", "--gpu", a.gpu,
                               "--exec", "inproc", "--num_shards", str(a.nparts), "--shard_id", str(a.part)], cwd=DS, gpu=False)


def st_vfix():   # [11-13] seed 별 llmfit (use_fix 0) → 실패 중 새 조합 (r1002 msfix) 재fit = 기존 bankfix 와 같은 cfg 수정, 세대 r1002vfix_vlm_ms
    for s in SEEDS:
        r1002(f"llmfit0_s{s}", "--stage", "llmfit", "--pred_file", PM3_PRED.format(s), "--tag", f"ms{s}")
    r1002("msfix", "--stage", "msfix")
    for rt in ("nd", "v5"):
        vf = f"{R1002}/videos_{rt}_vlm_ms_fix.txt"
        if os.path.isfile(vf) and open(vf).read().strip():
            sh(f"vfix_{rt}", [PV, "exec/run_bank.py", "--config", f"{R1002}/cfg_{rt}_vlm_ms_fix.json", "--videos", vf, "--log_dir", f"{R1002}/bank_logs_vlm_ms_fix", "--gpu", a.gpu,
                              "--exec", "inproc", "--no_skip_done"], cwd=DS, gpu=False)


def st_infer():
    assert (a.arm, a.seed) not in EXIST or a.limit, f"{a.arm} s{a.seed} 는 기존 결과 재사용 (추론 안 함)"
    {"ours": infer_ours, "et_rel": infer_et_rel, "et_ss300": infer_et_ss300, "gd_rel": infer_gd_rel, "gdv54": infer_gdv54, "pm3": infer_pm3, "vlmfit": infer_vlmfit}[a.arm]()


def st_merge():
    if a.arm == "ours":
        d = ev(); os.makedirs(f"{d}/test", exist_ok=True); n = 0
        for p in sorted(glob.glob(f"{base()}/p*")):
            for f in glob.glob(f"{p}/test/*"):
                os.replace(f, f"{d}/test/{os.path.basename(f)}"); n += 1
        metas = {os.path.basename(p): json.load(open(f"{p}/eval_meta.json")) for p in sorted(glob.glob(f"{base()}/p*")) if os.path.isfile(f"{p}/eval_meta.json")}
        json.dump(metas, open(f"{d}/eval_meta_shards.json", "w"), indent=1)
        log(f"merge ours 파일 {n} 이동 · test_valid {write_valid(d)}")
    elif a.arm == "et_rel":
        R9 = _load("r960", f"{R}/camera_generation/pipelines/r960/run.py"); R9.log = log; R9.PRED_ET = f"{base()}/pred"; R9.EV = {**R9.EV, "et": ev()}; R9.build_et(a)
    elif a.arm == "gd_rel":
        R9 = _load("r960", f"{R}/camera_generation/pipelines/r960/run.py"); R9.log = log; R9.sh = lambda tag, cmd, cwd=R, env=None: sh(tag, cmd, cwd, env, gpu=False)
        R9.GD_PRED = f"{base()}/w820/pred_gendop"; R9.EV = {"et": None, "gd_anc": f"{base()}/anc", "gd": ev()}
        if a.limit:   # smoke: ref 를 앞 limit 세그로 줄인 폴더 (adapter 가 ref 전량을 요구)
            R9.REF_V6 = smoke_ref(R9.REF_V6)
        R9.adapt_gd(a); R9.build_gd(a)
    elif a.arm == "gdv54":
        GD = _load("gdv54", f"{R}/camera_generation/pipelines/gdv54/run.py"); GD.sh = lambda tag, cmd, cwd=DS, env=None: sh(tag, cmd, cwd, env, gpu=False)
        ref = smoke_ref(GD.REF_V6) if a.limit else GD.REF_V6
        GD.gd(None, None, None, None, None, ref, f"{C6}/dynpose", f"{base()}/pred", ev(), do=("adapt",)); log(f"merge gdv54 test_valid {write_valid(ev())}")


def smoke_ref(ref):
    d = f"{M}/smoke/ref_{os.path.basename(ref)}"; os.makedirs(f"{d}/test", exist_ok=True)
    for l in v6_lines()[: a.limit]:
        _, v, k = l.split("/")
        for f in glob.glob(f"{ref}/test/dynpose_{v}_{k}_*"):
            q = f"{d}/test/{os.path.basename(f)}"
            b_ = os.path.basename(f); suf_ = next((x for x in _E.SUF.values() if b_.endswith(x)), None)
            if _E.nolink():
                if suf_: _E.put(d, b_[:-len(suf_)], suf_, f)
            elif not os.path.lexists(q):
                os.symlink(os.path.realpath(f), q)
    if _E.nolink():
        _E.flush(d, [f"dynpose_{l.split('/')[1]}_{l.split('/')[2]}" for l in v6_lines()[: a.limit]]); return d
    write_valid(d); return d


# ------------------------------------------------------------------ score (r878 · box_sif · r931 tagclatr — 기존 행과 같은 경로)
def st_score():
    b = base(a.arm, a.seed); os.makedirs(b, exist_ok=True); e = ev(); L = lab()
    sh("score", [PV, "-u", "camera_generation/pipelines/r878/run.py", "score", "--tag", f"ms5_{L}", "--arms", f"{L}@vlm={e}", "--score_work", f"{b}/score", "--res", f"{b}/res",
                 "--stages", "split,clatr,scene,table", "--ckpts", "v6vlm", "--sif", "0", "--mesh", "0", "--clatr_full", "0", "--coll", "esdf", "--gpu", a.gpu,
                 "--scene_workers", "6"], cwd=R, gpu=False)
    af = f"{b}/arms_box.txt"; open(af, "w").write(f"{L}@vlm={e}\n")
    sh("boxsif", [PV, "-u", "eval/box_sif.py", "--arms_file", af, "--entries", OC, "--out", f"{b}/boxsif", "--workers", "16"], gpu=False)
    sh("tagclatr", [PL, "tagclatr.py", "--arms", f"{tagname()}={e}", "--texts", "tag", "--gpu", a.gpu], cwd=f"{R}/tmp/r931", gpu=False)


def st_inview():   # SiF visible (subject_inview) — [11-13 사용자 확정] subject-centric 전체 (v6 oc 3,515 = OC) 조각 part/nparts. (예전 판 = 1,000 subset, 큐에 안 올림)
    assert (a.arm, a.seed) not in INV_REUSE, f"{a.arm} s{a.seed} 는 기존 전체 SiF visible 재사용"
    if not os.path.isfile(f"{ev()}/test_valid.txt"):   # 채점 job 은 끝났는데 eval 폴더가 없으면 의존 실패 (rc 4 = 배정기 auto-retry)
        log(f"inview eval 폴더 없음 {ev()}"); raise SystemExit(4)
    ents = open(INV_ENTS).read().split(); ch = f"{M}/inview/{lab()}/ents_p{a.part}of{a.nparts}.txt"; os.makedirs(os.path.dirname(ch), exist_ok=True)
    open(ch, "w").write("\n".join(ents[a.part:: a.nparts]) + "\n")
    sh("inview", [PV, "-u", "eval/subject_inview.py", "--arm", f"{lab()}={ev()}", "--ref_eval_dir", OURS42, "--entries", ch,
                  "--out", f"{M}/inview/{lab()}/c{a.part}", "--gpu", a.gpu, "--workers", str(a.inv_workers), "--threads", INV_T], env={"OMP_NUM_THREADS": INV_T}, gpu=False)


def st_invall():
    """[11-14 사용자 "속도"] SiF visible 을 arm·seed 여러 개 한 프로세스로 — 조각 = 영상 단위 (--part/--nparts), 장면 점군을 영상당 한 번 열고 --pairs 의 arm 전부 채점.
    예전 st_inview 는 (arm, seed) 마다 entry 를 섞어 나눠서 모든 조각이 거의 모든 영상을 다시 열었다. 출력 {M}/inview_all/c<part>/rows.csv (label = lab(arm, seed))."""
    pairs = [tuple(x.split(":")) for x in a.pairs.split(",") if x]
    arms = sum([["--arm", f"{lab(x, int(s_))}={ev(x, int(s_))}"] for x, s_ in pairs], [])
    ents = open(INV_ENTS).read().split(); vids = sorted({n[len("dynpose_"):].rsplit("_", 1)[0] for n in ents}); mine = set(vids[a.part:: a.nparts])
    ch = [n for n in ents if n[len("dynpose_"):].rsplit("_", 1)[0] in mine]; d = f"{M}/inview_all"; os.makedirs(d, exist_ok=True)
    if os.path.isfile(f"{d}/c{a.part}/rows.csv"):
        log(f"invall c{a.part} 있음"); return
    ef = f"{d}/ents_p{a.part}of{a.nparts}.txt"; open(ef, "w").write("\n".join(ch) + "\n"); log(f"invall c{a.part}/{a.nparts} 영상 {len(mine)} 세그 {len(ch)} arm {len(pairs)}")
    sh("invall", [PV, "-u", "eval/subject_inview.py", *arms, "--ref_eval_dir", OURS42, "--entries", ef, "--out", f"{d}/c{a.part}", "--gpu", a.gpu,
                  "--workers", str(a.inv_workers), "--threads", INV_T], env={"OMP_NUM_THREADS": INV_T}, gpu=False)


def inv_rows(arm, s):
    """(arm, seed) 의 SiF visible {name: inview_mean} — 기존 전체 판 재사용 (INV_REUSE) 또는 이 드라이버 조각 ({M}/inview/<lab>/c*) · 묶음 조각 ({M}/inview_all/c*)."""
    pat, label = INV_REUSE.get((arm, s), (f"{M}/inview/{lab(arm, s)}/c*/rows.csv", lab(arm, s)))
    fs = sorted(glob.glob(pat)) + ([] if (arm, s) in INV_REUSE else sorted(glob.glob(f"{M}/inview_all/c*/rows.csv")))
    return {r["name"]: float(r["inview_mean"]) for f in fs for r in csv.DictReader(open(f))
            if r["arm"] == label and r["inview_mean"] not in ("", "None", "nan")}


_AIM = {}


def aim_of(n):   # GT aim (v6 prompts_vlmfin.json, = camsteer fulltable)
    v, k = n[len("dynpose_"):].rsplit("_", 1)
    if v not in _AIM:
        p = f"{C6}/dynpose/{v}/da3/prompts_vlmfin.json"; _AIM[v] = json.load(open(p)) if os.path.isfile(p) else {}
    return str(_AIM[v].get(k, {}).get("aim", ""))


# ------------------------------------------------------------------ pvar ([11-13] VLM preset 변동, CPU)
def st_pvar():
    """VLM preset 예측 (pred_vlmvid_r1def_s<seed>.jsonl) 의 seed 간 변동. 목록 밖 (pred null) 은 라벨 'None' 하나로 보고 일치 계산에 넣는다.
    세그별: 5 seed 중 최빈 라벨 비율 (mode_frac) · 5 개 전부 같음 · 쌍별 일치 (10 쌍 평균) · 서로 다른 라벨 수. seed 별: GT 일치 (row ok) · None 비율."""
    import itertools
    P = {s: {(r["v"], r["k"]): r for r in map(json.loads, open(PM3_PRED.format(s)))} for s in SEEDS}
    keys = [tuple(["_".join(l.split("/")[1:2])] + [l.split("/")[2]]) for l in v6_lines()]
    rows = []
    for g in ("all", "oc", "free"):
        ks = [k for k in keys if all(k in P[s] for s in SEEDS) and (g == "all" or P[SEEDS[0]][k]["grp"] == g)]
        lab_ = lambda s, k: P[s][k].get("pred") or "None"
        mf, same, pw, nu = [], 0, [], []
        for k in ks:
            ls = [lab_(s, k) for s in SEEDS]; c = collections_counter(ls)
            mf.append(c.most_common(1)[0][1] / len(ls)); same += len(c) == 1; nu.append(len(c))
            pw.append(np.mean([x == y for x, y in itertools.combinations(ls, 2)]))
        acc = [np.mean([bool(P[s][k]["ok"]) for k in ks]) for s in SEEDS]; non = [np.mean([not P[s][k].get("pred") for k in ks]) for s in SEEDS]
        maj = np.mean([collections_counter([lab_(s, k) for s in SEEDS]).most_common(1)[0][0] == P[SEEDS[0]][k]["gt"] for k in ks])
        rows.append([g, len(ks), f"{np.mean(mf):.4f}", f"{same / len(ks):.4f}", same, f"{np.mean(pw):.4f}", f"{np.mean(nu):.4f}",
                     *[f"{x:.4f}" for x in acc], f"{np.mean(acc):.4f}", f"{np.std(acc, ddof=1):.4f}", f"{maj:.4f}",
                     *[f"{x:.4f}" for x in non], f"{np.mean(non):.4f}", f"{np.std(non, ddof=1):.4f}"])
    H = (["group", "n_seg", "mode_frac_mean", "all5_same_frac", "all5_same_n", "pairwise_agree", "n_unique_mean"] + [f"gt_acc_s{s}" for s in SEEDS]
         + ["gt_acc_mean", "gt_acc_std", "gt_acc_majority5"] + [f"none_s{s}" for s in SEEDS] + ["none_mean", "none_std"])
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/vlm_preset_variance.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(H); w.writerows(rows)
    log(f"pvar → {OUT}/vlm_preset_variance.csv (std = ddof 1, None = 목록 밖 pred null 을 한 라벨로)")
    for r in rows:
        print(",".join(map(str, r)))


def collections_counter(xs):
    import collections
    return collections.Counter(xs)


# ------------------------------------------------------------------ diversity
def mats(p):
    return np.array([f["transform_matrix"] for f in json.load(open(p))["frames"]], np.float64)


def st_div():
    """주: 세그마다 5 궤적의 CLaTr traj embedding (v6vlm 채점기 m_pred_latents, preds.npy) 쌍별 L2 평균 → 세그 평균.
    보조: 첫 카메라 기준 정렬 (inv(P0)·Pt) 위치의 프레임 평균 L2 쌍별 평균 / S (avg_scale_context_first_cam) → 세그 평균.
    [11-14 사용자 "average pairwise distance, variance 이런것도"] 같은 정렬 궤적에서 추가 (기존 두 키 그대로):
      apd_rot_deg = 프레임별 회전 측지 각 (deg) 쌍별 평균 → 프레임 평균 → 세그 평균
      var_emb     = seed 간 CLaTr 임베딩 분산 (seed 평균에서의 L2² 평균) → 세그 평균
      var_pos_S2  = 프레임별 위치의 seed 간 분산 (seed 평균에서의 L2² 평균) / S² → 프레임 평균 → 세그 평균
      var_rot_deg2= 프레임별 회전의 seed 간 분산 (chordal 평균 회전에서의 측지 각² 평균, deg²) → 프레임 평균 → 세그 평균"""
    import itertools, torch  # noqa: F401  (preds.npy 안 torch 텐서)
    res = {}; names = ["dynpose_" + "_".join(l.split("/")[1:]) for l in v6_lines()]; S = {}
    for n in names:
        v, k = n[len("dynpose_"):].rsplit("_", 1); S[n] = float(json.load(open(f"{C6}/dynpose/{v}/da3/avg_scale_context_first_cam/{k}.json")))
    for arm in ARMS:
        if arm in ("pm3", "vlmfit") and not all(os.path.isfile(f"{base(arm, s)}/score/parts/{lab(arm, s)}@vlm/ev_v6/preds.npy") for s in SEEDS):
            log(f"div {arm} 채점 파일 없음 → 건너뜀"); continue   # [11-13] pm3·vlmfit 만 (다른 arm 은 예전처럼 없으면 실패)
        E, P, Rr = {}, {}, {}
        for s in SEEDS:
            d = np.load(f"{base(arm, s)}/score/parts/{lab(arm, s)}@vlm/ev_v6/preds.npy", allow_pickle=True).item()
            lat = d["m_pred_latents"].numpy(); fn = [os.path.basename(x)[:-len("_transforms_pred.")] for x in d["pred_filenames"]]
            E[s] = dict(zip(fn, lat))
            P[s] = {}
            for n in names:
                f = f"{ev(arm, s)}/test/{n}_transforms_pred.json"
                if os.path.isfile(f):
                    X = mats(f); A_ = np.linalg.inv(X[0])[None] @ X; P[s][n] = A_[:, :3, 3]; Rr.setdefault(s, {})[n] = A_[:, :3, :3]
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import divmetrics as DM   # [11-14] APD·variance 공용 (xset.py 와 같은 식)
        er = [DM.seg_emb([E[s][n] for s in SEEDS]) for n in names if all(n in E[s] for s in SEEDS)]
        tr = [DM.seg_traj([P[s][n] for s in SEEDS], [Rr[s][n] for s in SEEDS], S[n]) for n in names if all(n in P[s] for s in SEEDS)]
        res[arm] = DM.aggregate(er, tr)
        log(f"div {arm} {res[arm]}")
    json.dump(res, open(f"{OUT}/diversity.json", "w"), indent=1)


# ------------------------------------------------------------------ table · collide · clean
f4 = lambda x: "-" if x in (None, "", "-") else f"{float(x):.4f}"
pc = lambda x: "-" if x in (None, "", "-") else f"{100 * float(x):.2f}"


def row(arm, s):
    b = base(arm, s); L = lab(arm, s)
    T = [r for r in csv.DictReader(open(f"{b}/res/table.tsv"), delimiter="\t") if r["part"] == "v6"][0]
    B = json.load(open(f"{b}/boxsif/summary.json"))["summary"][f"{L}@vlm"]["v6"]
    tg = json.load(open(f"{R}/tmp/r931/clatr/tag__{tagname(arm, s)}@tag.json"))[f"{tagname(arm, s)}@tag"]["clatr/clatr_score"]
    iv = inv_rows(arm, s); la = [x for n, x in iv.items() if aim_of(n) == "look_at"]   # [11-13] subject-centric 전체 · GT aim==look_at 두 열
    vis = float(np.mean(list(iv.values()))) if iv else None; vla = float(np.mean(la)) if la else None
    return dict(FD=T["v6vlm:fcd"], Coverage=T["v6vlm:coverage"], CLaTr_Tag=tg, F1=T["v6vlm:cap_F"], ESDF_all=T["esdf:coll_any"], ESDF_static=T["esdf:coll_static_any"],
                ESDF_dyn=T["esdf:coll_dyn_any"], SiF_rate=B["sif_rate_b80"], SiF_frac=B["sif_frac_b80"], visible=vis, visible_lookat=vla, CLaTr=T["v6vlm:clatr_score"],
                n=T["n_eval"], esdf_n=T.get("esdf:n"), box_n=B.get("n"), vis_n=len(iv), vis_la_n=len(la))


COLS = [("FD", f4), ("Coverage", f4), ("CLaTr_Tag", f4), ("F1", f4), ("ESDF_all", pc), ("ESDF_static", pc), ("ESDF_dyn", pc), ("SiF_rate", pc), ("SiF_frac", pc),
        ("visible", pc), ("visible_lookat", pc), ("CLaTr", f4)]


def st_table():
    os.makedirs(OUT, exist_ok=True); raw, summ = [], []
    div = json.load(open(f"{OUT}/diversity.json")) if os.path.isfile(f"{OUT}/diversity.json") else {}
    for arm in ARMS + REFS:
        rs = {}
        for s in seeds_of(arm):
            try:
                rs[s] = row(arm, s)
            except Exception as e:   # 빠진 칸은 표에 '-' 로, 이유는 로그
                log(f"table {arm} s{s} 빠짐: {e!r}")
        for s, r in rs.items():
            raw.append([LABEL[arm], s] + [fn(r[k]) for k, fn in COLS] + [r["n"], r["esdf_n"], r["box_n"], r["vis_n"], r["vis_la_n"], ev(arm, s)])
        out = [LABEL[arm], len(rs)]
        for k, fn in COLS:
            xs = [float(r[k]) for r in rs.values() if r[k] not in (None, "", "-")]
            sc = 100 if fn is pc else 1
            out.append("-" if not xs else (f"{sc * np.mean(xs):.{2 if sc == 100 else 4}f}" + ("" if len(xs) < 2 else f" ± {sc * np.std(xs, ddof=1):.{2 if sc == 100 else 4}f}")))
        d = div.get(arm, {}); out += [f4(d.get("div_clatr")), f4(d.get("div_pos_over_S"))]
        summ.append(out)
    H = [{"CLaTr_Tag": "CLaTr-Tag", "visible": "SiF visible (subject-centric)", "visible_lookat": "SiF visible (look_at)"}.get(k, k.replace("_", " ")) for k, _ in COLS]
    with open(f"{OUT}/raw_arm_seed.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["model", "seed"] + H + ["n_eval", "esdf_n", "box_n", "visible_n", "visible_lookat_n", "eval_dir"]); w.writerows(raw)
    with open(f"{OUT}/summary_mean_std.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["model", "n_seed"] + H + ["div CLaTr-emb L2", "div pos/S"]); w.writerows(summ)
    json.dump(dict(seeds=SEEDS, n_seeds=len(SEEDS), std="sample std (ddof=1)", pct="ESDF·SiF·visible ×100", visible=f"subject_inview, subject-centric 전체 {INV_ENTS} (3,515) · look_at 열 = GT aim (v6 prompts_vlmfin.json) == look_at; 재사용 {[f'{k[0]} s{k[1]}={v[0]}@{v[1]}' for k, v in INV_REUSE.items()]}",
                   ours_new_seeds=f"eval_testset argv(seed42 eval_meta) + --noise-per-entry --batch-size {OURS_BS} + test_seg_list=v6 샤드 (seed42 기존 = 배치별 seed+step, batch 8, 7,392 목록)",
                   script="camera_generation/pipelines/ms5/run.py"), open(f"{OUT}/config.json", "w"), indent=1, ensure_ascii=False)
    log(f"table → {OUT}/raw_arm_seed.csv · summary_mean_std.csv")
    for r in summ:
        print(",".join(map(str, r)))


def st_collide():   # Ours (seg, seed) ESDF all > 0 — guidance 데모용
    rows = []
    for s in SEEDS:
        f = f"{base('ours', s)}/score/v6/scene_vlm/coll_esdf/per_entry.csv"
        for x in csv.DictReader(open(f)):
            if x["arm"] == f"{lab('ours', s)}@vlm" and not x.get("error") and float(x["coll_any"]) > 0:
                rows.append([x["entry"], s, x["coll_any"], x["coll_frac"], x["coll_static_frac"], x["coll_dyn_frac"],
                             "batch8_seed+step(7392 list)" if s == 42 else f"noise_per_entry(bs{OURS_BS})", ev("ours", s)])
    with open(f"{OUT}/ours_collide.tsv", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t"); w.writerow(["seg", "seed", "coll_any", "coll_frac", "coll_static_frac", "coll_dyn_frac", "noise", "eval_dir"]); w.writerows(rows)
    log(f"collide {len(rows)} 행 → {OUT}/ours_collide.tsv")


def unlink_tree(root):
    n = 0
    for dp, dn, fn in os.walk(root):
        for f in fn + dn:
            p = os.path.join(dp, f)
            if os.path.islink(p):
                os.unlink(p); n += 1
    return n


def st_clean():   # 채점용 symlink 만 (score/parts · r931/ev/ms5_*@tag) — 실파일 (preds.npy·caption) 은 안 지운다
    ps = glob.glob(f"{M}/*/s*/score/parts") + glob.glob(f"{R}/tmp/r931/ev/ms5_*@tag")
    log(f"clean symlink {sum(unlink_tree(p) for p in ps)} 개 ({len(ps)} 폴더)")


# ------------------------------------------------------------------ enqueue (tmp/gpuq/queue.jsonl, id 접두사 ms5_)
NP = {"ours": 3, "gd_rel": 4, "gdv54": 3, "et_rel": 1, "et_ss300": 1, "pm3": 1, "vlmfit": 1}       # 샤드 수 (E.T. 는 batch 추론 5~12 분이라 1)
MEM = {"ours": 46, "gd_rel": 10, "gdv54": 16, "et_rel": 10, "et_ss300": 10, "pm3": 12, "vlmfit": 12}
PRIO = {"pm3": 20, "vlmfit": 20}
VB_NP = 3   # [11-13] vlmfit 새 조합 뱅크 샤드 수 (rt 마다 같은 샤드 번호 하나의 job, GPU 당 bank 2 개 규칙은 job 3 개라 넘지 않음)   # [11-13] pm3 (CPU mgen + 채점) 은 prio 20, 나머지는 예전 그대로 24   # smoke 실측 (README: 보고서)
Q = f"{R}/tmp/gpuq"


def st_enqueue():
    PY = f"{PL} -u {M}/run.py"; jobs = []
    def dep(ids):
        fs = " ".join(f"{Q}/done/{i}" for i in ids)
        cond = " && ".join(f"[ -f {Q}/done/{i} ]" for i in ids)
        return (f"t=0; until {cond}; do sleep 60; t=$((t+1)); [ $t -gt 2880 ] && exit 3; done; "
                f"for f in {fs}; do [ \"$(cat $f)\" = 0 ] || exit 4; done; ")
    def job(i, cmd, mem, prio, desc):
        jobs.append(dict(id=i, cmd=cmd, mem_gb=mem, gpus="023", prio=prio, train=False, cwd=R, desc=desc))
    score_ids = []
    vb = [f"ms5_vlmfit_bank_p{k}" for k in range(VB_NP)]   # [11-13] vlmfit: 새 조합 뱅크 → 실패 재fit → seed 별 llmfit+채점
    for k, i in enumerate(vb):
        job(i, f"{PY} --arm vlmfit --stage vbank --part {k} --nparts {VB_NP} --gpu {{GPU}}", 22, PRIO["vlmfit"], f"ms5 vlmfit 새 (영상,anchor,preset) fit 조각 {k}/{VB_NP}")
    job("ms5_vlmfit_fix", dep(vb) + f"{PY} --arm vlmfit --stage vfix --gpu {{GPU}}", 22, PRIO["vlmfit"], "ms5 vlmfit seed 별 llmfit(1차) + 실패 재fit")
    for arm in ARMS:
        for s in SEEDS:
            if (arm, s) in EXIST:
                i = f"ms5_{arm}_s{s}_score"; job(i, f"{PY} --arm {arm} --seed {s} --stage score --gpu {{GPU}}", 12, 25, f"ms5 {arm} s{s} (기존) 채점"); score_ids.append(i); continue
            n = NP[arm]
            if n == 1:
                i = f"ms5_{arm}_s{s}_infer_score"; job(i, (dep(["ms5_vlmfit_fix"]) if arm == "vlmfit" else "") + f"{PY} --arm {arm} --seed {s} --stage infer,score --gpu {{GPU}}", MEM[arm], PRIO.get(arm, 24), f"ms5 {arm} s{s} 추론+채점")
                score_ids.append(i); continue
            ps = [f"ms5_{arm}_s{s}_p{k}" for k in range(n)]
            for k, i in enumerate(ps):
                job(i, f"{PY} --arm {arm} --seed {s} --stage infer --part {k} --nparts {n} --gpu {{GPU}}", MEM[arm], 24, f"ms5 {arm} s{s} 추론 조각 {k}/{n}")
            i = f"ms5_{arm}_s{s}_merge_score"
            job(i, dep(ps) + f"{PY} --arm {arm} --seed {s} --nparts {n} --stage merge,score --gpu {{GPU}}", 12, 25, f"ms5 {arm} s{s} merge+채점"); score_ids.append(i)
    for arm in REFS:
        i = f"ms5_{arm}_sref_score"; job(i, f"{PY} --arm {arm} --seed ref --stage score --gpu {{GPU}}", 12, 25, f"ms5 {arm} 참고행 채점"); score_ids.append(i)
    oc = [i for i in score_ids if i.startswith("ms5_ours_")]
    job("ms5_collide", dep(oc) + f"{PY} --stage collide --gpu {{GPU}}", 2, 24, "ms5 Ours seed 별 충돌 목록")
    job("ms5_final", dep(score_ids) + f"{PY} --stage div,collide,table,clean --gpu {{GPU}}", 4, 26, "ms5 diversity·표·symlink 정리")
    have = {json.loads(l)["id"] for l in open(f"{Q}/queue.jsonl") if l.strip() and not l.startswith("#")}
    new = [j for j in jobs if j["id"] not in have]
    with open(f"{Q}/queue.jsonl", "a") as f:
        for j in new:
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
    log(f"enqueue {len(new)} job (이미 있음 {len(jobs) - len(new)})")


def score_id(arm, s):   # st_enqueue 가 만든 그 arm-seed 의 채점 job id
    if (arm, s) in EXIST:
        return f"ms5_{arm}_s{s}_score"
    return f"ms5_{arm}_s{s}_infer_score" if NP[arm] == 1 else f"ms5_{arm}_s{s}_merge_score"


def st_invenqueue():
    """[11-13] SiF visible (subject-centric 전체 3,515) 조각 job: arm 전부 × seed 5 중 INV_REUSE 제외, arm-seed 당 INV_NP 조각 (prio a.prio).
    각 조각은 그 arm-seed 채점 job 의 done 을 기다린다 (rc 무관 — eval 폴더가 없으면 st_inview 가 rc 4). 마지막에 ms5_final + 조각 전부 끝을 기다려 table 재실행 (ms5_table_vis)."""
    PY = f"{PL} -u {M}/run.py"; jobs = []; ids = []
    def wait(ids_):   # done 파일만 (rc 무관), 48 h
        return " && ".join(f"t=0; until [ -f {Q}/done/{i} ]; do sleep 60; t=$((t+1)); [ $t -gt 2880 ] && exit 3; done" for i in ids_) + " && "
    for arm in ARMS:
        for s in SEEDS:
            if (arm, s) in INV_REUSE:
                continue
            for k in range(INV_NP):
                i = f"ms5_inv_{arm}_s{s}_c{k}"; ids.append(i)
                jobs.append(dict(id=i, cmd=wait([score_id(arm, s)]) + f"{PY} --arm {arm} --seed {s} --stage inview --part {k} --nparts {INV_NP} --inv_workers 2 --gpu {{GPU}}",
                                 mem_gb=28, gpus="023", prio=a.prio, train=False, cwd=R, desc=f"ms5 SiF visible (oc 3,515) {arm} s{s} 조각 {k}/{INV_NP}"))
    jobs.append(dict(id="ms5_table_vis", cmd=wait(["ms5_final"] + ids) + f"{PY} --stage table --gpu {{GPU}}", mem_gb=2, gpus="023", prio=a.prio, train=False, cwd=R,
                     desc="ms5 표 재실행 (SiF visible subject-centric · look_at 열 합침)"))
    have = {json.loads(l)["id"] for l in open(f"{Q}/queue.jsonl") if l.strip() and not l.startswith("#")}
    new = [j for j in jobs if j["id"] not in have]
    with open(f"{Q}/queue.jsonl", "a") as f:
        for j in new:
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
    log(f"invenqueue {len(new)} job (이미 있음 {len(jobs) - len(new)}) · 조각 {len(ids)} · 재사용 {sorted(INV_REUSE)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--arm", default="ours", choices=ARMS + REFS); ap.add_argument("--seed", default="42")
    ap.add_argument("--inv_workers", type=int, default=1); ap.add_argument("--pairs", default=""); ap.add_argument("--prio", type=int, default=22)   # [11-13] inview 워커 · invenqueue prio
    ap.add_argument("--stage", required=True); ap.add_argument("--gpu", default="0"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--part", type=int, default=0); ap.add_argument("--nparts", type=int, default=1); ap.add_argument("--bs", type=int, default=0)
    ap.add_argument("--seeds", default="42,0,1"); ap.add_argument("--set", default="v6", choices=["v6", "rc", "cs", "tru", "csx", "rcx", "csx2", "rcx2", "cxk"]); ap.add_argument("--dry", action="store_true")   # [11-14 ms5x] rc·cs·tru = camera_generation/pipelines/ms5/xset.py (v6 = 아래 그대로)
    a = ap.parse_args(); a.seed = a.seed if a.seed == "ref" else int(a.seed)
    allowed = open(f"{R}/tmp/gpuq/allowed").read().strip() or "0123"
    assert a.gpu in tuple(allowed) and a.gpu not in "67", f"GPU {a.gpu} 는 allowed ({allowed}) 밖"
    os.makedirs(M, exist_ok=True)
    if a.set != "v6":
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import xset
        xset.main(a); raise SystemExit(0)
    if not a.limit and {"div", "table"} & set(a.stage.split(",")):   # [11-13] pm3 채점이 끝나기를 기다린다 (이미 떠서 대기 중인 ms5_final 이 pm3 를 포함하도록)
        wd = [f"{R}/tmp/gpuq/done/ms5_{x}_s{s}_infer_score" for x in ("pm3", "vlmfit") for s in SEEDS]; t0 = time.time()   # [11-13] vlmfit 도
        while not all(os.path.isfile(f) for f in wd) and time.time() - t0 < 48 * 3600:
            time.sleep(60)
        log(f"pm3·vlmfit 대기 끝 rc {[open(f).read().strip() if os.path.isfile(f) else None for f in wd]} (실패한 pm3 는 div 에서 건너뛰고 표엔 '-')")
    for st in a.stage.split(","):
        globals()[f"st_{st}"]()
    log(f"=== ms5 {a.stage} DONE ===")
