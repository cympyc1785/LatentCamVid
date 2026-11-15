import json
import yaml
from pathlib import Path
from typing import Any, Dict
import numpy as np
import torch
from torch.utils.data import Dataset
import torch.nn.functional as F

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))))), "scripts", "eval"))
import featstore as _fs   # [11-15] 문장 내용 키 CLIP feature 저장소 (세그별 파일 없을 때)
import evsrc as _evsrc   # [11-14 nolink] data_dir/evsrc.json 이 있으면 pred·ref·caption 을 다른 폴더에서 (없으면 예전 그대로)


def load_config(config_path):
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config

config_path = "./configs/config_eval.yaml"
config = load_config(config_path)

def load_caption(json_path):
    with open(json_path, "r") as f:
        caption = json.load(f)
    return caption[config['key']]

class CaptionDataset(Dataset):
    def __init__(
        self,
        name: str,
        dataset_dir: str,
        num_cams: int,
        lm: Dict[str, Any],
        num_segments: int,
        **kwargs,
    ):
        super().__init__()
        self.modality = name
        self.name = name
        self.dataset_dir = Path(dataset_dir)
        # Set data paths (segments, captions, etc...)
        for name, field in kwargs.items():
            if isinstance(field, str):
                field = Path(field)
            setattr(self, name, field)

        self.filenames = None

        for name, field in lm.items():
            setattr(self, name, field)

        self.num_cams = num_cams
        self.num_segments = num_segments

        # [R466] text_variants (기본 None = 예전): 학습 split 행마다 canonical('caption') 또는 intent 변형 ('L1'..) 중 하나를 매번 고른다.
        # 변형 파일 = `<filename>__<v>_caption.{json,npy}` (prepare_clatr_vista.py --intents_file). test 는 canonical 그대로.
        self.text_variants = list(kwargs.get("text_variants") or [])

        # For caption filtering (based on CLIP token similarity)
        self.clip_token_dir = self.dataset_dir / "caption_cam_clip" / "token"
        

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, index):
        filename = base_filename = self.filenames[index]
        if self.text_variants and str(filename).startswith("train"):
            import random
            v = random.choice(self.text_variants)
            if v != "caption":
                filename = f"{filename}__{v}"

        if hasattr(self, "raw_caption_dir"):
            raw_caption = load_caption(_evsrc.relpath(self.raw_caption_dir, filename + "_caption.json"))
        if hasattr(self, "feat_caption_dir"):
            _seqp = Path(_evsrc.feat_dir(self.feat_caption_dir)) / "seq" / (filename + "_caption.npy")
            _fsv = None
            if not _seqp.is_file() and _fs.enabled() and hasattr(self, "raw_caption_dir"):   # [11-15] 세그별 파일이 있으면 예전 그대로, 없으면 저장소
                _fsv = _fs.get(raw_caption)
                assert _fsv is not None, f"CLIP caption feature 없음 (세그별 파일·저장소 둘 다): {filename}"
            feat_caption = torch.from_numpy(_fsv[0] if _fsv is not None else np.load(_seqp))
            padded_feat_caption = F.pad(
                feat_caption.to(torch.float32),
                (0, 0, 0, self.max_feat_length - feat_caption.shape[0]),
            )
            feat_mask = torch.ones((self.max_feat_length))
            feat_mask[feat_caption.shape[0] :] = 0

            token_caption = torch.from_numpy(
                _fsv[1] if _fsv is not None else np.load((Path(_evsrc.feat_dir(self.feat_caption_dir)) / "token" / (filename + "_caption.npy")))
            )
            
        if self.modality == "caption":
            raw_data = {
                "caption": raw_caption,
                "token": token_caption,
            }
            feat_data = {"x": padded_feat_caption, "mask": feat_mask.to(bool)}

        elif self.modality == "segments":
            raw_data = {"segments": padded_raw_segments}
            # Shift by one for padding
            feat_data = F.one_hot(
                padded_raw_segments, num_classes=self.num_segments + 1
            ).to(torch.float32)
            feat_data = feat_data

        else:
            raise ValueError(f"Modality {self.modality} not supported")

        return base_filename, feat_data, raw_data   # [R466] 변형을 골라도 궤적과 짝 검사는 원래 이름으로
