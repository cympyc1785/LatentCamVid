import os
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Optional

import hydra
from hydra.utils import instantiate
import numpy as np
from omegaconf import DictConfig, OmegaConf
import lightning as L
from rich.console import Console
import torch

from src.datasets.datamodule import Datamodule

CONSOLE = Console(width=170)

torch.set_float32_matmul_precision("medium")


def to_native(input_dict: Dict[str, Any]) -> Dict[str, Any]:
    native_dict = {}
    for field_name, field in input_dict.items():
        if isinstance(field[0], torch.Tensor):
            native_dict[field_name] = torch.cat(field, dim=0)
        elif isinstance(field[0], list):
            native_dict[field_name] = sum(field, [])
    return native_dict


@hydra.main(version_base="1.3", config_path="../configs", config_name="config_eval.yaml")
def main(config: DictConfig) -> Optional[float]:
    OmegaConf.register_new_resolver("eval", eval)

    assert config.checkpoint_path is not None, "Checkpoint path must be provided."
    if os.environ.get("CLATR_SEED"):   # [11-14] 잠재 샘플링 seed 고정 (검증용). 기본 = 예전처럼 seed 없음
        L.seed_everything(int(os.environ["CLATR_SEED"]), workers=True)

    trainer = L.Trainer(
        accelerator="cuda",
        strategy="auto",
        devices=1,
        num_sanity_val_steps=0,
        # [fix] logger=False: the default TensorBoardLogger picks lightning_logs/version_<N> by
        # scanning the dir, so concurrent trainings launching clatr_score from the same cwd can
        # resolve the SAME N and one dies with FileExistsError (seen: train1 @ version_1113),
        # losing that epoch's clatr metric. predict() logs nothing, so the logger is pure
        # overhead -- it only accumulated 1119 empty version dirs.
        logger=False,
    )

    model = instantiate(config.model)

    dataset = instantiate(config.dataset)
    datamodule = Datamodule(
        train_dataset = None,
        eval_dataset=deepcopy(dataset).set_split("test"),
        batch_train_size=config.batch_size,
        num_workers=8,
    )

    out = trainer.predict(
        model=model,
        datamodule=datamodule,
        ckpt_path=config.checkpoint_path,
        return_predictions=True,
    )

    preds = defaultdict(list)
    for batch in out:
        preds["ref_filenames"].append([x[:-4] for x in batch["traj_ref_filename"]])
        preds["pred_filenames"].append([x[:-4] for x in batch["traj_pred_filename"]])
        preds["masks"].append(batch["padding_mask_ref"])
        preds["caption"].append(batch["caption_raw"]["caption"])
        preds["token"].append(batch["caption_raw"]["token"])

        preds["ref_matrices"].append(batch["ref_matrices"])
        preds["t_matrices"].append(batch["t_matrices"])
        preds["m_ref_matrices"].append(batch["m_ref_matrices"])
        preds["m_pred_matrices"].append(batch["m_pred_matrices"])
        preds["t_latents"].append(batch["t_latents"])
        preds["m_ref_latents"].append(batch["m_ref_latents"])
        preds["m_pred_latents"].append(batch["m_pred_latents"])
        
    preds = to_native(preds)
    ckpt_name = Path(config.checkpoint_path).stem
    model_name = config.data_dir.split("/")[-1]
    pred_filename = Path(f"{config.data_dir}/preds.npy")
    pred_filename.parent.mkdir(parents=True, exist_ok=True)
    np.save(pred_filename, preds)

    CONSOLE.print(f"Predictions saved at {pred_filename}.")


if __name__ == "__main__":
    main()
