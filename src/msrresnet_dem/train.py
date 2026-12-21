"""Loop pelatihan GAN MSRResNet (satu model, single run [SEPAKAT]).

* Data, normalisasi, model, dan loss semuanya dari config (data.yaml + train.yaml).
* Tiap epoch: latih -> validasi (RMSE/MAE meter, PSNR; piksel eval_mask) -> simpan.
* Checkpoint terbaik = RMSE validasi terendah [SEPAKAT] -> best_G.pt.
* last.pt menyimpan G, D, optimizer, dan riwayat, sehingga training bisa dilanjutkan
  (resume) setelah Colab terputus.
* Warm-up (pretrain_epochs): epoch awal hanya L_elev (meter), tanpa D [TERBUKA].
"""
from __future__ import annotations

import copy
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import data_path, load_config
from .dataset import build_datasets
from .losses import GeneratorLoss
from .metrics import MaskedAccumulator
from .model import build_discriminator, build_generator


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def validate(G, loader, meters_per_unit: float, device) -> dict:
    was_training = G.training
    G.eval()
    acc = MaskedAccumulator(meters_per_unit)
    for lr, hr, m in loader:
        acc.update(G(lr.to(device)), hr.to(device), m.to(device))
    G.train(was_training)
    return acc.result()


def _merge(base: dict, over: dict | None) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


class Trainer:
    """Contoh: Trainer("sr1", run_name="smoke", overrides={"train": {"epochs": 2}}).fit()"""

    def __init__(self, stage: str, run_name: str, cfg: dict | None = None, tcfg: dict | None = None,
                 overrides: dict | None = None, resume: bool = False, overwrite: bool = False,
                 vgg_pretrained: bool = True, datasets=None):
        self.cfg = cfg or load_config("data.yaml")
        self.tcfg = _merge(tcfg or load_config("train.yaml"), overrides)
        T = self.tcfg["train"]
        self.stage = stage
        set_seed(int(T["seed"]))

        # --- data ---
        tr_ds, va_ds, self.info = datasets or build_datasets(stage, self.cfg, self.tcfg)
        self.stats = tr_ds.stats
        self.mpu = self.stats.meters_per_unit

        # --- folder run ---
        self.run_dir = data_path(self.cfg, "runs", stage, run_name)
        if self.run_dir.exists() and not resume:
            if not overwrite:
                raise FileExistsError(f"{self.run_dir} sudah ada: pakai resume=True, run_name lain, "
                                      f"atau overwrite=True (menghapus folder run itu)")
            shutil.rmtree(self.run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)

        # --- model, loss, optimizer ---
        dev = T["device"]
        self.device = torch.device(dev if (dev != "cuda" or torch.cuda.is_available()) else "cpu")
        self.G = build_generator(self.tcfg["model"], self.info["scale"]).to(self.device)
        self.D = build_discriminator(self.tcfg["model"], self.info["tile_hr"]).to(self.device)
        self.crit = GeneratorLoss(self.tcfg["loss"], self.stats, *tr_ds.hr_cell_m,
                                  vgg_pretrained=vgg_pretrained).to(self.device)
        betas = tuple(float(b) for b in T["betas"])
        self.opt_g = torch.optim.Adam(self.G.parameters(), float(T["lr_g"]), betas=betas)
        self.opt_d = torch.optim.Adam(self.D.parameters(), float(T["lr_d"]), betas=betas)

        g = torch.Generator().manual_seed(int(T["seed"]))
        nw = int(T["num_workers"])
        self.train_dl = DataLoader(tr_ds, int(T["batch_size"]), shuffle=True, drop_last=True,
                                   num_workers=nw, generator=g, pin_memory=self.device.type == "cuda")
        self.val_dl = DataLoader(va_ds, int(T["batch_size"]), shuffle=False, num_workers=nw)
        if len(self.train_dl) == 0:
            raise ValueError(f"batch_size {T['batch_size']} > jumlah patch train {len(tr_ds)}")

        self.start_epoch, self.best, self.history = 0, float("inf"), []
        if resume and (self.run_dir / "last.pt").exists():
            self._load_last()
        else:
            self._write_config(tr_ds, va_ds)

    # ------------------------------------------------------------------ simpan/muat
    def _write_config(self, tr_ds, va_ds):
        snap = dict(stage=self.stage, train_yaml=self.tcfg,
                    data=dict({k: str(v) for k, v in self.info.items()}, n_train=len(tr_ds), n_val=len(va_ds),
                              hr_cell_m=tr_ds.hr_cell_m),
                    norm=dict(zmin=self.stats.zmin, zmax=self.stats.zmax, range=self.stats.rng),
                    device=str(self.device), torch=torch.__version__,
                    created=time.strftime("%Y-%m-%dT%H:%M:%S"))
        (self.run_dir / "config.json").write_text(json.dumps(snap, indent=2, default=str))

    def _save(self, name: str, epoch: int, val: dict, g_only: bool = False):
        obj = {"epoch": epoch, "val": val, "G": self.G.state_dict(), "stage": self.stage,
               "scale": self.info["scale"], "model": self.tcfg["model"],
               "norm": {"zmin": self.stats.zmin, "zmax": self.stats.zmax, "range": self.stats.rng}}
        if not g_only:
            obj.update(D=self.D.state_dict(), opt_g=self.opt_g.state_dict(), opt_d=self.opt_d.state_dict(),
                       best=self.best, history=self.history, rng_torch=torch.get_rng_state())
        tmp = self.run_dir / (name + ".tmp")
        torch.save(obj, tmp)
        tmp.replace(self.run_dir / name)          # tulis atomik: file lama tidak rusak bila Colab putus

    def _load_last(self):
        ck = torch.load(self.run_dir / "last.pt", map_location=self.device, weights_only=False)
        self.G.load_state_dict(ck["G"]); self.D.load_state_dict(ck["D"])
        self.opt_g.load_state_dict(ck["opt_g"]); self.opt_d.load_state_dict(ck["opt_d"])
        self.best, self.history = ck["best"], ck["history"]
        self.start_epoch = ck["epoch"] + 1
        torch.set_rng_state(ck["rng_torch"].cpu())
        print(f"resume dari epoch {ck['epoch']} (best RMSE val {self.best:.3f} m)")

    # ------------------------------------------------------------------ satu langkah
    def _step(self, lr, hr, warmup: bool) -> dict:
        sr = self.G(lr)
        if warmup:
            # warm-up: hanya elevasi (meter), D tidak dilatih
            loss = self.crit.terms(sr, hr)["elev"]
            logs = {"elev": float(loss.detach())}
        else:
            # --- update D (skala 0-255) ---
            for p in self.D.parameters():
                p.requires_grad_(True)
            self.opt_d.zero_grad(set_to_none=True)
            l_d = self.crit.gan.discriminator(self.D(hr), self.D(sr.detach()))
            l_d.backward()
            self.opt_d.step()
            # --- update G (5 loss) ---
            for p in self.D.parameters():
                p.requires_grad_(False)
            loss, logs = self.crit(sr, hr, d_fake=self.D(sr))
            logs["d"] = float(l_d.detach())
        if not torch.isfinite(loss):
            raise FloatingPointError(f"loss tidak finite: {logs}")
        self.opt_g.zero_grad(set_to_none=True)
        loss.backward()
        self.opt_g.step()
        logs["total"] = float(loss.detach())
        return logs

    # ------------------------------------------------------------------ loop
    def fit(self, epochs: int | None = None, max_steps_per_epoch: int | None = None, verbose: bool = True):
        T = self.tcfg["train"]
        epochs = int(epochs if epochs is not None else T["epochs"])
        n_warm = int(T["pretrain_epochs"])
        self.G.train(); self.D.train()
        for ep in range(self.start_epoch, epochs):
            warm = ep < n_warm
            t0, agg = time.time(), {}
            for i, (lr, hr, _) in enumerate(self.train_dl):
                if max_steps_per_epoch and i >= max_steps_per_epoch:
                    break
                logs = self._step(lr.to(self.device, non_blocking=True), hr.to(self.device, non_blocking=True), warm)
                for k, v in logs.items():
                    agg.setdefault(k, []).append(v)
            val = validate(self.G, self.val_dl, self.mpu, self.device)
            rec = {"epoch": ep, "warmup": warm, "steps": len(agg["total"]), "sec": round(time.time() - t0, 1),
                   **{f"train_{k}": float(np.mean(v)) for k, v in agg.items()},
                   **{f"val_{k}": v for k, v in val.items()}}
            improved = val["rmse_m"] < self.best
            if improved:
                self.best = val["rmse_m"]
            rec["best"] = improved
            self.history.append(rec)
            if improved:
                self._save("best_G.pt", ep, val, g_only=True)
            self._save("last.pt", ep, val)
            with open(self.run_dir / "history.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            if verbose:
                print(f"ep {ep:3d} {'warm' if warm else 'gan '} | {rec['sec']:6.1f} s | total {rec['train_total']:.3e} "
                      f"| elev {rec['train_elev']:.2f} m² | val RMSE {val['rmse_m']:.3f} m MAE {val['mae_m']:.3f} m"
                      f"{' *' if improved else ''}")
        return self.history


def load_generator(ckpt_path, device="cpu"):
    """Muat G dari best_G.pt/last.pt untuk inferensi. Mengembalikan (G.eval(), info dict)."""
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    G = build_generator(ck["model"], ck["scale"]).to(device)
    G.load_state_dict(ck["G"])
    return G.eval(), {k: ck[k] for k in ("epoch", "val", "stage", "scale", "norm")}