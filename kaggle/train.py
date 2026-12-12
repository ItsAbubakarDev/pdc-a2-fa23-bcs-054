"""FA23-BCS-054 - Food-101 classifier: training and retraining on Kaggle (GPU T4 x2).

The same script handles every run; the mode is decided automatically:
  first run  - the checkpoint dataset has no model.pt yet: fine-tune an ImageNet-pretrained
               ResNet-50 on all of train.txt for 15-20 epochs (Part-I training).
  retrain    - the checkpoint dataset has a model.pt: load it and train 5 more epochs on the
               new batch rows + 30,000 random train.txt images (Part-II).
  benchmark  - RUN_MODE = "benchmark": time one epoch on 1 GPU and one epoch on 2 GPUs.

Parallelism: PyTorch DistributedDataParallel (data parallel, one process per GPU, gradients
averaged with an NCCL all-reduce after every step), launched with torchrun from this file.

Outputs (in /kaggle/working): model.pt, metrics.json, split/train.txt, split/test.txt
(and benchmark.json in benchmark mode).
"""
import base64, csv, datetime, gzip, io, json, math, os, random, subprocess, sys, time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

# ----------------------------------------------------------------------------- settings
STUDENT_ID = "FA23-BCS-054"
SEED = 162448688                      # from config/FA23-BCS-054.json
TRAIN_FRAC, TEST_FRAC = 0.70, 0.20

RUN_MODE = "auto"                     # "auto" or "benchmark" (tools/stage_kernel.py sets it)
INJECTED = {}                         # filled in by tools/stage_kernel.py before each push

ARCH = "resnet50"
IMG_SIZE, RESIZE = 224, 256           # train/test crop; test = Resize(256) + CenterCrop(224)
CACHE_SHORT_SIDE = 256                # training images are pre-resized once to this short side
PER_GPU_BATCH = 128
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1

FIRST_BASE_LR = 0.08                  # SGD lr per 256 images, 1 warm-up epoch, then cosine
FIRST_MIN_EPOCHS, FIRST_MAX_EPOCHS = 15, 20
FIRST_TARGET_MINUTES = 55             # pick the epoch count (15-20) that fits about 55 minutes

RETRAIN_BASE_LR = 0.004
RETRAIN_EPOCHS = 5
RETRAIN_EXTRA = 30000                 # random train.txt images mixed with the new batch
RETRAIN_WARMUP_EPOCHS = 0.25

INPUT_ROOT = Path(os.environ.get("F101_INPUT", "/kaggle/input"))
WORK_DIR = Path(os.environ.get("F101_WORK", "/kaggle/working"))
TMP_DIR = Path(os.environ.get("F101_TMP", "/tmp/f101"))
RUN_MODE = os.environ.get("F101_RUN_MODE", RUN_MODE)

SMOKE = os.environ.get("F101_SMOKE") == "1"   # tiny CPU run for local testing only
if SMOKE:
    ARCH, IMG_SIZE, RESIZE, CACHE_SHORT_SIDE, PER_GPU_BATCH = "resnet18", 64, 72, 72, 8
    FIRST_MIN_EPOCHS, FIRST_MAX_EPOCHS, FIRST_TARGET_MINUTES = 2, 3, 0.5
    RETRAIN_EPOCHS, RETRAIN_EXTRA = 2, 30

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def log(*args):
    rank = os.environ.get("RANK")
    tag = f"[{time.strftime('%H:%M:%S')}]" + (f"[rank {rank}]" if rank is not None else "")
    print(tag, *args, flush=True)


# ----------------------------------------------------------------------------- split.py
def split(seed, food_dir, tr=0.70, te=0.20):
    """Verbatim copy of split() from split.py (Appendix A), so the kernel builds the same split."""
    meta = Path(food_dir) / "meta"
    classes = [l.strip() for l in open(meta / "classes.txt") if l.strip()]
    per = {c: [] for c in classes}
    for name in ("train.txt", "test.txt"):                  # all 1000 images per class
        for l in open(meta / name):
            if l.strip(): per[l.strip().split("/")[0]].append(l.strip())
    train, test, reserved = [], [], []
    for ci, c in enumerate(sorted(classes)):
        ids = sorted(per[c])
        random.Random(seed * 1000 + ci).shuffle(ids)        # stratified, deterministic
        a, b = round(len(ids) * tr), round(len(ids) * (tr + te))
        train += ids[:a]; test += ids[a:b]; reserved += ids[b:]
    return train, test, reserved


# ----------------------------------------------------------------------------- inputs
def walk_inputs():
    """Walk /kaggle/input without descending into the 101k-file images/ folders."""
    seen = set()
    for dirpath, dirnames, filenames in os.walk(INPUT_ROOT, followlinks=True):
        real = os.path.realpath(dirpath)
        if real in seen:
            dirnames[:] = []
            continue
        seen.add(real)
        dirnames[:] = sorted(d for d in dirnames if d != "images")
        yield Path(dirpath), set(filenames)


def find_food_dir():
    for d, files in walk_inputs():
        if d.name == "meta" and "classes.txt" in files and (d.parent / "images").is_dir():
            return d.parent
    raise FileNotFoundError(f"no Food-101 folder (meta/classes.txt + images/) under {INPUT_ROOT}")


def find_named(name, exclude=None):
    out = []
    for d, files in walk_inputs():
        if name in files and not (exclude and (d == exclude or exclude in d.parents)):
            out.append(d / name)
    return out


def read_batch_csv(text):
    rows = []
    reader = csv.DictReader(io.StringIO(text.lstrip("﻿")))
    for r in reader:
        r = {(k or "").strip().lower(): (v or "").strip() for k, v in r.items()}
        image_id, label = r.get("image_id", ""), r.get("label", "")
        if image_id.endswith(".jpg"):
            image_id = image_id[:-4]
        if image_id and label:
            rows.append((image_id, label))
    return rows


def load_batch(food_dir):
    """Return (batch_name, [(image_id, label), ...]) for a retrain run."""
    infos = find_named("batch_info.json", exclude=food_dir)
    info = json.loads(infos[0].read_text()) if infos else {}
    expected = INJECTED.get("build")
    embedded = INJECTED.get("batch_csv_gz_b64")
    if infos and info.get("batch", "none") != "none" and (not expected or info.get("build") == expected):
        log(f"batch dataset: {infos[0].parent} -> {info}")
        return info["batch"], read_batch_csv((infos[0].parent / info["file"]).read_text())
    if embedded:
        log(f"WARNING: mounted batch dataset is {info.get('build')!r}, this run is {expected!r}; "
            "Kaggle has not attached the new version yet -> using the copy Jenkins embedded in the script")
        text = gzip.decompress(base64.b64decode(embedded)).decode("utf-8")
        return INJECTED["batch_name"], read_batch_csv(text)
    raise RuntimeError("retrain run but no batch found (batch dataset still holds the placeholder)")


# ----------------------------------------------------------------------------- image cache
def _cache_one(job):
    src, dst, short = job
    if os.path.exists(dst):
        return None
    try:
        from PIL import Image
        with Image.open(src) as im:
            im = im.convert("RGB")
            w, h = im.size
            s = short / min(w, h)
            if s < 1:
                im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)
            tmp = dst + ".tmp"
            im.save(tmp, "JPEG", quality=92)
            os.replace(tmp, dst)
        return None
    except Exception as e:  # noqa: BLE001 - report and skip unreadable images
        return f"{src}: {e}"


def build_cache(items):
    """Pre-resize training images once (short side 256) so every epoch decodes small JPEGs.
    The Kaggle GPU machine has only 4 CPU cores, so JPEG decoding is the bottleneck."""
    import multiprocessing as mp
    cache = TMP_DIR / "cache"
    jobs, out = [], []
    for src, label in items:
        rel = Path(src).relative_to(Path(src).parents[1])            # class/xxxx.jpg
        dst = cache / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        jobs.append((str(src), str(dst), CACHE_SHORT_SIDE))
        out.append((str(dst), label))
    t = time.time()
    ctx = mp.get_context("fork") if "fork" in mp.get_all_start_methods() else mp.get_context()
    bad = set()
    with ctx.Pool(os.cpu_count() or 2) as pool:
        for i, err in enumerate(pool.imap_unordered(_cache_one, jobs, chunksize=64), 1):
            if err:
                log("WARNING cannot read", err)
                bad.add(err.split(":")[0])
            if i % 10000 == 0:
                log(f"  cached {i}/{len(jobs)} images ({time.time() - t:.0f}s)")
    log(f"image cache ready: {len(jobs) - len(bad)} images in {time.time() - t:.0f}s")
    return [(d, l) for (s, _, _), (d, l) in zip(jobs, out) if s not in bad]


# ----------------------------------------------------------------------------- model / data
def build_model(arch, num_classes, pretrained):
    import torchvision
    m = torchvision.models.get_model(arch, weights="DEFAULT" if pretrained else None)
    if isinstance(getattr(m, "fc", None), nn.Linear):
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif isinstance(getattr(m, "classifier", None), nn.Sequential):
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    elif isinstance(getattr(m, "classifier", None), nn.Linear):
        m.classifier = nn.Linear(m.classifier.in_features, num_classes)
    else:
        raise ValueError(f"unsupported architecture {arch}")
    return m


class ListDataset(Dataset):
    def __init__(self, items, tf):
        self.items, self.tf = items, tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        from PIL import Image
        path, label = self.items[i]
        with Image.open(path) as im:
            return self.tf(im.convert("RGB")), label


def transforms_for(train):
    from torchvision import transforms as T
    if train:   # uint8 tensors; normalisation happens on the GPU to save CPU time
        return T.Compose([T.RandomResizedCrop(IMG_SIZE, scale=(0.25, 1.0)),
                          T.RandomHorizontalFlip(), T.PILToTensor()])
    return T.Compose([T.Resize(RESIZE), T.CenterCrop(IMG_SIZE), T.PILToTensor()])


# ----------------------------------------------------------------------------- worker
def worker(plan_path, dp_gpus=0):
    """One training process. Under torchrun there is one per GPU (DDP). dp_gpus>1 is the
    single-process nn.DataParallel fallback used only if this file cannot be re-launched."""
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.utils.data.distributed import DistributedSampler

    plan = json.loads(Path(plan_path).read_text())
    distributed = "RANK" in os.environ
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    cuda = torch.cuda.is_available()
    device = torch.device("cuda", local) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(local)
        torch.backends.cudnn.benchmark = True
    if distributed:
        dist.init_process_group("nccl" if cuda else "gloo", timeout=datetime.timedelta(minutes=30))
    gpus_used = world if distributed else max(1, dp_gpus)
    torch.manual_seed(plan["seed"] + rank)
    random.seed(plan["seed"] + rank)

    # ---- model
    model = build_model(plan["arch"], len(plan["classes"]), plan["pretrained"])
    if plan["init_checkpoint"]:
        ck = torch.load(plan["init_checkpoint"], map_location="cpu")
        model.load_state_dict(ck["state_dict"])
        log("loaded checkpoint", plan["init_checkpoint"])
    model.to(device)
    if cuda:
        model = model.to(memory_format=torch.channels_last)
    if distributed:
        net = DDP(model, device_ids=[local] if cuda else None)
    elif dp_gpus > 1:
        net = nn.DataParallel(model)
    else:
        net = model

    # ---- data
    per_step = PER_GPU_BATCH * (dp_gpus if dp_gpus > 1 else 1)
    global_batch = per_step * (world if distributed else 1)
    cpus = os.cpu_count() or 2
    workers = int(os.environ.get("F101_LOADER_WORKERS", max(2, cpus // (world if distributed else 1))))
    train_ds = ListDataset(plan["train"], transforms_for(True))
    sampler = DistributedSampler(train_ds, num_replicas=world, rank=rank, shuffle=True,
                                 seed=plan["seed"], drop_last=True) if distributed else None
    loader = DataLoader(train_ds, batch_size=per_step, sampler=sampler, shuffle=sampler is None,
                        num_workers=workers, pin_memory=cuda, drop_last=True,
                        persistent_workers=workers > 0, prefetch_factor=4 if workers > 0 else None)
    steps_per_epoch = len(loader)
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1) * 255
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1) * 255

    def prep(x):
        x = (x.to(device, non_blocking=True).float() - mean) / std
        return x.contiguous(memory_format=torch.channels_last) if cuda else x

    # ---- optimiser: SGD + nesterov, no weight decay on BN/bias, warm-up + cosine schedule
    decay = [p for p in model.parameters() if p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim <= 1]
    peak_lr = plan["base_lr"] * global_batch / 256
    opt = torch.optim.SGD([{"params": decay, "weight_decay": WEIGHT_DECAY},
                           {"params": no_decay, "weight_decay": 0.0}],
                          lr=peak_lr, momentum=0.9, nesterov=True)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=cuda)
    crit = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    warm = plan["warmup_epochs"]

    def lr_at(step, total_epochs):
        e = step / steps_per_epoch
        if e < warm:
            return peak_lr * (0.1 + 0.9 * e / warm)
        p = min(1.0, (e - warm) / max(1e-8, total_epochs - warm))
        return peak_lr * 0.5 * (1 + math.cos(math.pi * p))

    if rank == 0:
        log(f"mode={plan['mode']} arch={plan['arch']} gpus={gpus_used} train_images={len(train_ds)} "
            f"global_batch={global_batch} steps/epoch={steps_per_epoch} peak_lr={peak_lr:.4f} "
            f"loader_workers/process={workers}")

    # ---- training
    total_epochs, epoch, step, epoch_secs = plan["epochs"], 0, 0, []
    steady_rate = None
    while epoch < total_epochs:
        if sampler is not None:
            sampler.set_epoch(epoch)
        net.train()
        t_ep, loss_sum, t_steady = time.time(), torch.zeros((), device=device), None
        for i, (x, y) in enumerate(loader):
            if i == 20:
                t_steady = time.time()
            lr = lr_at(step, total_epochs)
            for g in opt.param_groups:
                g["lr"] = lr
            x, y = prep(x), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=cuda):
                loss = crit(net(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            loss_sum += loss.detach()
            step += 1
            if rank == 0 and (i % 100 == 0 or i == steps_per_epoch - 1):
                log(f"epoch {epoch + 1}/{total_epochs} step {i + 1}/{steps_per_epoch} "
                    f"loss {loss.item():.4f} lr {lr:.5f}")
        if cuda:
            torch.cuda.synchronize()
        secs = time.time() - t_ep
        epoch_secs.append(secs)
        if t_steady and steps_per_epoch > 20:
            steady_rate = (steps_per_epoch - 20) * global_batch / (time.time() - t_steady)
        if rank == 0:
            log(f"== epoch {epoch + 1}/{total_epochs} done in {secs:.1f}s "
                f"({steps_per_epoch * global_batch / secs:.0f} img/s, steady {steady_rate or 0:.0f} img/s) "
                f"mean loss {loss_sum.item() / steps_per_epoch:.4f}")
        epoch += 1

        if plan.get("adaptive") and epoch == 1:      # choose 15-20 epochs to fit the time budget
            a = plan["adaptive"]
            left = a["target_minutes"] * 60 - (time.time() - plan["t0"]) - 120
            n = max(a["min"], min(a["max"], 1 + int(left // secs)))
            t = torch.tensor([n], device=device)
            if distributed:
                dist.broadcast(t, src=0)
            total_epochs = int(t.item())
            if rank == 0:
                log(f"epoch time {secs:.0f}s -> training for {total_epochs} epochs in total")

    # ---- evaluation on the full test split (sharded across GPUs, no padding)
    result = {"epochs": total_epochs, "epoch_seconds": [round(s, 1) for s in epoch_secs],
              "steady_img_per_s": round(steady_rate or 0, 1), "global_batch": global_batch,
              "gpus": gpus_used, "train_images": len(train_ds)}
    if plan["test"]:
        t_eval = time.time()
        shard = plan["test"][rank::world] if distributed else plan["test"]
        test_loader = DataLoader(ListDataset(shard, transforms_for(False)), batch_size=256,
                                 num_workers=workers, pin_memory=cuda)
        eval_net = nn.DataParallel(model) if (dp_gpus > 1 and not distributed) else model
        eval_net.eval()
        correct = torch.zeros((), dtype=torch.long, device=device)
        total = torch.zeros((), dtype=torch.long, device=device)
        with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=cuda):
            for x, y in test_loader:
                pred = eval_net(prep(x)).argmax(1)
                correct += (pred == y.to(device)).sum()
                total += y.numel()
        if distributed:
            both = torch.stack([correct, total])
            dist.all_reduce(both)
            correct, total = both[0], both[1]
        result["accuracy"] = correct.item() / max(1, total.item())
        result["test_images"] = total.item()
        if rank == 0:
            log(f"TEST top-1 accuracy = {result['accuracy']:.4f} on {total.item()} images "
                f"({time.time() - t_eval:.0f}s)")

    if rank == 0:
        if plan["save_path"]:
            state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
            torch.save({"arch": plan["arch"], "classes": plan["classes"], "img_size": IMG_SIZE,
                        "resize": RESIZE, "mean": MEAN, "std": STD, "state_dict": state},
                       plan["save_path"])
            log("saved", plan["save_path"])
        Path(plan["result_path"]).write_text(json.dumps(result))
    if distributed:
        dist.barrier()
        dist.destroy_process_group()


# ----------------------------------------------------------------------------- launcher
def run_workers(plan, nproc):
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    plan_path = TMP_DIR / "plan.json"
    plan_path.write_text(json.dumps(plan))
    if Path(plan["result_path"]).exists():
        Path(plan["result_path"]).unlink()
    script = globals().get("__file__")
    if script and str(script).endswith(".py") and Path(script).is_file():
        env = os.environ.copy()
        env.setdefault("NCCL_P2P_DISABLE", "1")   # avoids P2P hangs seen on some cloud T4 pairs
        env.setdefault("OMP_NUM_THREADS", "1")
        import socket
        with socket.socket() as s:                 # free local port for the rendezvous
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        cmd = [sys.executable, "-m", "torch.distributed.run", "--nnodes=1", "--node_rank=0",
               "--master_addr=127.0.0.1", f"--master_port={port}", f"--nproc_per_node={nproc}",
               str(Path(script).resolve()), "--worker", str(plan_path)]
        log("launching:", " ".join(cmd))
        subprocess.run(cmd, check=True, env=env)
    else:
        log(f"cannot re-launch this file -> single-process DataParallel on {nproc} GPU(s)")
        worker(plan_path, dp_gpus=nproc)
    return json.loads(Path(plan["result_path"]).read_text())


def gpu_report():
    n = torch.cuda.device_count()
    names = [torch.cuda.get_device_name(i) for i in range(n)]
    log(f"python {sys.version.split()[0]}  torch {torch.__version__}  CPU cores {os.cpu_count()}")
    log(f"GPU count: {n}  {names}")
    try:
        print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30).stdout, flush=True)
    except Exception:  # noqa: BLE001
        pass
    return n


def launcher():
    t0 = time.time()
    log(f"===== {STUDENT_ID} Food-101 run, RUN_MODE={RUN_MODE}, injected={ {k: v for k, v in INJECTED.items() if 'csv' not in k} }")
    n_gpu = gpu_report()
    nproc = n_gpu if n_gpu > 0 else (2 if SMOKE else 1)
    if not SMOKE and n_gpu < 2:
        log("WARNING: expected GPU T4 x2 but found", n_gpu, "GPU(s)")

    food = find_food_dir()
    log("Food-101 folder:", food)
    classes = sorted(l.strip() for l in open(food / "meta" / "classes.txt") if l.strip())
    cls_idx = {c: i for i, c in enumerate(classes)}
    train_ids, test_ids, _ = split(SEED, food, TRAIN_FRAC, TEST_FRAC)
    log(f"split: train={len(train_ids)} test={len(test_ids)}")
    if not SMOKE:
        assert (len(train_ids), len(test_ids)) == (70700, 20200), "unexpected split size"
    (WORK_DIR / "split").mkdir(parents=True, exist_ok=True)
    (WORK_DIR / "split" / "train.txt").write_text("\n".join(train_ids))
    (WORK_DIR / "split" / "test.txt").write_text("\n".join(test_ids))

    def item(image_id, label):
        return (str(food / "images" / f"{image_id}.jpg"), cls_idx[label])

    test_items = [item(i, i.split("/")[0]) for i in test_ids]       # originals, like the web app
    ckpts = find_named("model.pt", exclude=food)
    mode = "benchmark" if RUN_MODE == "benchmark" else ("retrain" if ckpts else "first")
    log("mode:", mode, "| checkpoint:", ckpts[0] if ckpts else None)
    build = INJECTED.get("build")
    base = dict(arch=ARCH, classes=classes, t0=t0, seed=SEED, mode=mode,
                result_path=str(TMP_DIR / "result.json"), save_path=str(WORK_DIR / "model.pt"))

    if mode in ("first", "benchmark") and not SMOKE:
        build_model(ARCH, len(classes), pretrained=True)            # download weights once
    pretrained = not SMOKE

    if mode == "benchmark":
        train_items = build_cache([item(i, i.split("/")[0]) for i in train_ids])
        times = {}
        for n in sorted({1, nproc}):
            plan = dict(base, train=train_items, test=[], epochs=1, adaptive=None, warmup_epochs=1,
                        base_lr=FIRST_BASE_LR, pretrained=pretrained, init_checkpoint=None, save_path=None)
            res = run_workers(plan, n)
            times[n] = res
            log(f"BENCHMARK {n} GPU(s): one epoch = {res['epoch_seconds'][0]:.1f}s, "
                f"steady {res['steady_img_per_s']:.0f} img/s")
        out = {"student_id": STUDENT_ID, "images_per_epoch": len(train_items), "runs": times}
        if nproc > 1:
            out["speedup"] = round(times[1]["epoch_seconds"][0] / times[nproc]["epoch_seconds"][0], 2)
            out["efficiency"] = round(out["speedup"] / nproc, 2)
            log(f"SPEEDUP 1 -> {nproc} GPUs: {out['speedup']}x (efficiency {out['efficiency']})")
        (WORK_DIR / "benchmark.json").write_text(json.dumps(out, indent=2))
        log(f"total kernel time {(time.time() - t0) / 60:.1f} min")
        return

    if mode == "first":
        train_items = build_cache([item(i, i.split("/")[0]) for i in train_ids])
        plan = dict(base, train=train_items, test=test_items, epochs=FIRST_MAX_EPOCHS,
                    adaptive=dict(target_minutes=FIRST_TARGET_MINUTES, min=FIRST_MIN_EPOCHS,
                                  max=FIRST_MAX_EPOCHS),
                    warmup_epochs=1, base_lr=FIRST_BASE_LR, pretrained=pretrained, init_checkpoint=None)
        res = run_workers(plan, nproc)
        metrics = {"accuracy": round(res["accuracy"], 4), "model_version": build or "build-0",
                   "trained_on_batch": "none", "gpus": res["gpus"],
                   "train_minutes": round((time.time() - t0) / 60, 1), "student_id": STUDENT_ID}
    else:
        ck = torch.load(ckpts[0], map_location="cpu")
        prev = ck.get("metrics") or json.loads((ckpts[0].parent / "metrics.json").read_text())
        log("previous model:", prev)
        batch_name, rows = load_batch(food)
        test_set = set(test_ids)
        batch_items, skipped = [], 0
        for image_id, label in rows:
            if label not in cls_idx or image_id in test_set:   # never train on test images
                skipped += 1
                continue
            path, idx = item(image_id, label)
            if not os.path.exists(path):
                skipped += 1
                continue
            batch_items.append((path, idx))
        log(f"batch {batch_name}: {len(rows)} rows, {len(batch_items)} usable, {skipped} skipped")
        rng = random.Random(f"{SEED}-{build or time.time()}")
        extra = rng.sample(train_ids, min(RETRAIN_EXTRA, len(train_ids)))
        train_items = build_cache(batch_items + [item(i, i.split("/")[0]) for i in extra])
        plan = dict(base, train=train_items, test=test_items, epochs=RETRAIN_EPOCHS, adaptive=None,
                    warmup_epochs=RETRAIN_WARMUP_EPOCHS, base_lr=RETRAIN_BASE_LR, pretrained=False,
                    init_checkpoint=str(ckpts[0]), seed=SEED + len(train_items))
        res = run_workers(plan, nproc)
        metrics = {"accuracy": round(res["accuracy"], 4),
                   "model_version": build or time.strftime("manual-%Y%m%d-%H%M%S"),
                   "trained_on_batch": batch_name,
                   "gpus": prev["gpus"], "train_minutes": prev["train_minutes"],   # first run, unchanged
                   "student_id": STUDENT_ID,
                   "previous_accuracy": prev["accuracy"], "previous_model_version": prev["model_version"],
                   "retrain_minutes": round((time.time() - t0) / 60, 1), "retrain_gpus": res["gpus"],
                   "batch_rows_used": len(batch_items)}

    metrics.update(arch=ARCH, epochs=res["epochs"], epoch_seconds=res["epoch_seconds"],
                   steady_img_per_s=res["steady_img_per_s"], test_images=res.get("test_images"),
                   created_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    ck = torch.load(WORK_DIR / "model.pt", map_location="cpu")
    ck["metrics"] = metrics                                   # the checkpoint carries its own metrics
    torch.save(ck, WORK_DIR / "model.pt")
    (WORK_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    log("metrics.json:", json.dumps(metrics))
    log(f"FINISHED {mode}: accuracy {metrics['accuracy']:.4f}, kernel time {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--worker":
        worker(sys.argv[2])
    else:
        launcher()
