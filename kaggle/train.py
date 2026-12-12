"""Food-101 training on Kaggle (script kernel, GPU T4 x2).

No model.pt mounted -> first run: ImageNet ResNet-50 on all of train.txt.
model.pt mounted    -> retrain: 5 epochs on the new batch + 30,000 train images.
"""
import csv, json, os, random, subprocess, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from PIL import Image
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from torchvision import models, transforms

# Jenkins rewrites these two lines before every push
RUN_ID = "0"
BATCH_NAME = "none"

STUDENT_ID = "FA23-BCS-073"
SEED = 1871224547
EPOCHS_FIRST = 18
EPOCHS_RETRAIN = 5
N_OLD = 30_000
BATCH_PER_GPU = 64
BENCHMARK = True  # 1-GPU vs 2-GPU epoch timing, first run only
INPUT = "/kaggle/input"
OUT = Path("/kaggle/working")

NORM = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
TRAIN_TF = transforms.Compose([transforms.RandomResizedCrop(224, scale=(0.5, 1.0)),
                               transforms.RandomHorizontalFlip(),
                               transforms.ToTensor(), NORM])
# app/app.py MUST use exactly the same transform as this one
EVAL_TF = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
                              transforms.ToTensor(), NORM])


def find_inputs():
    """Locate Food-101 and our files wherever Kaggle mounts them."""
    food, files = None, {}
    for root, dirs, names in os.walk(INPUT, followlinks=True):
        if "meta" in dirs and "images" in dirs:
            food = Path(root)
            dirs.remove("images")  # do not list 101k files
        for n in names:
            files[n] = Path(root) / n
    assert food is not None, "Food-101 dataset is not attached"
    return food, files


def split(food):
    """Same logic as split.py (Kaggle only uploads this one file)."""
    meta = food / "meta"
    classes = [l.strip() for l in open(meta / "classes.txt") if l.strip()]
    per = {c: [] for c in classes}
    for name in ("train.txt", "test.txt"):
        for l in open(meta / name):
            if l.strip():
                per[l.strip().split("/")[0]].append(l.strip())
    train, test = [], []
    for ci, c in enumerate(sorted(classes)):
        ids = sorted(per[c])
        random.Random(SEED * 1000 + ci).shuffle(ids)
        a, b = round(len(ids) * 0.7), round(len(ids) * (0.7 + 0.2))
        train += ids[:a]
        test += ids[a:b]
    return sorted(classes), train, test


class Food(Dataset):
    def __init__(self, items, food, tf):
        self.items, self.food, self.tf = items, food, tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        image_id, label = self.items[i]
        with Image.open(self.food / "images" / f"{image_id}.jpg") as im:
            return self.tf(im.convert("RGB")), label


def build_model(n_classes, pretrained):
    weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model = models.resnet50(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    return model


def prefetch_weights():
    """Download once in the parent so the two processes do not race."""
    models.ResNet50_Weights.IMAGENET1K_V2.get_state_dict(progress=False)


def worker(rank, world, job):
    """One process per GPU."""
    cuda = job["cuda"]
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(job["port"]))
    dist.init_process_group("nccl" if cuda else "gloo", rank=rank, world_size=world)
    device = torch.device(f"cuda:{rank}" if cuda else "cpu")
    if cuda:
        torch.cuda.set_device(rank)
        torch.backends.cudnn.benchmark = True
    torch.manual_seed((SEED + rank) % 2**31)

    model = build_model(len(job["classes"]), pretrained=job["resume"] is None)
    if job["resume"]:
        ckpt = torch.load(job["resume"], map_location="cpu", weights_only=True)
        assert ckpt["classes"] == job["classes"], "class order changed"
        model.load_state_dict(ckpt["state_dict"])
        del ckpt
    model = DDP(model.to(device), device_ids=[rank] if cuda else None)

    n_workers = max(1, (os.cpu_count() or 4) // world)
    data = Food(job["train"], job["food"], TRAIN_TF)
    sampler = DistributedSampler(data, num_replicas=world, rank=rank, seed=SEED % 2**31)
    loader = DataLoader(data, batch_size=BATCH_PER_GPU, sampler=sampler, drop_last=True,
                        num_workers=n_workers, pin_memory=cuda, persistent_workers=True)

    opt = torch.optim.AdamW(model.parameters(), lr=job["lr"], weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=job["lr"], total_steps=job["epochs"] * len(loader), pct_start=0.2)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)

    dist.barrier()
    start = time.time()
    for epoch in range(job["epochs"]):
        model.train()
        sampler.set_epoch(epoch)
        t, total = time.time(), 0.0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=cuda):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        if rank == 0:
            print(f"[{world} GPU] epoch {epoch + 1}/{job['epochs']} "
                  f"loss {total / len(loader):.3f} time {time.time() - t:.0f}s", flush=True)
    dist.barrier()
    result = {"train_seconds": time.time() - start}

    if job["test"]:
        net = model.module
        for buf in net.buffers():  # evaluate exactly what rank 0 will save
            dist.broadcast(buf, 0)
        net.eval()
        test_loader = DataLoader(Food(job["test"][rank::world], job["food"], EVAL_TF),
                                 batch_size=2 * BATCH_PER_GPU, num_workers=n_workers)
        correct = torch.zeros(1, device=device)
        with torch.no_grad(), torch.autocast(device.type, enabled=cuda):
            for x, y in test_loader:
                correct += (net(x.to(device)).argmax(1) == y.to(device)).sum()
        dist.all_reduce(correct)
        result["accuracy"] = correct.item() / len(job["test"])

    if rank == 0:
        if job["save"]:
            torch.save({"state_dict": {k: v.cpu() for k, v in model.module.state_dict().items()},
                        "classes": job["classes"]}, job["save"],
                       _use_new_zipfile_serialization=False)  # not a zip, so Kaggle never unpacks it
        Path(job["result"]).write_text(json.dumps(result))
    dist.destroy_process_group()


def run(world, job):
    job = dict(job, result=str(OUT / f"_result_{world}.json"), port=29500 + world)
    # "fork" works in Kaggle scripts; the parent must not touch CUDA before this
    mp.start_processes(worker, args=(world, job), nprocs=world, start_method="fork")
    result = json.loads(Path(job["result"]).read_text())
    os.remove(job["result"])
    return result


def count_gpus():
    try:
        lines = subprocess.check_output(["nvidia-smi", "-L"], text=True).strip().splitlines()
    except (OSError, subprocess.CalledProcessError):
        lines = []
    print(f"GPU count: {len(lines)}", *lines, sep="\n", flush=True)
    return len(lines)


def main(require_gpus=2):
    n_gpu = count_gpus()
    assert n_gpu >= require_gpus, "Need GPU T4 x2: push with --accelerator NvidiaTeslaT4"
    world = 2
    food, files = find_inputs()
    classes, train_ids, test_ids = split(food)
    idx = {c: i for i, c in enumerate(classes)}
    train = [(i, idx[i.split("/")[0]]) for i in train_ids]
    test = [(i, idx[i.split("/")[0]]) for i in test_ids]
    print(f"train={len(train)} test={len(test)}", flush=True)

    old_model = files.get("model.pt")
    if RUN_ID != "0":  # started by Jenkins: fail loudly on a stale or missing mount
        assert old_model, "checkpoint dataset has no model.pt"
        assert f"run_{RUN_ID}.txt" in files, "stale batch dataset version mounted"

    job = {"classes": classes, "food": food, "cuda": n_gpu > 0, "test": test,
           "save": str(OUT / "model.pt"), "resume": None}
    extra = {}

    if old_model is None:
        print("FIRST RUN: ImageNet weights, full train.txt", flush=True)
        prefetch_weights()
        if BENCHMARK:
            with ThreadPoolExecutor(16) as pool:  # warm the file cache for a fair test
                list(pool.map(lambda i: len((food / "images" / f"{i}.jpg").read_bytes()), train_ids))
            bench = dict(job, train=train, epochs=1, lr=3e-4, test=None, save=None)
            one = run(1, bench)["train_seconds"]
            two = run(2, bench)["train_seconds"]
            extra["speedup"] = {"epoch_1gpu_s": round(one, 1), "epoch_2gpu_s": round(two, 1),
                                "speedup": round(one / two, 2)}
            print("SPEEDUP", extra["speedup"], flush=True)
        job.update(train=train, epochs=EPOCHS_FIRST, lr=4e-4)
    else:
        assert BATCH_NAME != "none" and f"{BATCH_NAME}.csv" in files, "no batch CSV mounted"
        print(f"RETRAIN on {BATCH_NAME}", flush=True)
        with open(files[f"{BATCH_NAME}.csv"], newline="", encoding="utf-8-sig") as f:
            batch = [(r["image_id"].strip(), idx[r["label"].strip()]) for r in csv.DictReader(f)]
        test_set = set(test_ids)
        batch = [b for b in batch if b[0] not in test_set]  # never train on test images
        batch_set = {b[0] for b in batch}
        pool = [t for t in train if t[0] not in batch_set]
        old = random.Random(int(RUN_ID)).sample(pool, min(N_OLD, len(pool)))
        print(f"batch rows={len(batch)} old rows={len(old)}", flush=True)
        job.update(train=batch + old, epochs=EPOCHS_RETRAIN, lr=5e-5, resume=str(old_model))

    previous = None
    if old_model is not None:  # gpus/train_minutes must keep their first-run values
        previous = json.loads(files["metrics.json"].read_text())

    start = time.time()
    result = run(world, job)
    minutes = round((time.time() - start) / 60, 1)

    metrics = {
        "accuracy": round(result["accuracy"], 4),
        "model_version": f"build-{RUN_ID}",
        "trained_on_batch": BATCH_NAME if previous else "none",
        "gpus": previous["gpus"] if previous else world,
        "train_minutes": previous["train_minutes"] if previous else minutes,
        "student_id": STUDENT_ID,
        "run_id": RUN_ID,
        "this_run_minutes": minutes,
        **({"speedup": previous["speedup"]} if previous and "speedup" in previous else extra),
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
