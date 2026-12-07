"""눈 뜸/감음 이진분류 학습 — 기본 CNN, ResNet-18, VGG-19-BN 비교.

데이터 폴더 구조 (split_data.py 가 만든다):
    data/train/closed, data/train/open
    data/val/closed,   data/val/open
    data/test/closed,  data/test/open

사용 예:
    python train.py                                   # 3개 모델 x 시드 3개, 전체 미세조정
    python train.py --freeze                          # 전이학습 모델은 본체 고정, 마지막 층만 학습
    python train.py --models resnet18 --seeds 0       # 빠른 확인
    python train.py --threads 6                       # CPU 코어를 6개만 사용 (노트북 발열 줄이기)

결과: checkpoints/results.csv (모델별 점수), checkpoints/by_condition.csv (안경·모자후드·조명별 점수)
"""
import argparse
import csv
import os
import random
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

IMG = 112
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]  # ImageNet 통계
CLOSED = 0  # ImageFolder 는 폴더 이름 알파벳순 → closed=0, open=1

train_tf = transforms.Compose([
    transforms.Resize((IMG, IMG)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.4, contrast=0.4),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
test_tf = transforms.Compose([
    transforms.Resize((IMG, IMG)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def basic_cnn():
    """처음부터 학습하는 기본 CNN (비교 기준)."""
    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),
                             nn.ReLU(), nn.MaxPool2d(2))
    return nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, 2))


def build(name, pretrained=True):
    """모델 이름으로 2클래스 분류 모델을 만든다. 추론 시에는 pretrained=False."""
    w = "IMAGENET1K_V1" if pretrained else None
    if name == "cnn":
        return basic_cnn()
    if name == "resnet18":
        m = models.resnet18(weights=w)
        m.fc = nn.Linear(m.fc.in_features, 2)
        return m
    if name == "vgg19_bn":
        m = models.vgg19_bn(weights=w)
        m.classifier[6] = nn.Linear(4096, 2)
        return m
    raise ValueError(f"알 수 없는 모델: {name}")


def head_of(model, name):
    return model.fc if name == "resnet18" else model.classifier[6]


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


@torch.no_grad()
def predict(model, loader, dev):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps += model(x.to(dev)).argmax(1).cpu().tolist()
        ys += y.tolist()
    return ys, ps


def load_split(args, split, tf, shuffle):
    ds = datasets.ImageFolder(os.path.join(args.data, split), tf)
    assert ds.class_to_idx == {"closed": 0, "open": 1}, ds.class_to_idx
    loader = DataLoader(ds, batch_size=args.batch if shuffle else 64,
                        shuffle=shuffle, num_workers=args.workers)
    return ds, loader


def train_one(name, seed, args, dev):
    set_seed(seed)
    tr_ds, tr = load_split(args, "train", train_tf, True)
    _, va = load_split(args, "val", test_tf, False)

    model = build(name).to(dev)
    frozen = args.freeze and name != "cnn"
    if frozen:
        for p in model.parameters():
            p.requires_grad = False
        for p in head_of(model, name).parameters():
            p.requires_grad = True
    if name == "cnn":
        lr = 1e-3
    else:
        lr = 3e-3 if frozen else 1e-4  # 본체 고정이면 마지막 층만 크게, 전체 미세조정은 작게
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)

    # 클래스 가중 손실: 뜸 이미지가 훨씬 많아도 감음을 무시하지 않게 한다
    counts = torch.bincount(torch.tensor(tr_ds.targets), minlength=2).float()
    weight = (counts.sum() / (2 * counts.clamp(min=1))).to(dev)
    loss_fn = nn.CrossEntropyLoss(weight=weight)

    tag = f"{name}{'_frozen' if frozen else ''}_s{seed}"
    ckpt = os.path.join(args.out, f"{tag}.pt")
    best, wait = -1.0, 0
    started, epochs_run = time.time(), 0
    for ep in range(args.epochs):
        model.train()
        if frozen:
            model.eval()                      # 고정한 본체의 BatchNorm 통계는 그대로 둔다
            head_of(model, name).train()
        t0, total = time.time(), 0.0
        for x, y in tr:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * x.size(0)
        sched.step()
        epochs_run += 1

        ys, ps = predict(model, va, dev)
        f1 = f1_score(ys, ps, pos_label=CLOSED)
        print(f"[{tag}] ep {ep + 1:02d} loss={total / len(tr_ds):.4f} val_F1={f1:.4f} "
              f"({time.time() - t0:.0f}s)")
        if f1 > best:
            best, wait = f1, 0
            torch.save(model.state_dict(), ckpt)
        else:
            wait += 1
            if wait >= args.patience:
                print(f"  조기 종료 (검증 F1 {args.patience}에폭 동안 개선 없음)")
                break
    train_s = time.time() - started
    print(f"  학습 시간 {train_s / 60:.1f}분 ({epochs_run}에폭, CPU 코어 {torch.get_num_threads()}개)")
    return tag, ckpt, best, train_s, epochs_run


@torch.no_grad()
def cpu_latency_ms(model, runs=20):
    """양쪽 눈 2장을 한 번에 넣었을 때 CPU 추론 시간(ms) — 실험 D."""
    model = model.to("cpu").eval()
    x = torch.randn(2, 3, IMG, IMG)
    for _ in range(3):
        model(x)
    t0 = time.perf_counter()
    for _ in range(runs):
        model(x)
    return (time.perf_counter() - t0) / runs * 1000


def conditions(path):
    """파일 이름 사람_안경_모자후드_조명_세션_라벨_번호_눈.jpg 에서 조건을 읽는다."""
    parts = os.path.basename(path).split("_")
    if len(parts) < 8:
        return {}
    return {"person": parts[0], "glasses": parts[1], "headwear": parts[2], "light": parts[3]}


def score(ys, ps):
    acc = accuracy_score(ys, ps)
    f1 = f1_score(ys, ps, pos_label=CLOSED) if CLOSED in ys else float("nan")
    return acc, f1


def test_one(name, tag, ckpt, args, dev, cond_rows):
    model = build(name, pretrained=False)
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    model.to(dev)
    ds, loader = load_split(args, "test", test_tf, False)
    ys, ps = predict(model, loader, dev)
    acc, f1 = score(ys, ps)
    cm = confusion_matrix(ys, ps, labels=[0, 1])
    ms = cpu_latency_ms(model)
    print(f"  TEST 눈 이미지 {len(ys)}장 | 정확도 {acc:.4f} | F1(감음) {f1:.4f} | CPU {ms:.1f}ms")
    print(f"  혼동 행렬 [행=정답 closed, open / 열=예측]\n{cm}")

    groups = defaultdict(lambda: ([], []))
    for (path, _), y, p in zip(ds.samples, ys, ps):
        for key, value in conditions(path).items():
            groups[key, value][0].append(y)
            groups[key, value][1].append(p)
    for (key, value), (gy, gp) in sorted(groups.items()):
        g_acc, g_f1 = score(gy, gp)
        cond_rows.append({"run": tag, "condition": key, "value": value, "images": len(gy),
                          "acc": f"{g_acc:.4f}", "f1_closed": f"{g_f1:.4f}"})
        print(f"    {key:8s}={value:10s} {len(gy):5d}장  정확도 {g_acc:.4f}  F1 {g_f1:.4f}")
    return acc, f1, ms


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="checkpoints")
    p.add_argument("--models", nargs="+", default=["cnn", "resnet18", "vgg19_bn"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--freeze", action="store_true",
                   help="ResNet-18·VGG-19-BN 본체를 고정하고 마지막 층만 학습")
    p.add_argument("--threads", type=int, default=None,
                   help="CPU 학습에 쓸 코어 수 (노트북 발열이 심하면 절반 정도로)")
    args = p.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev)

    result_path = os.path.join(args.out, "results.csv")
    new_file = not os.path.exists(result_path)
    summary, cond_rows = {}, []
    with open(result_path, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["run", "model", "seed", "frozen", "val_f1", "test_acc", "test_f1", "cpu_ms",
                        "train_min", "epochs", "threads"])
        for name in args.models:
            for seed in args.seeds:
                tag, ckpt, val_f1, train_s, epochs_run = train_one(name, seed, args, dev)
                acc, f1, ms = test_one(name, tag, ckpt, args, dev, cond_rows)
                w.writerow([tag, name, seed, args.freeze and name != "cnn",
                            f"{val_f1:.4f}", f"{acc:.4f}", f"{f1:.4f}", f"{ms:.1f}",
                            f"{train_s / 60:.1f}", epochs_run, torch.get_num_threads()])
                f.flush()
                summary.setdefault(tag.rsplit("_s", 1)[0], []).append((acc, f1, ms))

    if cond_rows:
        with open(os.path.join(args.out, "by_condition.csv"), "a", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(cond_rows[0]))
            if f.tell() == 0:
                w.writeheader()
            w.writerows(cond_rows)

    print("\n===== 요약 (테스트, 시드 평균 ± 표준편차) =====")
    for run, rows in summary.items():
        a, f1s, ms = (np.array(c) for c in zip(*rows))
        print(f"{run:18s} 정확도 {a.mean():.4f} ± {a.std():.4f} | F1 {f1s.mean():.4f} ± {f1s.std():.4f}"
              f" | {ms.mean():.1f} ms")


if __name__ == "__main__":
    main()
