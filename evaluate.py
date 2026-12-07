"""학습 없이, 저장된 모델로 테스트 데이터를 채점한다.

    python evaluate.py --model vgg19_bn --ckpt checkpoints/vgg19_bn_frozen_s0.pt
    python evaluate.py --model resnet18 --ckpt checkpoints/resnet18_s0.pt --data data_p2 --split test
                                                      # 다른 사람 데이터로 '처음 보는 사람' 평가

결과는 --out 폴더의 eval_results.csv, eval_by_condition.csv 에 추가된다.
"""
import argparse
import csv
import os
from types import SimpleNamespace

import torch

from train import test_one


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=["cnn", "resnet18", "vgg19_bn"])
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data", default="data", help="split 폴더(test 등)가 들어 있는 데이터 폴더")
    p.add_argument("--split", default="test")
    p.add_argument("--out", default="checkpoints")
    p.add_argument("--threads", type=int, default=None, help="CPU 코어 수 제한 (발열 줄이기)")
    args = p.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # test_one 은 args.data/test 를 읽으므로, 다른 split 을 채점할 때는 그 폴더를 test 로 본다
    data_root = args.data if args.split == "test" else os.path.join(args.data, "_eval_tmp")
    if args.split != "test":
        os.makedirs(data_root, exist_ok=True)
        link = os.path.join(data_root, "test")
        if not os.path.exists(link):
            os.symlink(os.path.abspath(os.path.join(args.data, args.split)), link, target_is_directory=True)
    targs = SimpleNamespace(data=data_root, batch=64, workers=0)
    tag = os.path.splitext(os.path.basename(args.ckpt))[0]
    print(f"[{tag}] {args.data}/{args.split} 채점")
    cond_rows = []
    acc, f1, ms = test_one(args.model, tag, args.ckpt, targs, dev, cond_rows)

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "eval_results.csv")
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["run", "model", "data", "split", "test_acc", "test_f1", "cpu_ms", "threads"])
        w.writerow([tag, args.model, args.data, args.split, f"{acc:.4f}", f"{f1:.4f}", f"{ms:.1f}",
                    torch.get_num_threads()])
    if cond_rows:
        path = os.path.join(args.out, "eval_by_condition.csv")
        new = not os.path.exists(path)
        with open(path, "a", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(cond_rows[0]))
            if new:
                w.writeheader()
            w.writerows(cond_rows)


if __name__ == "__main__":
    main()
