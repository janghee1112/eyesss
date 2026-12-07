"""data/raw 의 눈 이미지를 촬영 세션 단위로 train / val / test 로 나눈다.

연속 프레임은 거의 같은 이미지라서 프레임 단위로 섞으면 테스트 성능이 부풀려진다.
같은 세션(같은 녹화·같은 영상)에서 나온 이미지는 반드시 같은 쪽에 들어간다.

사용 예:
    python split_data.py                     # 세션 단위 70/15/15
    python split_data.py --test-person p3    # p3 은 전부 테스트 (처음 보는 사람 평가)
    python split_data.py --test-tags p1_glasses_none_bright --val-tags p1_noglasses_hat_bright
                                             # 지정한 조건의 영상을 테스트·검증으로 (처음 보는 조건 평가)

data/raw/ambiguous 에 옮겨 둔 애매한 이미지는 분할에서 제외된다.
"""
import argparse
import os
import random
import re
import shutil
from collections import defaultdict

PATTERN = re.compile(r"(.+)_(open|closed)_\d+_\d\.jpg$")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--out", default="data")
    p.add_argument("--train", type=float, default=0.70)
    p.add_argument("--val", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--test-person", default=None, help="이 사람(p1, p2 …)을 테스트 전용으로")
    p.add_argument("--test-tags", nargs="+", default=None,
                   help="이 조건 태그(예: p1_glasses_none_bright)의 세션을 테스트로")
    p.add_argument("--val-tags", nargs="+", default=None,
                   help="이 조건 태그의 세션을 검증으로 (--test-tags 와 함께)")
    args = p.parse_args()

    groups = defaultdict(list)  # 세션 → [(라벨, 경로)]
    for label in ("open", "closed"):
        folder = os.path.join(args.raw, label)
        if not os.path.isdir(folder):
            continue
        for f in os.listdir(folder):
            m = PATTERN.match(f)
            if m:
                groups[m.group(1)].append((label, os.path.join(folder, f)))

    sessions = sorted(groups)
    if len(sessions) < 3:
        raise SystemExit(f"세션이 {len(sessions)}개뿐이에요. 최소 3개 이상 촬영해 주세요.")
    random.Random(args.seed).shuffle(sessions)

    def tagged(tags):
        """세션 키 = 태그_세션번호 → 태그로 시작하는 세션을 고른다."""
        return [s for s in sessions if any(s.startswith(t + "_") for t in tags)]

    if args.test_tags:
        test = tagged(args.test_tags)
        val = tagged(args.val_tags) if args.val_tags else []
        if len(test) < len(args.test_tags) or (args.val_tags and len(val) < len(args.val_tags)):
            raise SystemExit("지정한 태그 중 세션이 없는 것이 있어요. 태그 철자를 확인해 주세요.")
        if set(test) & set(val):
            raise SystemExit("테스트와 검증에 같은 세션이 들어갔어요.")
        rest = [s for s in sessions if s not in test and s not in val]
        if not val:
            n_val = max(1, round(len(rest) * args.val / (args.train + args.val)))
            val, rest = rest[:n_val], rest[n_val:]
        split = {"val": val, "train": rest, "test": test}
    elif args.test_person:
        test = [s for s in sessions if s.split("_")[0] == args.test_person]
        rest = [s for s in sessions if s not in test]
        if not test:
            raise SystemExit(f"{args.test_person} 로 시작하는 세션이 없어요.")
        n_val = max(1, round(len(rest) * args.val / (args.train + args.val)))
        split = {"val": rest[:n_val], "train": rest[n_val:], "test": test}
    else:
        n = len(sessions)
        n_test = max(1, round(n * (1 - args.train - args.val)))
        n_val = max(1, round(n * args.val))
        split = {"test": sessions[:n_test],
                 "val": sessions[n_test:n_test + n_val],
                 "train": sessions[n_test + n_val:]}

    for name, ss in split.items():
        target = os.path.join(args.out, name)
        if os.path.isdir(target):
            shutil.rmtree(target)  # 이전 분할 결과만 지움 (raw 는 그대로)
        for label in ("open", "closed"):
            os.makedirs(os.path.join(target, label), exist_ok=True)
        counts = {"open": 0, "closed": 0}
        for s in ss:
            for label, path in groups[s]:
                shutil.copy2(path, os.path.join(target, label, os.path.basename(path)))
                counts[label] += 1
        print(f"{name:5s}: 세션 {len(ss):3d}개 | open {counts['open']:5d} | closed {counts['closed']:5d}")
        if 0 in counts.values():
            print(f"  ! {name} 에 한쪽 클래스가 없어요. 세션을 더 촬영하거나 --seed 를 바꿔 보세요.")


if __name__ == "__main__":
    main()
