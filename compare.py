"""Compare two eye-state classifiers with participant-held-out folds."""
import csv
import json
import math
import os
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision.models import resnet18

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
DATA = ROOT / "dataset"
WEIGHTS = ROOT / "models/resnet18-f37072fd.pth"
EPOCHS = 28
SEED = 42


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def eye_image_pixels(image):
    image = image.convert("RGB")
    scale = min(192 / image.width, 80 / image.height)
    w, h = max(1, round(image.width * scale)), max(1, round(image.height * scale))
    px = np.asarray(image.resize((w, h), Image.Resampling.BILINEAR))
    left, top = (192 - w) // 2, (80 - h) // 2
    return np.pad(px, ((top, 80-h-top), (left, 192-w-left), (0, 0)), mode="edge")


def eye_pixels(path):
    with Image.open(path) as image:
        return eye_image_pixels(image)


def normalize_photos(photos):
    x = torch.tensor(np.stack(photos)).permute(0, 3, 1, 2).float() / 255
    x = (x - torch.tensor([.485, .456, .406])[None, :, None, None]) / torch.tensor([.229, .224, .225])[None, :, None, None]
    return x


def read_inputs():
    annotations = {}
    for person in (1, 2):
        ann = json.loads((ROOT / f"annotations_{person}.json").read_text())
        annotations.update({unicodedata.normalize("NFC", k): v for k, v in ann.items()})
    with (ROOT / "crops/index.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    photos = []
    for row in rows:
        name = unicodedata.normalize("NFC", row["filename"])
        match = re.search(r"([12])\.mov$", name, re.I)
        person = int(match[1]) if match else 0
        t = float(row["time"])
        segments = annotations[name] if person else {}
        labels = [label for label in ("open", "closed", "unknown")
                  if any(start <= t <= end for start, end in segments.get(label, []))]
        if len(labels) > 1:
            raise ValueError(f"Overlapping annotations {name} at {t}: {labels}")
        row.update(filename=name, time=t, person=person, faces=int(row["faces"]),
                   label=labels[0] if labels else "", tensor_id=-1, photo="")
        if not person or row["faces"] != 1 or not row["path"]:
            continue
        path = ROOT / row["path"]
        px = eye_pixels(path)
        row["tensor_id"] = len(photos)
        photos.append(px)
        if row["label"] in ("open", "closed"):
            new = DATA / row["label"] / f"{Path(name).stem}_{t:.3f}{path.suffix}"
            new.parent.mkdir(exist_ok=True, parents=True)
            if not new.exists():
                os.link(path, new)
            row["photo"] = str(new.relative_to(ROOT))
    x = normalize_photos(photos)
    return annotations, sorted(rows, key=lambda r: (r["filename"], r["time"])), x


def small_cnn():
    return nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.AdaptiveAvgPool2d((4, 8)), nn.Flatten(),
                         nn.Linear(32 * 4 * 8, 32), nn.ReLU(), nn.Linear(32, 2))


def frozen_features(x):
    net = resnet18(weights=None)
    net.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    net.fc = nn.Identity()
    net.eval()
    with torch.inference_mode():
        vector = torch.cat([net(chunk) for chunk in x.split(32)])
        mirrored = torch.cat([net(chunk.flip((-1,))) for chunk in x.split(32)])
    return vector.clone(), mirrored.clone()


def fit(model, normal, mirrored, train, lr):
    ix = torch.tensor([r["tensor_id"] for r in train])
    label = torch.tensor([int(r["label"] == "closed") for r in train])
    a, b = torch.bincount(label, minlength=2)
    if min(a, b) <= 0:
        raise ValueError("Need open and closed training photos")
    loss = nn.CrossEntropyLoss(weight=len(train) / (2 * torch.stack([a, b]).float()))
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(SEED)
    for _ in range(EPOCHS):
        for batch in torch.randperm(len(train), generator=generator).split(32):
            ids = ix[batch]
            flipped = torch.rand(len(batch), generator=generator) < .5
            targets = label[batch]
            if ids.ndim == 2:
                # A source frame contributes both eyes to the same optimizer step.
                flipped = flipped.repeat_interleave(ids.shape[1])
                targets = targets.repeat_interleave(ids.shape[1])
                ids = ids.flatten()
            batch_x = normal[ids].clone()
            if mirrored is None:
                batch_x[flipped] = batch_x[flipped].flip((-1,))
            else:
                batch_x[flipped] = mirrored[ids[flipped]]
            opt.zero_grad()
            loss(model(batch_x), targets).backward()
            opt.step()
    return model.eval()


def detect_events(frames):
    armed, start, last = False, None, None
    events = []
    for t, state in frames:
        if last is not None and t-last > .21:
            armed, start = False, None
        last = t
        if state == "open":
            if start is not None:
                events.append((start, t))
            armed, start = True, None
        elif state == "closed" and armed and start is None:
            start = t
        elif state == "unknown":
            start, armed = None, False
    return events


def test_rules():
    def motion(d, reopen=True):
        step = [(0., "open")] + [(round(.1+i*.1, 6), "closed") for i in range(round(d*10))]
        return step + ([(round(.1+d, 6), "open")] if reopen else [])
    for d in [.3, 1., 1.8, 2., 2.2, 3., 5.]:
        e = detect_events(motion(d))
        assert len(e)==1 and round(e[0][1]-e[0][0],6)==d
    assert not detect_events(motion(3.,False))
    f = motion(3.); f[12] = (f[12][0], "unknown")
    assert not detect_events(f)
    assert not detect_events([(0,"open"),(.1,"closed"),(2.2,"open")])
    assert len(detect_events(motion(2.)+[(2.2,"open")]))==1


def match_events(refs, predicted):
    pairs = []
    for i,(a,b) in enumerate(refs):
        for j,(c,d) in enumerate(predicted):
            iou = max(0., min(b,d)-max(a,c)) / (max(b,d)-min(a,c))
            if iou >= .3:
                pairs.append((iou,i,j))
    matched, used = {}, set()
    for _,i,j in sorted(pairs, reverse=True):
        if i not in matched and j not in used:
            matched[i]=predicted[j]; used.add(j)
    return matched


def main():
    test_rules()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    DATA.mkdir(exist_ok=True)
    ann, rows, images = read_inputs()
    write_csv(DATA/"manifest.csv", [{k:r[k] for k in ("filename","person","time","label","photo")} for r in rows if r["photo"]])
    print("photos",Counter((r["person"],r["label"]) for r in rows if r["photo"]),flush=True)
    vec, mirror = frozen_features(images)
    metrics, predictions, timings, counts = [], [], [], []
    for held in (1,2):
        train = [r for r in rows if r["person"]==3-held and r["photo"]]
        evaluation = [r for r in rows if r["person"]==held]
        for name in ("CNN","ResNet-18"):
            torch.manual_seed(SEED)
            print("Training", name, "held",held,flush=True)
            basic = name=="CNN"
            inp = images if basic else vec
            net = fit(small_cnn() if basic else nn.Linear(512,2), inp,
                      None if basic else mirror, train, .001 if basic else .003)
            torch.save(net.state_dict(), OUT/f"{name}_trained_P{3-held}.pt")
            ids = [r["tensor_id"] for r in evaluation if r["tensor_id"]>=0]
            with torch.no_grad():
                probs = torch.cat([net(inp[batch]).softmax(1)[:,1] for batch in torch.tensor(ids).split(32)]).tolist()
            by_id = dict(zip(ids,probs))
            fold = []
            for r in evaluation:
                prob = by_id.get(r["tensor_id"])
                state = "unknown" if prob is None else ("closed" if prob>=.5 else "open")
                item = dict(model=name,held=held,filename=r["filename"],time=r["time"],reference=r["label"],state=state,closed_probability="" if prob is None else round(prob,6))
                fold.append(item)
            predictions.extend(fold)
            scored = [r for r in fold if r["reference"] in ("open","closed") and r["state"]!="unknown"]
            confusion = Counter((r["reference"],r["state"]) for r in scored)
            metrics.append(dict(model=name,held=held,
                 open_correct=confusion["open","open"],open_as_closed=confusion["open","closed"],
                 closed_as_open=confusion["closed","open"],closed_correct=confusion["closed","closed"],
                 accuracy=sum(r["reference"]==r["state"] for r in scored)/len(scored),
                 balanced_accuracy=np.mean([sum(r["state"]==label for r in scored if r["reference"]==label)/sum(r["reference"]==label for r in scored) for label in ("open","closed")]),
                 visible_label_rejected=sum(r["state"]=="unknown" and r["reference"] in ("closed","open") for r in fold)))
            for fn in sorted({r["filename"] for r in fold}):
                video = [r for r in fold if r["filename"]==fn]
                pred = detect_events([(r["time"],r["state"]) for r in video])
                refs = ann[fn].get("events",[])
                pairs = match_events(refs,pred)
                counts.append(dict(model=name,held=held,filename=fn,samples=len(video),
                    unknown=sum(r["state"]=="unknown" for r in video),
                    annotated_unknown=sum(r["reference"]=="unknown" for r in video),
                    unknown_rejected=sum(r["state"]=="unknown" and r["reference"]=="unknown" for r in video),
                    predicted_successes=sum(round(b-a,6)>=2 for a,b in pred)))
                for i,(a,b) in enumerate(refs):
                    pair=pairs.get(i)
                    ref=round(b-a,6)
                    dt=round(pair[1]-pair[0],6) if pair else None
                    timings.append(dict(model=name,held=held,filename=fn,start=a,end=b,reference_s=ref,
                        estimated_s=dt if pair else "",absolute_error_s=round(abs(dt-ref),6) if pair else "",
                        boundary=abs(ref-2)<=.100001,predicted_success=(dt is not None and dt>=2),
                        reference_success=ref>=2))
    write_csv(OUT/"frame_scores.csv",metrics)
    write_csv(OUT/"predictions.csv",predictions)
    write_csv(OUT/"timing.csv",timings)
    write_csv(OUT/"video_counts.csv",counts)
    print(metrics,flush=True)


if __name__ == "__main__":
    main()
