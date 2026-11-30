"""Retrain one shared classifier per fold on separate image-left and image-right eyes."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import torch

import compare as pilot
from compare_three import record_video
from evaluate_p3 import head, read

OUT = pilot.OUT / "single_eyes"
BASELINE = pilot.OUT / "three_people"


def load_samples():
    paths = {}
    for index in ("crops/index.csv", "crops_p3/index.csv"):
        for row in read(pilot.ROOT/index):
            paths[row["filename"], float(row["time"])] = row["path"]
    annotations = {}
    for file in pilot.ROOT.glob("annotations_*.json"):
        annotations.update(json.loads(file.read_text()))
    samples, pixels = [], []
    # Use existing reference labels, participant splits and time stamps only.
    for row in read(BASELINE / "predictions.csv"):
        if row["model"] != "CNN":
            continue
        name, t = row["filename"], float(row["time"])
        sample = dict(person=int(row["held"]), filename=name, time=t, label=row["reference"],
                      tensor_id=None)
        path = paths[name, t]
        if path:
            src = Path(path)
            pair = []
            for side in ("left","right"):
                fn = pilot.ROOT / "single_eyes" / src.parent / f"{src.stem}_{side}.jpg"
                pair.append(len(pixels))
                pixels.append(pilot.eye_pixels(fn))
            sample["tensor_id"] = pair
        samples.append(sample)
    samples.sort(key=lambda r: (r["filename"],r["time"]))
    assert len(samples)==len({(r["filename"],r["time"]) for r in samples})==1224
    return annotations, samples, pilot.normalize_photos(pixels)


def predict(model, x, test):
    ids = [idx for r in test if r["tensor_id"] for idx in r["tensor_id"]]
    with torch.inference_mode():
        probs = torch.cat([model(x[b]).softmax(1)[:,1] for b in torch.tensor(ids).split(32)])
    lookup = dict(zip(ids, probs.tolist()))
    for r in test:
        pair = r["tensor_id"]
        if pair:
            left, right = (lookup[i] for i in pair)
            avg = (left+right)/2
            state = "closed" if avg>=.5 else "open"
        else:
            left = right = avg = ""
            state = "unknown"
        yield dict(filename=r["filename"],time=r["time"],reference=r["label"],state=state,
                   probability=avg,left_probability=left,right_probability=right)


def main():
    torch.set_num_threads(4)
    pilot.test_rules()
    OUT.mkdir(parents=True,exist_ok=True)
    annotations, samples, images = load_samples()
    print("Loaded", len(images), "eye images.", flush=True)
    features, mirrored_features = pilot.frozen_features(images)
    scores, timings, calls, predictions = [], [], [], []
    for held in (1,2,3):
        test = [r for r in samples if r["person"]==held]
        train = [r for r in samples if r["person"]!=held and r["tensor_id"] and r["label"] in ("open","closed")]
        assert {r["person"] for r in train}=={1,2,3}-{held}
        for name in ("ResNet-18","CNN"):
            torch.manual_seed(pilot.SEED)
            basic = name=="CNN"
            x = images if basic else features
            net = pilot.fit(head(name),x,None if basic else mirrored_features,train,.001 if basic else .003)
            torch.save(net.state_dict(),OUT/f"{name}_holdout{held}.pt")
            video_rows = defaultdict(list)
            for row in predict(net,x,test):
                entry = dict(model=name,held=held,**row)
                predictions.append(entry)
                video_rows[row["filename"]].append(entry)
            for fn,rows in video_rows.items():
                key = dict(model=name, held=held, filename=fn, train_frames=len(train),train_photos=len(train)*2)
                scores.append(record_video(key,rows,annotations[fn]["events"],timings,calls))
            print("Scored",name,"held",held,"training eye images",len(train)*2,flush=True)
    for filename,rows in (("by_video",scores),("timing",timings),("predictions",predictions)):
        pilot.write_csv(OUT/f"{filename}.csv",rows)
    with (OUT/"success_calls.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=["model","held","filename","train_frames","train_photos","start","end","duration"])
        writer.writeheader()
        writer.writerows(calls)


if __name__ == "__main__":
    main()
