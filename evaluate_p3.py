"""Independent test on P3 with the settings fixed by the first comparison."""
import argparse
import csv
import json

import torch
from torch import nn

import compare as pilot

OUT = pilot.OUT / "participant_3"
CROPS = pilot.ROOT / "crops_p3"


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def head(model):
    return pilot.small_cnn() if model == "CNN" else nn.Linear(512, 2)


def train():
    _, rows, images = pilot.read_inputs()
    rows = [r for r in rows if r["photo"]]
    assert {r["person"] for r in rows} == {1, 2} and len(rows) == 502
    for name in ("CNN", "ResNet-18"):
        x, mirror = (images, None) if name == "CNN" else pilot.frozen_features(images)
        torch.manual_seed(pilot.SEED)
        net = pilot.fit(head(name), x, mirror, rows, .001 if name == "CNN" else .003)
        torch.save(net.state_dict(), OUT / f"{name}_trained_P1P2.pt")
        print("Saved", name, flush=True)


def predict():
    rows = read(CROPS / "index.csv")
    visible = [i for i, r in enumerate(rows) if r["path"] and int(r["faces"]) == 1]
    photos = pilot.normalize_photos([pilot.eye_pixels(pilot.ROOT / rows[i]["path"]) for i in visible])
    features, _ = pilot.frozen_features(photos)
    results = []
    for name in ("CNN", "ResNet-18"):
        x = photos if name == "CNN" else features
        for trained in ("P1P2", "P1", "P2"):
            src = OUT if trained == "P1P2" else pilot.OUT
            net = head(name)
            net.load_state_dict(torch.load(src / f"{name}_trained_{trained}.pt", weights_only=True))
            net.eval()
            with torch.inference_mode():
                probs = torch.cat([net(batch).softmax(1)[:, 1] for batch in x.split(32)])
            lookup = dict(zip(visible, probs.tolist()))
            for i, row in enumerate(rows):
                p = lookup.get(i)
                state = "unknown" if p is None else ("closed" if p >= .5 else "open")
                results.append(dict(model=name, trained=trained, **row, state=state,
                                    closed_probability="" if p is None else round(p, 6)))
    pilot.write_csv(OUT / "predictions.csv", results)


def score():
    labels = {}
    for key in ("front", "glasses", "exit"):
        labels.update(json.loads((pilot.ROOT / f"annotations_3_{key}.json").read_text()))
    forecasts = read(OUT / "predictions.csv")
    assert labels.keys() == {r["filename"] for r in forecasts}
    samples, scores, timings, detected = [], [], [], []
    for model in ("CNN", "ResNet-18"):
        for trained in ("P1P2", "P1", "P2"):
            for filename, ann in labels.items():
                key = dict(model=model, trained=trained, filename=filename)
                video = [r for r in forecasts if all(r[k] == v for k, v in key.items())]
                for row in video:
                    t = float(row["time"])
                    states = [s for s in ("open", "closed", "unknown")
                              if any(a <= t <= b for a, b in ann[s])]
                    assert len(states) <= 1
                    row["reference"] = states[0] if states else ""
                    if model=="CNN" and trained=="P1P2":
                        samples.append({k:row[k] for k in ("filename","time","path","faces","reference")})
                known = [r for r in video if r["reference"] in ("open","closed")]
                unknown = [r for r in video if r["reference"]=="unknown"]
                truth = ann["events"]
                pred = pilot.detect_events([(float(r["time"]), r["state"]) for r in video])
                match = pilot.match_events(truth, pred)
                matched_successes = 0
                for i,(a,b) in enumerate(truth):
                    pair = match.get(i)
                    dur = round(pair[1]-pair[0],6) if pair else None
                    ref = round(b-a,6)
                    if ref>=2 and dur is not None and dur>=2:
                        matched_successes += 1
                    timings.append(dict(**key, start=a, end=b, reference_s=ref,
                                        estimated_s=dur if pair else "",
                                        error_s=round(dur-ref,6) if pair else ""))
                for a,b in pred:
                    detected.append(dict(**key, start=a, end=b, duration_s=round(b-a,6)))
                scores.append(dict(**key, frames=len(video), labelled=len(known),
                    correct=sum(r["state"]==r["reference"] for r in known),
                    open_total=sum(r["reference"]=="open" for r in known),
                    open_correct=sum(r["reference"]==r["state"]=="open" for r in known),
                    closed_correct=sum(r["reference"]==r["state"]=="closed" for r in known),
                    rejected_visible=sum(r["state"]=="unknown" for r in known),
                    unknown=len(unknown), unknown_correct=sum(r["state"]=="unknown" for r in unknown),
                    real_success=sum(round(b-a,6)>=2 for a,b in truth),
                    predicted_success=sum(round(b-a,6)>=2 for a,b in pred),
                    matched_success=matched_successes))
    pilot.write_csv(OUT/"samples.csv", samples)
    pilot.write_csv(OUT/"scores.csv", scores)
    pilot.write_csv(OUT/"timing.csv", timings)
    pilot.write_csv(OUT/"detected_events.csv", detected)
    for r in scores:
        if r["trained"]=="P1P2":
            print(r)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("train", "predict", "score"))
    step = parser.parse_args().step
    torch.set_num_threads(4)
    pilot.test_rules()
    OUT.mkdir(parents=True, exist_ok=True)
    {"train":train,"predict":predict,"score":score}[step]()
