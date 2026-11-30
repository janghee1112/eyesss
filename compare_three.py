"""Two-person training, one-person evaluation on the three pilot participants."""
import json
from collections import defaultdict
from pathlib import Path

import torch

import compare as pilot
from evaluate_p3 import head, read

OUT = pilot.OUT / "three_people"


def inputs():
    labels, original, images = pilot.read_inputs()
    rows = [r for r in original if r["person"]]
    samples = read(pilot.OUT / "participant_3/samples.csv")
    p3_images = []
    for r in samples:
        idx = -1
        if r["path"] and int(r["faces"]) == 1:
            idx = len(images) + len(p3_images)
            p3_images.append(pilot.eye_pixels(pilot.ROOT / r["path"]))
        rows.append(dict(person=3, filename=r["filename"], time=float(r["time"]),
                         label=r["reference"], tensor_id=idx))
    for condition in ("front", "glasses", "exit"):
        labels.update(json.loads((pilot.ROOT / f"annotations_3_{condition}.json").read_text()))
    rows.sort(key=lambda r: (r["filename"], r["time"]))
    return labels, rows, torch.cat((images, pilot.normalize_photos(p3_images)))


def record_video(key, video, truth, timings, calls):
    pred = pilot.detect_events([(r["time"], r["state"]) for r in video])
    matched = pilot.match_events(truth, pred)
    hits, borderline = 0, 0
    for i, (a, b) in enumerate(truth):
        pair = matched.get(i)
        ref = round(b-a, 6)
        dur = round(pair[1]-pair[0], 6) if pair else None
        if dur is not None and dur >= 2:
            hits += ref >= 2
            borderline += 1.95 <= ref < 2
        timings.append(dict(**key, ref_start=a, ref_end=b, ref_s=ref,
                            pred_start=pair[0] if pair else "", pred_end=pair[1] if pair else "",
                            pred_s=dur if pair else ""))
    ntrue = sum(round(b-a, 6) >= 2 for a, b in truth)
    successes = [(a,b) for a,b in pred if round(b-a,6)>=2]
    for a,b in successes:
        calls.append(dict(**key, start=a,end=b,duration=round(b-a,6)))
    summary = dict(**key)
    for label in ("open","closed","unknown"):
        subset = [r for r in video if r["reference"] == label]
        summary[label] = len(subset)
        summary[label+"_correct"] = sum(r["state"]==label for r in subset)
    return dict(**summary, real=ntrue, counted=len(successes), hits=hits, missed=ntrue-hits,
                extra=len(successes)-hits, extra_on_border=borderline)


def run():
    pilot.test_rules()
    torch.set_num_threads(4)
    OUT.mkdir(parents=True,exist_ok=True)
    ann, rows, images = inputs()
    features, mirror = pilot.frozen_features(images)
    predictions, scores, timings, calls = [], [], [], []
    for held in (3, 1, 2):
        train = [r for r in rows if r["person"]!=held and r["tensor_id"]>=0 and r["label"] in ("open","closed")]
        test = [r for r in rows if r["person"]==held]
        usable = [r["tensor_id"] for r in test if r["tensor_id"]>=0]
        assert len({r["person"] for r in train})==2
        assert not set(usable).intersection(r["tensor_id"] for r in train)
        for name in ("CNN", "ResNet-18"):
            torch.manual_seed(pilot.SEED)
            basic = name=="CNN"
            x = images if basic else features
            if held==3:
                net = head(name)
                path = pilot.OUT / "participant_3" / f"{name}_trained_P1P2.pt"
                net.load_state_dict(torch.load(path, weights_only=True))
                net.eval()
            else:
                net = pilot.fit(head(name), x, None if basic else mirror, train, .001 if basic else .003)
                torch.save(net.state_dict(), OUT / f"{name}_holdout{held}.pt")
            with torch.no_grad():
                probs = torch.cat([net(x[batch]).softmax(1)[:,1] for batch in torch.tensor(usable).split(32)])
            prob_by_id = dict(zip(usable, probs.tolist()))
            videos = defaultdict(list)
            for r in test:
                p = prob_by_id.get(r["tensor_id"])
                state = "unknown" if p is None else ("closed" if p>=.5 else "open")
                item = dict(model=name, held=held, filename=r["filename"], time=r["time"],
                            reference=r["label"],state=state,probability="" if p is None else round(p,6))
                videos[r["filename"]].append(item)
                predictions.append(item)
            for fn,video in videos.items():
                key = dict(model=name,held=held,filename=fn,train_photos=len(train))
                scores.append(record_video(key,video,ann[fn]["events"],timings,calls))
            print("completed", held, name, len(train), flush=True)
    for filename, data in (("predictions",predictions),("by_video",scores),("timing",timings),("success_calls",calls)):
        pilot.write_csv(OUT / (filename+".csv"), data)


if __name__ == "__main__":
    run()
