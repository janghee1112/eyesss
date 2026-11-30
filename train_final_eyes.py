"""Train the shared single-eye ResNet-18 on the complete three-person dataset."""
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import torch
from torchvision.models import resnet18

import compare as pilot
from compare_single_eyes import load_samples
from evaluate_p3 import head


TARGET = pilot.ROOT / "models" / "eye_resnet18_final.pt"
RATE = 0.003


def train():
    torch.set_num_threads(4)
    _, rows, images = load_samples()
    train_rows = [r for r in rows if r["tensor_id"] and r["label"] in ("open", "closed")]
    counts = Counter((r["person"], r["label"]) for r in train_rows)
    if {p for p, _ in counts} != {1, 2, 3} or len(train_rows) != 877:
        raise ValueError(f"Unexpected final training set: {counts}")
    print(f"Training from {len(train_rows)} labelled frames, {2 * len(train_rows)} eyes", flush=True)

    features, mirrored = pilot.frozen_features(images)
    torch.manual_seed(pilot.SEED)
    classifier = pilot.fit(head("ResNet-18"), features, mirrored, train_rows, RATE)
    model = resnet18(weights=None)
    model.load_state_dict(torch.load(pilot.WEIGHTS, map_location="cpu", weights_only=True))
    model.fc = classifier
    model.eval()

    # Check the exported full model on both eyes of one open and one closed frame per participant.
    pairs = [next(r["tensor_id"] for r in train_rows if (r["person"], r["label"]) == group)
             for group in sorted(counts)]
    check_ids = torch.tensor(pairs).flatten()
    with torch.inference_mode():
        expected = classifier(features[check_ids])
        reconstructed = model(images[check_ids])
    torch.testing.assert_close(reconstructed, expected, rtol=1e-4, atol=1e-5)

    info = {
        "model": "ResNet-18", "checkpoint": TARGET.name, "classes": ["open", "closed"],
        "inputs": "RGB single eye, aspect-preserving resize with edge padding",
        "input_width": 192, "input_height": 80,
        "score": "mean of the two eye softmax probabilities for class closed",
        "closed_threshold": 0.5, "backbone": pilot.WEIGHTS.name, "trained_layer": "fc",
        "seed": pilot.SEED, "epochs": pilot.EPOCHS, "learning_rate": RATE,
        "optimizer": "AdamW", "frame_batch_size": 32, "train_frames": len(train_rows),
        "train_eye_images": 2 * len(train_rows),
        "frame_counts_by_participant": {str(p): {c: counts[p, c] for c in ("open", "closed")}
                                        for p in (1, 2, 3)},
        "evaluation": "All three participants used for training; no independent test score for this checkpoint."
    }
    with tempfile.TemporaryDirectory(dir=TARGET.parent) as staging:
        weights = Path(staging) / TARGET.name
        torch.save(model.state_dict(), weights)
        loaded = resnet18(weights=None, num_classes=2).eval()
        loaded.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        with torch.inference_mode():
            reloaded = loaded(images[check_ids])
        torch.testing.assert_close(reloaded, reconstructed, rtol=0, atol=0)
        info["reload_identical_eye_logits"] = len(check_ids)
        metadata = weights.with_suffix(".json")
        metadata.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n")
        os.replace(weights, TARGET)
        os.replace(metadata, TARGET.with_suffix(".json"))
    print(json.dumps(info, indent=2), flush=True)


if __name__ == "__main__":
    train()
