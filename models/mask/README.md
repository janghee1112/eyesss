# Local mask gate

The demo uses this pre-trained detector to decide whether to use the mask-specific eye classifier and whether to try the team's eye landmark model. The eye-state classifier and the timer make the open/closed and repetition decisions.

`MaskModel.mlmodel` and `anchors.json` are from the pinned SwiftMaskDetection Core ML conversion of AIZOOTech FaceMaskDetection. The app compiles the model on this Mac and passes JPEG frames to its helper through memory. [Converted assets and license](https://github.com/keithito/SwiftMaskDetection/tree/b98f2176c0eae131da12b18e835d50ea996c21e2/SwiftMaskDetection/Classes) · [Original model and license](https://github.com/AIZOOTech/FaceMaskDetection)
