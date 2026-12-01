# MaskCheck — YOLOv5m / mixed_ori: Limitations

1. This is one training run on mixed_ori. Results on the
   supplied splits do not prove performance on all real-world
   camera environments.

2. YOLOv8m/kaggle_aug used a different training dataset.
   Its results cannot establish an architecture-only
   comparison with YOLOv5m/mixed_ori.

3. best.pt was selected using Validation mAP@0.5.
   The confidence threshold was calibrated using Validation
   Macro F1. Neither Test split was used for these choices.

4. AP/mAP values are not equivalent to fixed-threshold F1.
   The protocol records both methods separately.

5. Bounding-box IoU statistics cover matched true positives.
   They exclude unmatched GT objects and false positives.

6. The Test VN size bins use normalized bounding-box area.
   They are heuristic bins, not official COCO area categories.

7. Potential FN explanations are diagnostic hints. Without
   manual image review they are not confirmed root causes.

8. The latency benchmark used Tesla T4 GPU 0, FP16, batch 1,
   512x512. GPU forward excludes preprocessing and NMS;
   RAM and file pipelines cover additional operations.
   These FPS estimates are not webcam/application FPS.

9. The reported benchmark GPU-memory peak covers only the
   benchmark. Training nvidia-smi samples are periodic
   observations, not verified true peak training VRAM.

10. Original dataset images are not included in the run.
    Reproduction requires separately attaching BoMix_OG.

11. The original Kaggle .ipynb notebook must be exported
    and delivered separately. The source archive is not a
    substitute for the authentic notebook.

12. Kaggle and installed library versions may change.
    Environment versions, original Git commit, source patch
    and pretrained checkpoint hashes are recorded.
