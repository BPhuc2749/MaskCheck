# yolov5m__kaggle_aug__img512

YOLOv5m v7.0, kaggle_aug, input 512, global batch 32, two-GPU DDP.
Best checkpoint and early stopping use validation mAP50.

Native AP/mAP results are stored in metrics.json.
Fixed-threshold P/R/F1 and TP/FP/FN are stored separately.
Confidence is selected on validation and locked for both tests.

Gallery links in errors/index.csv are relative to the errors folder.
Every image with FP or FN is included.

Source commit, modifications, training command, dependencies and
hyperparameters are stored in config/.
