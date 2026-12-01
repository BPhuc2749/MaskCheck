# yolov8s-bifpn__BoMix_Aug__img512

YOLOv8s-BiFPN (thay neck PAN-FPN bang BiFPN co trong so hoc duoc tai P3-P5; giu backbone YOLOv8s va ba dau phat hien).

## Cau hinh

- Model: yolov8s-bifpn (ultralytics 8.4.204)
- Dataset: BoMix_Aug (train 1852 / val 258 / test_kaggle 123 / test_VN 136)
- Image size: 512, seed: 42
- Optimizer: SGD momentum 0.9, weight decay 0.0005, cosine sau warmup 3
- Giai doan 1: 40 epoch, freeze=10 (dong backbone), lr0 0.01
- Giai doan 2: 80 epoch, freeze=0 (mo toan bo), lr0 0.001
- Best checkpoint: val mAP@0.5 cao nhat; confidence khoa tu val, ap dung cho ca 2 test

## Ket qua (mAP@0.5 / mAP@0.5:0.95 / F1 khoa nguong)

| Split | mAP@0.5 | mAP@0.5:0.95 | F1 |
|---|---|---|---|
| val | 0.9059 | 0.5317 | 0.8623 |
| test_kaggle | 0.9029 | 0.5841 | 0.8523 |
| test_VN | 0.8826 | 0.4699 | 0.8459 |

Chi tiet day du: config.yaml, summary.csv, eval/*/metrics.json,
eval/*/fixed_threshold_metrics.json, benchmark/speed.json.

## File quan trong

- config.yaml (tham so, data, seed, GPU/RAM, phien ban)
- weights/best.pt, weights/last.pt (giai doan 2 - ket qua cuoi)
- train/history.csv, train/curves.png, train/train.log
- eval/val, eval/test_kaggle, eval/test_VN (metrics + predictions + gallery loi)
- benchmark/speed.json, benchmark/latency_summary.json
