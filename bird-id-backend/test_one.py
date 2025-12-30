# test_one.py
from PIL import Image
from src.model_loader import BirdModel
from src.predictor import Predictor
from src.config import settings  # .env'i okur

# İstersen yolları elle de verebilirsin:
# model = BirdModel("./data/models/cub_resnet50_best.pt",
#                   "./data/CUB_200_2011/classes.txt",
#                   device="cuda")

model = BirdModel(settings.model_ckpt, settings.classes_file, settings.device)
pred = Predictor(model, topk=settings.topk)

img_path = r"D:\bird-id-backend\bird-id-backend\data\CUB_200_2011\images\120.Fox_Sparrow\Fox_Sparrow_0009_114796.jpg"
pil = Image.open(img_path)
best, items = pred.run(pil)

label, score, cls_id = best
print(f"BEST -> {label} (id={cls_id}) | confidence={score:.4f}")
print("TOP-K:")
for l, s, cid in items:
    print(f"  - {l}: {s:.4f} (id={cid})")
