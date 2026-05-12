import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    # 模型路径也建议加上r前缀，更保险
    model = YOLO(model=r"D:\yx\zuoyesan\ultralytics-main\ultralytics\cfg\models\v8\yolov8n.yaml")
    model.load(r'weights\yolov8n.pt') 
    # 关键修改：datasets → dataset
    model.train(data=r"D:\yx\zuoyesan\ultralytics-main\dataset\aquarium_pretrain\data.yaml",
                imgsz=640,
                epochs=10,
                batch=16,
                workers=8,
                device='',
                optimizer="Adam",
                close_mosaic=1,
                resume=False,
                project='runs/train',
                name='aquarium',
                single_cls=False,
                cache=False,
                freeze=10,
                save_period=5,
    )