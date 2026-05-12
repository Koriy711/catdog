# -*- coding: utf-8 -*-


from ultralytics import YOLO

if __name__ == '__main__':

    # Load a model
    model = YOLO(model=r'weights/yolov8s.pt')
    model.predict(source=r'ultralytics/assets',
                  data='data.yaml',
                  imgsz=416,
                  conf=0.5,
                  save=True,
                  show=True,
                  mode='predict',
                  show_labels=True,
                  # visualize=True,
                  )
