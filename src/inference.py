from ultralytics import YOLO
import os


def inference_yolo(model_path, input_dir):

    model = YOLO(model_path)    
    
    total = len(os.listdir(input_dir))
    
    results_stream = model.predict(
        source=input_dir,
        imgsz=640,
        conf=0.4,
        max_det=1680,
        stream=True,
        verbose=False,
        batch=4
    )
    
    return total, results_stream
    