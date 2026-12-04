from pathlib import Path
import cv2 as cv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from src.utils import system_args, plot_histogram
from src.inference import inference_yolo

if __name__== "__main__":
    
    args = system_args()

    BASE_DIR = Path(__file__).resolve().parent
    MODEL_PATH = BASE_DIR / "weights" / "best.pt"
    INPUT_DIR = BASE_DIR / args.path
    RESULTS_DIR = BASE_DIR / "data/results"
    labeled_dir = RESULTS_DIR / "imagens_rotuladas"
    labeled_dir.mkdir(parents=True, exist_ok=True)

    
    records: list[dict] = []
    mean_diameters_per_image: list[float] = []
    all_diameters: list[np.ndarray] = []
    
    total, results_stream = inference_yolo(model_path=MODEL_PATH, input_dir=INPUT_DIR)
    for processed, result in enumerate(results_stream, start=1):
        
        boxes = result.boxes
        num_toras = len(boxes) if boxes is not None else 0
        original_path = Path(result.path)
        
        stem = original_path.stem
    
        if num_toras > 0:
            xywh = boxes.xywh.cpu().numpy()
            diameters = (xywh[:, 2] + xywh[:, 3]) / 2
            q1, mediana, q3 = np.percentile(diameters, [25, 50, 75])
            diam_medio = round(float(np.mean(diameters)), 2)
            diam_mediana = round(float(mediana), 2)
            diam_q1 = round(float(q1), 2)
            diam_q3 = round(float(q3), 2)
        else:
            diam_medio = diam_mediana = diam_q1 = diam_q3 = None

        labeled_path = labeled_dir / f"{stem}.jpg"
        annotated_image = result.plot(
            labels=True, 
            conf=True,
            font_size=0.40,
            line_width=3
        )
        
        cv.putText(
            annotated_image,
            f"Toras: {len(boxes)}",
            (40, 120),
            cv.FONT_HERSHEY_COMPLEX_SMALL,
            3,
            (255, 0, 0),
            2
        )
        
        cv.imwrite(str(labeled_path), annotated_image)

        mean_diameters_per_image.append(diam_medio)
        all_diameters.append(diameters)
        records.append(
            {
                "caminho_imagem": str(original_path),
                "caminho_imagem_rotulada": str(labeled_path),
                "num_toras": num_toras,
                "diametro_medio_px": diam_medio,
                "diametro_mediana_px": diam_mediana,
                "diametro_q1_px": diam_q1,
                "diametro_q3_px": diam_q3,
            }
        )
        diam_msg = f"{diam_medio:.1f} px" if diam_medio is not None else "N/A"
        print(f"[{processed}/{total}] {original_path.name} | toras={num_toras} | diâmetro médio={diam_msg}")

    metrics_csv = RESULTS_DIR / "metrics.csv"
    pd.DataFrame(records).to_csv(metrics_csv, index=False)

    global_plot_path = RESULTS_DIR / "distribuicao_geral.png"
    if mean_diameters_per_image and all_diameters:
        mean_arr = np.asarray(mean_diameters_per_image, dtype=np.float64)
        all_arr = np.concatenate(all_diameters)

        fig_global, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=130)

        plot_histogram(
            ax=axes[0],
            data=mean_arr,
            title=f"Distribuição do Diâmetro Médio por Imagem (n={len(mean_arr)} imagens)",
            xlabel="Diâmetro médio das toras por imagem (px)",
            ylabel="Nº de imagens",
        )
        plot_histogram(
            ax=axes[1],
            data=all_arr,
            title=f"Distribuição Geral das Toras Detectadas (n={len(all_arr)} toras)",
            xlabel="Diâmetro da tora (px)",
            ylabel="Nº de toras",
        )

        fig_global.tight_layout()
        fig_global.savefig(global_plot_path)
        plt.close(fig_global)

    print(f"\nConcluído! Resultados salvos em: {RESULTS_DIR}")
