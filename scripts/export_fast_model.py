"""Ekspor model SORTARA Keras (.keras) ke format ONNX (.onnx) untuk inferensi CPU lebih cepat & startup ringan."""

import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import tensorflow as tf
from PIL import Image

from sortara.config import DEFAULT_DATASET_DIR, DEFAULT_MODEL_PATH, INPUT_IMAGE_SIZE
from sortara.preprocessor import preprocess_for_mobilenetv2


def export_and_benchmark(
    keras_path: Path = DEFAULT_MODEL_PATH,
    onnx_path: Path | None = None,
) -> None:
    if not keras_path.exists():
        raise FileNotFoundError(f"Model Keras tidak ditemukan: {keras_path}")

    target_onnx = onnx_path or keras_path.with_suffix(".onnx")

    t_keras_load0 = time.perf_counter()
    keras_model = tf.keras.models.load_model(keras_path, compile=False)
    keras_load_ms = (time.perf_counter() - t_keras_load0) * 1000.0

    input_sig = [tf.TensorSpec(shape=(None, INPUT_IMAGE_SIZE[0], INPUT_IMAGE_SIZE[1], 3), dtype=tf.float32)]
    keras_model.export(str(target_onnx), format="onnx", input_signature=input_sig)

    t_ort_load0 = time.perf_counter()
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    ort_session = ort.InferenceSession(
        str(target_onnx),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    ort_load_ms = (time.perf_counter() - t_ort_load0) * 1000.0
    input_name = ort_session.get_inputs()[0].name

    # Siapkan batch uji paritas numerik (sampel sintetis + sampel nyata bila tersedia)
    test_tensors: list[np.ndarray] = [
        preprocess_for_mobilenetv2(Image.new("RGB", (260, 260), color=(45, 165, 85))),
        preprocess_for_mobilenetv2(Image.new("RGB", (260, 260), color=(210, 200, 190))),
    ]
    if DEFAULT_DATASET_DIR.exists():
        for cls_dir in sorted(p for p in DEFAULT_DATASET_DIR.iterdir() if p.is_dir()):
            sample_img = next((p for p in cls_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")), None)
            if sample_img is not None:
                with Image.open(sample_img) as img:
                    test_tensors.append(preprocess_for_mobilenetv2(img))

    max_abs_diff = 0.0
    class_agreement = True
    for tensor in test_tensors:
        k_out = np.asarray(keras_model.predict(tensor, verbose=0)[0], dtype=np.float64)
        o_out = np.asarray(ort_session.run(None, {input_name: tensor})[0][0], dtype=np.float64)
        diff = float(np.max(np.abs(k_out - o_out)))
        max_abs_diff = max(max_abs_diff, diff)
        if int(np.argmax(k_out)) != int(np.argmax(o_out)):
            class_agreement = False

    if max_abs_diff >= 1e-4 or not class_agreement:
        raise AssertionError(
            f"Paritas ONNX vs Keras gagal: max_abs_diff={max_abs_diff:.6f}, class_agreement={class_agreement}"
        )

    # Benchmark inferensi rata-rata (setelah warmup)
    bench_x = test_tensors[0]
    _ = keras_model.predict(bench_x, verbose=0)
    _ = ort_session.run(None, {input_name: bench_x})

    t0 = time.perf_counter()
    for _ in range(10):
        _ = keras_model.predict(bench_x, verbose=0)
    keras_inf_ms = ((time.perf_counter() - t0) / 10.0) * 1000.0

    t0 = time.perf_counter()
    for _ in range(10):
        _ = ort_session.run(None, {input_name: bench_x})
    ort_inf_ms = ((time.perf_counter() - t0) / 10.0) * 1000.0

    print(f"ONNX exported: {target_onnx} ({target_onnx.stat().st_size / (1024 * 1024):.2f} MB)")
    print(f"Parity OK across {len(test_tensors)} samples: max_abs_diff={max_abs_diff:.2e}, class_agreement={class_agreement}")
    print(f"Cold load  -> Keras: {keras_load_ms:.1f} ms | ONNX Runtime: {ort_load_ms:.1f} ms")
    print(f"Inference  -> Keras: {keras_inf_ms:.1f} ms | ONNX Runtime: {ort_inf_ms:.1f} ms")


if __name__ == "__main__":
    export_and_benchmark()
