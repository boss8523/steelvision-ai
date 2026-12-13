"""Build ONNX graphs from the supported MATLAB layers, then check MATLAB parity."""
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper as h, numpy_helper

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
MODELS = ROOT / "models"
IDS = ("ResNet18", "CustomCNN", "CustomCNN_Retrain", "LightweightCNN")


def convert(key):
    info = json.loads((BUILD / f"{key}.json").read_text())
    raw = (BUILD / f"{key}.bin").read_bytes()
    nodes, weights = [], []

    def parameter(layer, field):
        spec = layer[field]
        shape = np.atleast_1d(spec["shape"]).tolist()
        values = np.frombuffer(raw, "<f4", count=np.prod(shape), offset=int(spec["offset"]))
        name = layer["name"] + "/" + field
        weights.append(numpy_helper.from_array(values.reshape(shape), name))
        return name

    def node(op, inputs, out, **attributes):
        nodes.append(h.make_node(op, inputs, [out], **attributes))

    height, width, channels = info["size"]
    known = {"pixels"}
    remaining = info["layers"].copy()
    while remaining:
        ready = [layer for layer in remaining if set(layer["sources"]) <= known]
        if not ready:
            raise ValueError(f"{key}: unresolved graph connections")
        for layer in ready:
            out, src = layer["name"], layer["sources"]
            kind = layer["type"].removesuffix("Layer")
            if kind == "ImageInput":
                centered = out + "/centered" if "sd" in layer else out
                node("Sub", ["pixels", parameter(layer, "mean")], centered)
                if "sd" in layer:
                    node("Div", [centered, parameter(layer, "sd")], out)
            elif kind == "Convolution2D":
                node("Conv", src + [parameter(layer, field) for field in ("w", "b")], out,
                     strides=layer["stride"], dilations=layer["dilation"], pads=layer["pads"])
            elif kind == "BatchNormalization":
                node(kind, src + [parameter(layer, field) for field in ("scale", "offset", "mean", "var")],
                     out, epsilon=layer["epsilon"])
            elif kind == "MaxPooling2D":
                node("MaxPool", src, out, kernel_shape=layer["kernel"],
                     strides=layer["stride"], pads=layer["pads"])
            elif kind == "FullyConnected":
                node("Flatten", src, out + "/flat", axis=1)
                node("Gemm", [out + "/flat", parameter(layer, "w"), parameter(layer, "b")],
                     out, transB=1)
            elif kind == "ClassificationOutput":
                node("Identity", src, out)
            else:
                op = {"ReLU": "Relu", "Addition": "Add", "Softmax": "Softmax",
                      "GlobalAveragePooling2D": "GlobalAveragePool"}[kind]
                node(op, src, out, **({"axis": 1} if op == "Softmax" else {}))
            known.add(out)
            remaining.remove(layer)

    graph = h.make_graph(nodes, key,
                         [h.make_tensor_value_info("pixels", TensorProto.FLOAT, [1, channels, height, width])],
                         [h.make_tensor_value_info(info["layers"][-1]["name"], TensorProto.FLOAT,
                                                   [1, len(info["labels"])])], weights)
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 13)], ir_version=8)
    onnx.checker.check_model(model, full_check=True)

    metadata = {"size": info["size"], "labels": info["labels"]}
    reference_path = BUILD / f"{key}_reference.json"
    if not reference_path.is_file():
        raise RuntimeError(f"{key}: MATLAB reference scores required before publishing this model")
    reference = json.loads(reference_path.read_text())
    cases = np.fromfile(BUILD / f"{key}_samples.bin", dtype=np.uint8).reshape(-1, channels, height, width)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
    scores = np.stack([session.run(None, {"pixels": case[None].astype(np.float32)})[0][0] for case in cases])
    expected = np.asarray(reference.pop("scores"))
    np.testing.assert_allclose(scores, expected, rtol=1e-3, atol=2e-5)
    np.testing.assert_array_equal(scores.argmax(1), expected.argmax(1))
    metadata["verification"] = {"samples": len(cases), "max_absolute_error": float(np.abs(scores - expected).max())}
    metadata["benchmark"] = reference
    onnx.save(model, MODELS / f"{key}.onnx")
    (MODELS / f"{key}.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(key, metadata["verification"], "test accuracy", reference["accuracy"])


if __name__ == "__main__":
    MODELS.mkdir(exist_ok=True)
    for model_id in IDS:
        convert(model_id)
