from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "model" / "model.onnx"


app = FastAPI()

session = ort.InferenceSession(
    MODEL_PATH
)
class_to_label = {
    0: "T-shirt/top", 1: "Trouser", 2: "Pullover",
    3: "Dress",       4: "Coat",    5: "Sandal",
    6: "Shirt",       7: "Sneaker", 8: "Bag", 
    9: "Ankle boot",
}


@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """
    Обработать ошибку и вернуть в формате KServe V2
    """
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": str(exc.detail)}
    )


@app.get("/v2/")
def get_server_metadata():
    return {
        "name": "Fashion MNIST Classification Inference Server",
        "version": "1",
        "extensions": []
    }


@app.get("/v2/health/ready")
def get_server_ready_status():
    return {
        "live": True
    }


@app.get("/v2/health/live")
def get_server_live_status():
    return {
        "live": True
    }


@app.get("/v2/models/fashion_mnist_classifier/ready")
def get_model_ready_status():
    images = np.random.rand(1, 1, 28, 28)
    _, _ = predict(images)
    return {
        "name": "Fashion-MNIST CNN Classifier",
        "ready": True,
    }


@app.get("/v2/models/fashion_mnist_classifier")
def get_model_metadata():
    return {
        "name": "Fashion-MNIST CNN Classifier",
        "versions": ["1"],
        "platform": "onnx_onnxv1",
        "inputs": [
            {
                "name": "images",
                "datatype": "FP32",
                "shape": [-1, 1, 28, 28],
            }
        ],
        "outputs": [
            {
                "name": "logits",
                "datatype": "FP32",
                "shape": [-1, 10],
            },
            {
                "name": "labels",
                "datatype": "BYTES", 
                "shape": [-1]
            }
        ]
    }


def predict(images):
    """
    Args:
        images: np.ndarray shape of [batch, 1, 28, 28]
    
    Returns:
        logits: np.ndarray shape of [batch, 10]
        labels: list length of batch with class labels

    """
    mean = 0.2860
    std = 0.3530

    x = (images - mean) / std
    x = x.astype(np.float32)

    logits, = session.run(["logits"], {"images": x})
    logits = logits.astype(np.float32)

    classes = np.argmax(logits, axis=1)
    labels = [
        class_to_label[int(cls)] 
        for cls in classes
    ]

    return logits, labels


def validate_inference_inputs(inputs):
    if not isinstance(inputs, list) or len(inputs) != 1:
        raise HTTPException(
            status_code=400,
            detail="Exactly one input tensor is required"
        )

    tensor = inputs[0]

    if tensor.get("name") != "images":
        raise HTTPException(
            status_code=400,
            detail="Input tensor must be named 'images'"
        )

    if tensor.get("datatype") != "FP32":
        raise HTTPException(
            status_code=400,
            detail="Input datatype must be FP32"
        )

    shape = tensor.get("shape")

    if (
        not isinstance(shape, list)
        or len(shape) != 4
        or any(type(dim) is not int for dim in shape)
        or shape[0] <= 0
        or shape[1:] != [1, 28, 28]
    ):
        raise HTTPException(
            status_code=400,
            detail="Expected input shape [batch, 1, 28, 28]"
        )

    data = tensor.get("data")

    try:
        images = np.asarray(data, dtype=np.float32)
    except (ValueError, TypeError):
        raise HTTPException(
            status_code=400,
            detail="Input data must contain numeric values"
        )

    if images.size != np.prod(shape):
        raise HTTPException(
            status_code=400,
            detail="Input data size does not match tensor shape"
        )

    images = images.reshape(shape)

    if not np.all(np.isfinite(images)):
        raise HTTPException(
            status_code=400,
            detail="Input contains NaN or Infinity"
        )

    return images


def filter_inference_outputs(request, outputs):
    requested_outputs = request.get("outputs")

    if requested_outputs is None:
        return outputs

    requested_tensors = {
        tensor["name"] for tensor in requested_outputs
    }

    if any(
        name not in {"logits", "labels"}
        for name in requested_tensors
    ):
        raise HTTPException(
            status_code=400,
            detail=f"""
            Requested tensors contain invalid name(s)
            Available tensors are: logits, labels
            Requested tensor names: {requested_tensors}
            """
        )

    return [
        output for output in outputs
        if output["name"] in requested_tensors
    ]


@app.post("/v2/models/fashion_mnist_classifier/infer")
async def inference(request: Request):
    inference_request = await request.json()
    inputs = inference_request.get("inputs")
    
    images = validate_inference_inputs(inputs)
    logits, labels = predict(images)

    outputs = [
        {
            "name": "logits",
            "datatype": "FP32",
            "shape": list(logits.shape),
            "data": logits.tolist()
        },
        {
            "name": "labels",
            "datatype": "BYTES",
            "shape": [len(labels)],
            "data": labels
        }
    ]

    outputs = filter_inference_outputs(
        inference_request, outputs
    )

    return {
        "id": inference_request.get("id"),
        "model_name": "fashion_mnist_classifier",
        "model_version": "1",
        "outputs": outputs
    }
