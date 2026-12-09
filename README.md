# YOLO export for Jetson Nano

Does moving image normalization into the exported detector change its predictions on the same input?

Super AI Engineer · [Explore the notebook](notebooks/main.ipynb)

## Comparing two ONNX graphs on one image

On the Colab test image, the maximum absolute output difference was **0.0** (cell 9). Decoding returned five boxes above 0.25 confidence, including a bus at 0.925 (cell 10). Jetson Nano is the deployment target. The source provides no on-device inference log or latency measurement.

## Comparing the detector input contracts

![Reference and deployment graphs differ in where they divide by 255.](figures/technical-detail.png)

The export fixes the detector input to a batch of one RGB image at 640 × 640, with channels first, and uses ONNX opset 12. Both paths letterbox the image, reorder BGR to RGB and convert to float32. The reference graph expects values divided by 255 on the host. The modified graph accepts float32 pixel values in the 0–255 range and performs that division at its input. Applying host normalization to this variant would scale its input twice.

The notebook also rewrites remainder operations using division, multiplication and subtraction. The parity check compares the raw output tensors before confidence filtering, so agreement covers more than the five boxes displayed by the decoder. It covers one image in Colab ONNX Runtime. Jetson Nano latency, memory use and on-device compatibility still require a hardware run.

## How it works

I tested a deployment workflow with YOLO26n weights and a reference bus image. The same image is passed through both ONNX exports to compare their outputs.

The Colab notebook exports a fixed-shape YOLO26n detector, adjusts operators and embeds normalization in a deployment variant. Both graph paths process the same bus image, and the notebook compares their raw output tensors before decoding boxes.

```mermaid
flowchart TD
    n0["YOLO26n weights"]
    n1["Fixed image dimensions"]
    n2["Export ONNX"]
    n3["Adapt graph inputs"]
    n4["ONNX Runtime comparison"]
    n5["Deployment files"]
    n0 --> n1
    n1 --> n2
    n2 --> n3
    n3 --> n4
    n4 --> n5
```

## Run the project

Run the export notebook on Colab with ultralytics, ONNX and ONNX Runtime. Generate the two graphs and compare predictions on bus.jpg before copying an ONNX file to a deployment device.

[Main notebook](notebooks/main.ipynb)

Archived source: `Copy of ONNX Exporter for YOLO26n running on Jetson Nano`. Cell numbers refer to the saved notebook order.

## Sources

- [Detector and test-image source](https://github.com/ultralytics/assets)
