# SteelVision AI

Surface-defect classification from four trained MATLAB networks. The Python service runs their exported ONNX graphs on CPU. The website supports drag-and-drop and file selection, single-model and four-model inference, class probabilities, per-model inference time, held-out accuracy, macro and per-class precision, recall, and F1, and confusion matrices.

## Start on Windows

Double-click **Start-SteelVision.bat**. It finds a working 64-bit Python and installs the dependencies on first use if needed. Open the local address shown in the window. For manual setup with Python 3.12, run the following from this folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Open [SteelVision AI](http://127.0.0.1:8000). Upload a steel surface image and choose **Run inspection**. Use JPEG, PNG, or BMP up to 10 MB and 20 million pixels. The service handles images in memory.

## Deploy with Docker

```sh
docker build -t steelvision-ai .
docker run --rm -p 8000:8000 steelvision-ai
```

The same Dockerfile can be built by a container host or pushed to a registry and deployed from there. Use Linux x86-64, start with two CPU cores and 1 GiB of memory, expose port 8000 (or set the host-provided PORT), and use GET /health for the readiness probe. It returns HTTP 200 when all four models load. Use the host's public HTTPS URL for the classroom demo. Include the four ONNX files and corresponding JSON files in the deployment. The container uses the exported ONNX files and can optionally use a held-out image bundle. It needs no MATLAB installation.

## What MATLAB found

- Custom CNN, Custom CNN Repeat, and Lightweight CNN are saved as SeriesNetwork objects with 200 × 200 RGB inputs and learned mean subtraction.
- ResNet-18 is a DAGNetwork with a 224 × 224 RGB input and learned z-score normalization.
- All four classifiers output scores in the saved order: crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches.
- NEU_DET_DataSplit.mat contains three ImageDatastore objects with 1,440 training, 180 validation, and 180 test file references. The MAT attachment does not embed the images. All referenced files resolved on the original computer, so MATLAB could evaluate the original 180-image test split. The hosted random-image demo uses the 180 held-out images and their labels. Dataset images are excluded from this Git repository. To enable random test images locally, generate models/test-images.zip from the original test split using the export command below.

## Rebuild and verify the exports

The ONNX converter uses the extracted layers, connections, trained weights, input normalization statistics, and output label order. It encodes the supported layer types as standard ONNX operators and does not retrain. This path was selected because the MathWorks ONNX support package was not found on the machine. MathWorks also provides its own [ONNX export support package](https://www.mathworks.com/help/deeplearning/ref/exportonnxnetwork.html).

To reproduce, place the five MAT files in `source/` and make the original image paths accessible to MATLAB. If moving the dataset, restore the datastore paths without changing their order or labels. Use the MATLAB release that can load these files (R2026a was used here), Deep Learning Toolbox, Image Processing Toolbox and Statistics and Machine Learning Toolbox. From the project folder:

```powershell
matlab -batch "addpath('matlab'); inspect_models"
matlab -batch "addpath('matlab'); extract_models"
matlab -batch "addpath('matlab'); export_test_images"
.\.venv\Scripts\python.exe -m pip install onnx
.\.venv\Scripts\python.exe convert.py
```

The converter checks the graph with ONNX and requires agreement with MATLAB on top class and all six scores before saving each deployment artifact. The tolerances are absolute 0.00002 and relative 0.001, measured on identically preprocessed pixels from the held-out split. Verification counts, max score differences, and MATLAB test results are in each model JSON. The web upload path converts images to RGB, applies EXIF orientation and resizes with Pillow bicubic. The MATLAB benchmark uses MATLAB imresize, so non-native input sizes can produce slightly different pixels. Displayed confidence is the model's softmax score. Live inference time covers the ONNX call and excludes upload, resize, and rendering.

For a deployment smoke check, open the site, confirm four models are online, and upload a real steel surface image. Verify that the comparison shows four results, then run the same image with a single model and check its scores agree. Benchmark accuracy comes from labeled test images and does not change when an image is uploaded.

To repeat the HTTP smoke check from the project folder, run python verify.py PATH_TO_STEEL_IMAGE while the server is running. Add --base with your deployed HTTPS URL to check a remote instance.
