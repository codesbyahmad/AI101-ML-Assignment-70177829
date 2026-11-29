# C3 data
Download with the Kaggle API (needs your API token) from the task folder:
```
kaggle datasets download -d adityajn105/flickr8k --unzip -p data/
```
Expected file: `captions.txt and the Images/ folder`. On Kaggle Notebooks use *Add Input* to attach `adityajn105/flickr8k`, not a Flickr8K feature-only dataset; restart the session if the input was attached after it started. The notebook finds the file automatically. Do not commit the data.
The notebook includes its own shared helpers, so Kaggle does not need a separate `common.py` upload.

## Local NVIDIA GPU (Windows)
Install the CUDA-enabled PyTorch build into the same Python environment used by the notebook:
```
py -3.11 -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
```
Restart the notebook kernel. The first cell should report `cuda` and the GPU name. The notebook uses a smaller image batch on CUDA to fit GPUs with limited VRAM.
