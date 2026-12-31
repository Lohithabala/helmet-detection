# Helmet Detection for Worksite Safety
YOLOv8n fine-tuned to detect `helmet` and `no-helmet`, with a Streamlit demo.

## Run
1. `pip install -r requirements.txt`
2. Download the Kaggle "Hard Hat Detection" dataset and unzip it into `raw/`
   (so you have `raw/images` and `raw/annotations`).
3. `python prepare_data.py`
4. `python train.py` (use a GPU, e.g. Google Colab; this saves `best.pt`)
5. `streamlit run app.py`

The webcam option only works when the app runs on your own computer.
