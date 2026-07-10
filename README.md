# GPU-Accelerated Multimodal Visual Question Answering

**Asra Jamal · Research Intern, Birla Institute of Technology, Mesra**

Visual question answering (VQA) takes an image and a natural-language question and predicts an answer grounded in the image. This project documents the model I developed during my BIT Mesra research internship and includes a runnable [PyTorch demo](VQA_Complete_Notebook.ipynb).

## Research implementation

I developed a multimodal model with a **ResNet-50** image encoder and **100-dimensional GloVe** word embeddings. A bidirectional GRU encoded the question, and an attention-based fusion module combined the visual and textual features for answer classification. I trained the model in PyTorch on BIT Mesra's GPU/HPC environment.

| Stage | Implementation |
| --- | --- |
| Data | Images and question–answer records, with a fixed answer vocabulary |
| Image encoding | ResNet-50 convolutional features |
| Question encoding | GloVe embeddings and a bidirectional GRU |
| Fusion | Attention-based combination of visual and textual features |
| Prediction | Fully connected classifier over the answer vocabulary |
| Training | Cross-entropy loss, Adam, and validation-based learning-rate scheduling on GPU/HPC |

The repository includes the research architecture description and a synthetic demonstration. The original HPC training code, research dataset, model checkpoints, and benchmark results are outside this release.

## Runnable PyTorch demo

The [notebook](VQA_Complete_Notebook.ipynb) generates 48 × 48 scenes of colored circles, squares, and triangles. It uses a three-block CNN to extract a 6 × 6 grid of image features and an LSTM to encode questions. Question-conditioned soft attention pools the visual regions. Element-wise fusion combines the pooled image features and question vector before classification across 14 answer classes.

The notebook trains both the multimodal model and a question-only baseline, reports accuracy by question type, plots attention heatmaps, and returns the top three predictions for new scenes.

### Results from the saved notebook run

| Model | Synthetic validation accuracy |
| --- | ---: |
| Question-only baseline | 40.5% |
| Image + question with spatial attention | 92.9% |

The saved run used 900 generated training scenes and 200 generated validation scenes (3,333 and 748 question–answer examples). Counting reached 75.0% accuracy, compared with 98.3% for shape and 100% for color and yes/no. These figures describe the synthetic demo.

## Run locally

Use Python 3.12 or a Python version supported by your PyTorch installation. The demo generates its data locally and selects CUDA when available, with CPU as the fallback.

```bash
git clone https://github.com/Asra-jml/multimodal-visual-question-answering.git
cd multimodal-visual-question-answering
python -m pip install -r requirements.txt
jupyter lab VQA_Complete_Notebook.ipynb
```

Select the Python kernel where you installed the dependencies, then choose **Restart Kernel and Run All Cells**. The saved CPU run took a few minutes. Timing and scores can vary with the environment.

## Repository files

| File | Purpose |
| --- | --- |
| [VQA_Complete_Notebook.ipynb](VQA_Complete_Notebook.ipynb) | Data generation, model, training, evaluation, attention maps, and inference |
| [requirements.txt](requirements.txt) | Notebook and Python dependencies |
