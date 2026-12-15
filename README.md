# Handwritten Number Reader

Computer Engineering internship work on recognizing a sequence of handwritten digits in a grayscale image. The report notebook explores a single-digit convolutional classifier and a separate convolutional–recurrent model for digit strings.

## From image to digit string

![OCR pipeline from grayscale image and convolutional encoder to recurrent sequence and CTC decoding](docs/recognition-pipeline.png)

The sequence model uses convolution and pooling to extract visual features. A reshape converts the feature map into timesteps, a dense layer projects each step, and two bidirectional LSTM layers model the sequence before a softmax scores the possible symbols. Connectionist temporal classification (CTC) trains using whole digit strings and decodes predictions without needing the pixel boundary of each digit.

![Illustrative CTC path that turns repeated digits and blanks into 207](docs/ctc-example.png)

## Recorded evaluation

The saved Colab run compares segmenting a string into individual digits and classifying them with recognizing the entire number using a convolutional recurrent neural network (CRNN) and CTC. A prediction counted as correct when its decoded number matched the reference number.

| Evaluation set | Method | Exact match |
| --- | --- | ---: |
| ORAND-CAR-2014 test split | Segment digits, then classify | 315 / 1,172 (26.88%) |
| ORAND-CAR-2014 test split | CRNN + CTC | 1,065 / 1,172 (90.87%) |
| DIDA | CRNN + CTC | 27.12% |
| CVL | CRNN + CTC | 43.34% |

![Exact-match accuracy from the original Colab run on the ORAND-CAR test split, DIDA and CVL](docs/evaluation-results.png)

The two ORAND-CAR figures use the notebook's 1,172-image test split. The DIDA and CVL rows report separate evaluations from the same notebook. The figures and plotted values come from the saved Colab outputs.

## Original notebooks

| Notebook | What it covers |
| --- | --- |
| [Colab report](notebooks/colab-report.ipynb) · [open original in Colab](https://colab.research.google.com/drive/1XmUEnPuY1WMDeFpW8Z_zw8NRcGG9oPVq) | Preprocessing, baseline single-digit classification and the CTC sequence pipeline |
| [Jupyter snapshot 38](notebooks/jupyter-training-38.ipynb) | Earlier training and evaluation experiments |
| [Jupyter snapshot 61](notebooks/jupyter-training-61.ipynb) | Later training and evaluation experiments |
| [Jupyter notes](notebooks/jupyter-notes.ipynb) | Preprocessing and runtime exploration |

Use a notebook environment with TensorFlow/Keras, NumPy and scikit-image. Update the dataset paths in the data-loading cells to point to your copy of the corresponding datasets. The source cells are from the original notebooks; the archived copies start with cleared outputs.
