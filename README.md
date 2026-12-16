# Handwritten Number Reader

Computer Engineering internship work on recognizing a sequence of handwritten digits in a grayscale image. The report notebook explores a single-digit convolutional classifier and a separate convolutional–recurrent model for digit strings.

## From image to digit string

![OCR pipeline from grayscale image and convolutional encoder to recurrent sequence and CTC decoding](docs/recognition-pipeline.png)

The sequence model uses convolution and pooling to extract visual features. A reshape converts the feature map into timesteps, a dense layer projects each step, and two bidirectional LSTM layers model the sequence before a softmax scores the possible symbols. Connectionist temporal classification (CTC) trains using whole digit strings and decodes predictions without needing the pixel boundary of each digit.

![Illustrative CTC path that turns repeated digits and blanks into 207](docs/ctc-example.png)

## How the two approaches handle a number

The baseline finds digit intervals in the image, resizes each crop to 28 × 28 and passes it to the single-digit CNN. Reading the complete number depends on both finding the correct intervals and classifying each crop. The sequence model instead resizes the entire grayscale image to the dimensions derived from the training set and processes it as a single example.

| Stage | Sequence model representation |
| --- | --- |
| Convolution and pooling | For an input of height `H` and width `W`, the final feature map has `floor(H / 16) × floor(W / 8)` cells with 256 channels. |
| Spatial-to-sequence reshape | Each feature-map cell becomes one timestep. A dense layer projects each 256-value vector to 64 features before the bidirectional LSTMs. |
| CTC training and decoding | Training counts the true digits before `-1` label padding. Decoding uses the full output sequence, then converts the decoded digits into a number. |

The feature-map reshape gives the recurrent layers a sequence to work with even when a handwritten digit overlaps its neighbor. The earlier CTC diagram illustrates how several timesteps can map to one output symbol. [Colab source](notebooks/colab-report.ipynb)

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

## Dataset sources

| Dataset | Exact input used in the internship notebooks | Source |
| --- | --- | --- |
| ORAND-CAR-2014 | The Colab report combines image and label files from CAR-A and CAR-B, then makes its own 90/10 holdout split. The 1,172-image results above refer to that holdout. | [ICFHR 2014 competition and dataset download](https://www.orand.cl/icfhr2014-hdsr/#datasets) |
| DIDA | The transfer evaluation reads the 12,000-string release and its `DIDA_12000_String_Digit_Labels.csv` label file. | [DIDA project and releases](https://didadataset.github.io/DIDA/) · [Kaggle distribution used in Colab](https://www.kaggle.com/datasets/ayavariabdi/didadataset) |
| CVL digit strings | The CVL evaluation reads the `cvl-strings-eval.zip` images and their filename labels. | [CVL digit-string dataset and original citation](https://zenodo.org/records/1492173) |

## Original notebooks

| Notebook | What it covers |
| --- | --- |
| [Colab report](notebooks/colab-report.ipynb) · [open original in Colab](https://colab.research.google.com/drive/1XmUEnPuY1WMDeFpW8Z_zw8NRcGG9oPVq) | Preprocessing, baseline single-digit classification and the CTC sequence pipeline |
| [Jupyter snapshot 38](notebooks/jupyter-training-38.ipynb) | Earlier training and evaluation experiments |
| [Jupyter snapshot 61](notebooks/jupyter-training-61.ipynb) | Later training and evaluation experiments |
| [Jupyter notes](notebooks/jupyter-notes.ipynb) | Preprocessing and runtime exploration |

Use a notebook environment with TensorFlow/Keras, NumPy and scikit-image. Update the dataset paths in the data-loading cells to point to your copy of the corresponding datasets. The source cells are from the original notebooks; the archived copies start with cleared outputs.
