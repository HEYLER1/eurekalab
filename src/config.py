import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]


### Path to the Data and Results directories
INPUT_DATA_DIR = str(Path(os.environ.get('TEXTRON_INPUT_DATA_DIR', BASE_DIR / 'data/eurekalab/textron-devanagari-3')).resolve()) + os.sep
RESULTS_DATA_DIR = str(Path(os.environ.get('TEXTRON_RESULTS_DATA_DIR', BASE_DIR / 'results')).resolve()) + os.sep


### Keep True if True labels are available, else False
GROUND_TRUTH_AVAILABLE = os.environ.get('TEXTRON_GROUND_TRUTH_AVAILABLE', '0') == '1'
ANALYZE_LFS = os.environ.get('TEXTRON_ANALYZE_LFS', '0') == '1'
DEVICE = os.environ.get('TEXTRON_DEVICE', 'cpu')
TEXT_CLASSES_FILE = str(BASE_DIR / 'text_classes.json')

### Path to images and the ground truths
INPUT_IMG_DIR    = os.path.join(INPUT_DATA_DIR, 'images/')
GROUND_TRUTH_DIR = os.path.join(INPUT_DATA_DIR, 'txt/')


### Directories for resultant predictions
MODEL = 'SAP_8LF'
RESULT_VALUE = 'devanagari'

RESULTS_DIR     = os.path.join(RESULTS_DATA_DIR, 'cage/' + str(RESULT_VALUE) + '/')
OUT_TXT_DIR     = os.path.join(RESULTS_DATA_DIR, "txt/" + str(RESULT_VALUE) + '/')
PREDICTIONS_DIR = os.path.join(RESULTS_DATA_DIR, "predictions/" + str(RESULT_VALUE) + '/')

## Train or Test Flag
PRED_ONLY = True
CAGE_EPOCHS = 50
PARAMS_LOADED = False

PARAMS_PATH     = os.path.join(RESULTS_DATA_DIR, "params/")
PARAMS_FILE = os.environ.get('TEXTRON_PARAMS_FILE', PARAMS_PATH + str(MODEL) + '_params.pkl')



### Hyperparameters for Shrinkage threshold on LF outputs
WIDTH_THRESHOLD = 0.9
HEIGHT_THRESHOLD = 0.7

### Hyperparameter for Contour thickness to generate bboxes
CONTOUR_THICKNESS = 5
SEGMENT_THICKNESS = 5

### This is used when already DL model results are present, to save time
ANN_DOCTR_DIR = './../testing_sample/doctr_txt/'

### Used in MASK model LF to change intensity as hyperparameter
LUMINOSITY = 1.0

### Experimental signal options (defaults reproduce the reference baseline)
BINARIZATION = os.environ.get('TEXTRON_BINARIZATION', 'otsu')  # otsu | sauvola
SAUVOLA_WINDOW = int(os.environ.get('TEXTRON_SAUVOLA_WINDOW', '25'))
SAUVOLA_K = float(os.environ.get('TEXTRON_SAUVOLA_K', '0.2'))
TESSERACT_LANG = os.environ.get('TEXTRON_TESSERACT_LANG') or None  # None = Tesseract default (eng)
NESTED_CONTAINMENT = float(os.environ['TEXTRON_NESTED_CONTAINMENT']) if os.environ.get('TEXTRON_NESTED_CONTAINMENT') else None

### Choose the Labeling Functions which should be run
lab_funcs = [ 
   # "CONVEX_HULL_LABEL_PURE", 
   # "CONVEX_HULL_LABEL_NOISE", 
   #"EDGES_LABEL", 
   #"EDGES_LABEL_REVERSE",
   # "EDGES_LABEL_REVERSE", 
   # "PILLOW_EDGES_LABEL", 
   # "PILLOW_EDGES_LABEL_REVERSE",
   "DOCTR_LABEL",
   "DOCTR_LABEL_REVERSE",
   # "DOCTR_LABEL2",
   "TESSERACT_LABEL",
   "TESSERACT_LABEL_REVERSE",
   "CONTOUR_LABEL",
   "CONTOUR_LABEL_REVERSE",
   # "MASK_HOLES_LABEL",
   # "MASK_OBJECTS_LABEL",
   "SEGMENTATION_LABEL",
   "SEGMENTATION_LABEL_REVERSE"
]

QUALITY_GUIDE = [0.9, 0.95, 0.75, 0.95, 0.85, 0.95, 0.85, 0.95]

### Other Quality Guides that has been tried out for respective Chosen LFs
# [0.99, 0.99, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8]
#[0.9, 0.95, 0.75, 0.95, 0.85, 0.95, 0.85, 0.95]
# [0.99, 0.99, 0.01, 0.01, 0.99, 0.99, 0.01, 0.01]
# 8LF new [0.9, 0.95, 0.75, 0.95, 0.85, 0.95, 0.85, 0.95]
# 8LF [0.95, 0.99, 0.95, 0.99, 0.75, 0.99, 0.1, 0.99]
# [0.85, 0.9, 0.95, 0.99]
# QUALITY_GUIDE =  [0.8, 0.8, 0.85, 0.95, 0.8, 0.95, 0.8, 0.95, 0.85, 0.9]
# [0.9, 0.99, 0.9, 0.99]
# 11LF [0.9, 0.8, 0.8, 0.75, 0.95, 0.8, 0.95, 0.8, 0.99, 0.85, 0.9]

SPLIT_THRESHOLD = 0


