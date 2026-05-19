Wavelet-NAFNet for Low-Dose CT Denoising
==========================================

This project implements a lightweight Wavelet-NAFNet model for low-dose CT image denoising.

The model follows a residual noise-prediction strategy. Instead of directly generating the full-dose CT image, the network predicts the noise component in the quarter-dose CT image. The denoised image is then reconstructed by subtracting the predicted noise from the noisy input:

    predicted_clean = noisy_input - predicted_noise

The architecture uses the Haar discrete wavelet transform (DWT) to decompose the input image into low-frequency and high-frequency subbands. The low-frequency branch focuses on global anatomical structure and smooth intensity information, while the high-frequency branch focuses on edges, textures, fine anatomical details, and noise-sensitive components.


Main Features
-------------

- Wavelet-based NAFNet architecture for LDCT denoising
- Residual noise-prediction instead of direct clean-image prediction
- Haar DWT and inverse Haar DWT
- Separate low-frequency and high-frequency NAFNet branches
- Charbonnier noise reconstruction loss
- Gradient preservation loss
- AdamW optimizer
- Cosine annealing learning-rate scheduler
- Patient-level train/test split support
- Evaluation using RMSE, PSNR, SSIM, and noise RMSE
- Prediction figure generation for paper-style visual comparison


Project Structure
-----------------

Project/
|
├── config.py
├── train.py
├── evaluate.py
├── predict.py
├── README.md
|
├── data/
|   ├── __init__.py
|   ├── schemas.py
|   ├── collate.py
|   └── datasets.py
|
├── models/
|   ├── __init__.py
|   ├── base.py
|   ├── factory.py
|   └── wavelet_nafnet.py
|
├── training/
|   ├── __init__.py
|   ├── losses.py
|   ├── trainer.py
|   ├── checkpointing.py
|   └── metrics.py
|
├── visualization/
|   ├── __init__.py
|   └── dicom_plotter.py
|
├── utils/
|   ├── __init__.py
|   ├── device.py
|   └── seed.py
|
├── train_split.csv
├── test_split.csv
|
└── outputs/
    ├── checkpoints/
    ├── metrics/
    └── figures/


Model Overview
--------------

The model takes a normalized quarter-dose CT image as input:

    Input:  [B, 1, 512, 512]
    Output: predicted clean image and predicted noise map

The forward process is:

    Noisy input
        ↓
    Haar DWT
        ↓
    LL subband → Low-frequency NAFNet branch
    LH, HL, HH subbands → High-frequency NAFNet branch
        ↓
    Haar IDWT
        ↓
    Final 3×3 convolution
        ↓
    Predicted noise
        ↓
    Predicted clean = noisy input - predicted noise

Default architecture:

    Low-frequency branch:
        width = 16
        encoder blocks = (1, 2, 2)
        middle blocks = 4
        decoder blocks = (2, 2, 1)

    High-frequency branch:
        width = 16
        encoder blocks = (2, 3, 3)
        middle blocks = 6
        decoder blocks = (6, 6, 3)

The high-frequency branch is deeper because high-frequency wavelet subbands contain both fine anatomical details and noise-sensitive components.


Dataset Format
--------------

The project expects paired DICOM images:

    Quarter-dose CT image  → noisy input
    Full-dose CT image     → clean reference

Your CSV files should contain paths to both images.

Accepted column names for the full-dose image:

    fd_path
    full_dose_path
    full_dose
    clean_path
    clean
    A

Accepted column names for the quarter-dose image:

    qd_path
    quarter_dose_path
    quarter_dose
    noisy_path
    noisy
    B

Optional metadata columns:

    patient_id
    instance_number

Example CSV:

    fd_path,qd_path,patient_id,instance_number
    /path/to/full_dose_001.dcm,/path/to/quarter_dose_001.dcm,L001,1
    /path/to/full_dose_002.dcm,/path/to/quarter_dose_002.dcm,L001,2

The default files expected by the project are:

    train_split.csv
    test_split.csv

You can change these paths in config.py.


Preprocessing
-------------

Each DICOM image is converted to Hounsfield Units using:

    HU = pixel_array × RescaleSlope + RescaleIntercept

Then both quarter-dose and full-dose images are clipped to:

    [-1024, 1024] HU

For each paired slice, the mean and standard deviation are computed from the quarter-dose image:

    mean = mean(quarter_dose)
    std  = std(quarter_dose)

Both images are normalized using the quarter-dose statistics:

    qd_norm = (qd_hu - mean) / std
    fd_norm = (fd_hu - mean) / std

The target noise is computed as:

    target_noise = qd_norm - fd_norm

This matches the residual noise-prediction setup:

    predicted_clean = noisy - predicted_noise


Loss Function
-------------

The training objective is:

    L_total = 0.8 × L_noise + 0.2 × L_grad

where:

    L_noise = Charbonnier(predicted_noise, target_noise)
    L_grad  = gradient loss between predicted clean and full-dose reference

The Charbonnier loss is:

    L(x, y) = mean(sqrt((x - y)^2 + eps^2))

with:

    eps = 1e-3

The gradient loss compares horizontal and vertical gradients:

    L_grad =
    Charbonnier(∇x predicted_clean, ∇x target_clean)
    +
    Charbonnier(∇y predicted_clean, ∇y target_clean)

This helps preserve edges and anatomical structure.


Installation
------------

Create a virtual environment:

    python -m venv .venv

Activate it.

Windows:

    .venv\Scripts\activate

Linux/macOS:

    source .venv/bin/activate

Install dependencies:

    pip install torch torchvision torchaudio
    pip install numpy pandas pydicom matplotlib scikit-image tqdm

If you are using CUDA, install the correct PyTorch version for your CUDA setup from the official PyTorch installation instructions.


Configuration
-------------

All main settings are in:

    config.py

Important default values:

    train_csv = "train_split.csv"
    test_csv = "test_split.csv"

    num_epochs = 150
    batch_size = 4
    lr = 1e-4
    min_lr = 1e-6
    weight_decay = 1e-4
    grad_clip = 1.0

    noise_weight = 0.8
    grad_weight = 0.2

    model.name = "wavelet_nafnet"

If you get CUDA memory errors, reduce:

    batch_size = 4

to:

    batch_size = 2

or:

    batch_size = 1


Training
--------

Run:

    python train.py

During training, the script will:

    1. Load the training CSV
    2. Build the Wavelet-NAFNet model
    3. Use AdamW optimizer
    4. Use cosine annealing learning-rate scheduling
    5. Train with noise loss and gradient loss
    6. Save checkpoints
    7. Save training history

Expected output:

    Training Wavelet-NAFNet
    Trainable parameters: 1,887,038
    Epoch 001/150 | Batch ...

Checkpoints are saved to:

    outputs/checkpoints/

Main checkpoint files:

    generator_last.pth
    generator_best.pth
    generator_epoch_001.pth
    checkpoint_last.pth
    checkpoint_best.pth
    checkpoint_epoch_001.pth

The difference is:

    generator_*.pth
        Contains only model weights.

    checkpoint_*.pth
        Contains model weights, optimizer state, epoch, config, and history.

Training history is saved as:

    outputs/checkpoints/history.json


Evaluation
----------

Run evaluation on the default test set:

    python evaluate.py

Evaluate a specific checkpoint:

    python evaluate.py --checkpoint outputs/checkpoints/generator_best.pth

Evaluate another CSV file:

    python evaluate.py --checkpoint outputs/checkpoints/generator_best.pth --csv test_3mm_D45.csv

Evaluate piglet CT data:

    python evaluate.py --checkpoint outputs/checkpoints/generator_best.pth --csv piglet_test.csv

Save visual examples during evaluation:

    python evaluate.py --save-figures --max-figures 10

By default, metrics are computed in normalized image space. This matches the small RMSE values used in the paper.

To evaluate in HU space:

    python evaluate.py --compute-in-hu

Evaluation reports:

    Number of samples
    Clean RMSE
    Clean PSNR
    Clean SSIM
    Noise RMSE

Outputs are saved to:

    outputs/metrics/

Files:

    test_metrics.csv
    test_metrics_summary.json


Prediction and Visualization
----------------------------

To save prediction figures:

    python predict.py --checkpoint outputs/checkpoints/generator_best.pth --max-examples 10

Figures are saved to:

    outputs/figures/predictions/

Default figure layout:

    Noisy | FD reference | Target noise | Predicted clean | Predicted noise

To save simpler figures without noise maps:

    python predict.py --checkpoint outputs/checkpoints/generator_best.pth --max-examples 10 --no-noise

This creates:

    Noisy | FD reference | Predicted clean

You can also use a different CSV:

    python predict.py --checkpoint outputs/checkpoints/generator_best.pth --csv test_3mm_D45.csv --max-examples 10


Output Folders
--------------

After running training, evaluation, and prediction, your outputs/ folder will look like:

outputs/
|
├── checkpoints/
|   ├── generator_last.pth
|   ├── generator_best.pth
|   ├── generator_epoch_001.pth
|   ├── checkpoint_last.pth
|   ├── checkpoint_best.pth
|   └── history.json
|
├── metrics/
|   ├── test_metrics.csv
|   └── test_metrics_summary.json
|
└── figures/
    ├── predictions/
    └── evaluation_examples/


Running from VS Code
--------------------

1. Open VS Code.
2. Go to:

       File → Open Folder

3. Select the project folder.
4. Open a terminal in VS Code:

       Terminal → New Terminal

5. Activate your environment.

Windows:

       .venv\Scripts\activate

Linux/macOS:

       source .venv/bin/activate

6. Select the Python interpreter:

       Ctrl + Shift + P → Python: Select Interpreter → choose .venv

7. Run training:

       python train.py

8. Run evaluation:

       python evaluate.py --checkpoint outputs/checkpoints/generator_best.pth

9. Save prediction figures:

       python predict.py --checkpoint outputs/checkpoints/generator_best.pth --max-examples 10


Recommended Workflow
--------------------

Use this order:

    python train.py
    python evaluate.py --checkpoint outputs/checkpoints/generator_best.pth
    python predict.py --checkpoint outputs/checkpoints/generator_best.pth --max-examples 10

For generalization testing:

    python evaluate.py --checkpoint outputs/checkpoints/generator_best.pth --csv test_1mm_B30.csv
    python evaluate.py --checkpoint outputs/checkpoints/generator_best.pth --csv test_3mm_D45.csv
    python evaluate.py --checkpoint outputs/checkpoints/generator_best.pth --csv test_1mm_D45.csv
    python evaluate.py --checkpoint outputs/checkpoints/generator_best.pth --csv piglet_test.csv


Troubleshooting
---------------

1. ModuleNotFoundError: No module named 'data'

You are probably not running from the main project folder.

Make sure you are inside:

    Project/

Then run:

    python train.py

Do not run the script from inside data/, models/, or another subfolder.


2. FileNotFoundError: train_split.csv

Check the CSV path in:

    config.py

If your CSV is inside a folder, change:

    train_csv = "train_split.csv"

to:

    train_csv = "splits/train_split.csv"


3. DICOM file not found

Make sure the paths inside your CSV are correct.

If using relative paths, they should be relative to the project folder.

Example:

    fd_path,qd_path
    data/mayo/FD/L001/slice001.dcm,data/mayo/QD/L001/slice001.dcm

If using absolute paths, make sure they exist.


4. CUDA out of memory

Reduce the batch size in config.py:

    batch_size = 2

or:

    batch_size = 1

You can also disable visualization during training:

    save_visual_examples = False


5. Metrics are different from the paper

By default, evaluate.py computes metrics in normalized space.

If you use:

    python evaluate.py --compute-in-hu

the values will be in HU space and will not match the normalized-space values.


6. Prediction figures look too bright or too dark

The visualization uses DICOM window center and window width when available. If the DICOM headers contain unusual window values, you may need to modify the visualization window in:

    visualization/dicom_plotter.py


Notes About the Model
---------------------

- The model predicts residual noise, not the clean image directly.
- The final denoised image is reconstructed by subtraction.
- Haar DWT and IDWT are fixed operations and do not add trainable parameters.
- The high-frequency branch is deeper because it models edges, textures, fine details, and noise.
- The low-frequency branch is lighter because it mainly models global anatomical structure.
- The model is designed to balance denoising accuracy, structural preservation, and computational efficiency.
