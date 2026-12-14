# Real-Time Driver Drowsiness Detection (MobileNet + OpenCV)

A real-time system that watches a driver through a webcam, classifies each eye as **open** or **closed** with a fine-tuned MobileNet, and sounds an alarm when the eyes stay closed. The project also compares **optimizers** and **learning rates** for training the eye-state classifier.

**Best result:** Adam with learning rate 0.0001, **97.0% validation accuracy** and the most stable training.

![Real-time detection: closed eyes vs open eyes](images/realtime_demo.png)

---

## How it works
1. **Face and eye detection:** OpenCV Haar cascades find the face and eyes in each webcam frame.
2. **Eye-state classification:** the eye region is resized to 224 × 224 and classified as open or closed by the MobileNet model.
3. **Alarm:** if the eyes are classified as closed for more than 5 consecutive frames, the frame shows **"Sleep Alert !!"** and a beep sounds.

## Dataset
- **Source:** [MRL Eye Dataset](https://mrl.cs.vsb.cz/eyedataset) (infrared close-up eye images)
- **Used:** a subset of **4,008 images** in 2 classes: `Closed_Eyes`, `Open_Eyes`
- **Preprocessing:** grayscale → 3-channel, resized to 224 × 224, scaled to [0, 1]
- **Split:** 90% training / 10% validation

## Model
- **MobileNet** (ImageNet weights) with the classification head removed, followed by Flatten and a single-unit output
- Binary cross-entropy loss, 20 epochs per experiment

## Experiments and results
Each notebook trains the same model with one setting changed.

| Notebook | Optimizer | Learning rate | Final validation accuracy | Accuracy on full dataset* |
|---|---|---|---|---|
| `DL_RTDD_LR0.0001.ipynb` | Adam | 0.0001 | **97.0%** | **97.8%** |
| `DL_RTDD_RMSprop.ipynb` | RMSprop | 0.001 (default) | 96.5% | 95.5% |
| `DL_RTDD_NADAM.ipynb` | Nadam | 0.001 | 93.3% | 93.6% |
| `DL_RTDD_LR0.001.ipynb` | Adam | 0.001 | 91.0% | 91.6% |
| `DL_RTDD_ADAM.ipynb` | Adam | 0.001 (default) | 57.9% | 58.3% |
| `DL_RTDD_LR0.01.ipynb` | Adam | 0.01 | Diverged (49.6% after epoch 1, stopped) | n/a |

\* Evaluated on all 4,008 images (training + validation), so it is higher than a pure held-out score.

**Findings**
- A **low learning rate (0.0001)** gave the highest and most stable accuracy.
- At 0.001, Adam was unstable: two identical runs ended at 91.0% and 57.9%. RMSprop and Nadam were steadier at the same rate.
- At 0.01, training diverged.

### Optimizer comparison (learning rate 0.001)
![Training vs validation accuracy for RMSprop, Nadam and Adam](images/optimizer_comparison.png)

### Learning-rate comparison (Adam)
![Training vs validation accuracy for learning rates 0.0001 and 0.001](images/learning_rate_comparison.png)

### Note
The model's output layer has no sigmoid activation (a variable-name typo: `final_ouput`), so the network outputs raw scores while trained with binary cross-entropy. That likely contributes to the unstable runs at higher learning rates. The real-time code accounts for it by treating a score above 0 as "eyes open". Applying the sigmoid and thresholding at 0.5 is the clean fix.

## Run
Requires Python 3.9+ and a webcam. The alarm uses `winsound`, so the real-time cell runs on **Windows**.
```bash
git clone https://github.com/boopal2003/Driver-Drowsiness-detection-using-Deep-Learning.git
cd Driver-Drowsiness-detection-using-Deep-Learning
pip install -r requirements.txt jupyter
jupyter notebook DL_RTDD_LR0.0001.ipynb
```
- **Training:** download the MRL Eye Dataset, put the images in `Closed_Eyes/` and `Open_Eyes/` folders, and set `Datadirectory` in the notebook.
- **Real-time detection only:** download a trained model (`.h5`) from [Google Drive](https://drive.google.com/drive/folders/1Umijm-L6V13PSQzLcCS1zyg6rvLyfT3o?usp=sharing), set its path in the `load_model` cell, and run the cells from there. Press `q` to quit.

## Tech stack
Python · TensorFlow / Keras · MobileNet · OpenCV (Haar cascades) · NumPy · Matplotlib · Jupyter

## License
[MIT](LICENSE)
