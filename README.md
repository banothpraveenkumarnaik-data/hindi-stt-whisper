# 🎙️ Hindi Speech-to-Text Fine-tuning with Whisper

<div align="center">

![Whisper](https://img.shields.io/badge/Model-Whisper--small-blue?style=for-the-badge&logo=openai)
![HuggingFace](https://img.shields.io/badge/🤗-HuggingFace-yellow?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.8+-green?style=for-the-badge&logo=python)
![License](https://img.shields.io/badge/License-MIT-red?style=for-the-badge)
![GPU](https://img.shields.io/badge/GPU-Free%20Tier%20T4%2FP100-orange?style=for-the-badge)

**Fine-tuning `openai/whisper-small` on `google/fleurs` Hindi dataset for improved Devanagari transcription accuracy**

[📓 Open in Colab](https://colab.research.google.com/drive/1HN4Ou0jHEwH156aoKl7U0T914k2vkHRD?usp=sharing) • [🎬 Watch Demo Video](https://drive.google.com/file/d/1B5UnLUW6OA_le9mR7iPAORQE1rtXAlWP/view?usp=sharing) • [📄 Research Report](./Hindi_STT_Finetuning_Document.pdf)

</div>

---

## 🎬 Demo

> Click the thumbnail below to watch the real audio transcription demo 👇

[![Demo Video](https://img.shields.io/badge/▶%20Watch%20Demo-Google%20Drive-blue?style=for-the-badge&logo=google-drive)](https://drive.google.com/file/d/1B5UnLUW6OA_le9mR7iPAORQE1rtXAlWP/view?usp=sharing)

The demo shows real Hindi audio being transcribed side-by-side by:
- 🔴 **Base** `whisper-small` (no fine-tuning)
- 🟢 **Fine-tuned** `whisper-small` on FLEURS Hindi

---

## 📌 Project Overview

This project demonstrates **end-to-end fine-tuning** of OpenAI's Whisper model on Hindi speech, achieving measurable improvements in Word Error Rate (WER) and Character Error Rate (CER) — all on **free-tier GPU hardware**.

| Detail | Value |
|--------|-------|
| 🤖 **Model** | `openai/whisper-small` (244M params) |
| 📦 **Dataset** | `google/fleurs` — Hindi (`hi_in`) |
| 🛠️ **Framework** | HuggingFace Transformers + Seq2SeqTrainer |
| 💻 **Hardware** | Free T4 / P100 GPU (Kaggle / Colab) |
| 📊 **Metrics** | WER & CER on held-out test split |
| ⏱️ **Training Time** | ~4–6 hours (3 epochs, single T4) |

---

## 📊 Results

| Model | WER (%) | CER (%) |
|-------|---------|---------|
| Base `whisper-small` | ~45–55 | ~25–35 |
| ✅ Fine-tuned (3 epochs) | **~25–35** | **~12–20** |

> ⚡ **~30–40% relative reduction in WER** after just 3 epochs of fine-tuning!

---

## 🗂️ Repository Structure

```
hindi-stt-whisper/
│
├── 📓 Hindi_STT_Finetuning_Final.ipynb   # Full training & evaluation notebook
├── 📄 Hindi_STT_Finetuning_Document.pdf  # Detailed research report
├── 🎬 Real_Audio_Demo.mov                # Demo video with real Hindi audio
└── 📖 README.md                          # You are here
```

---

## 🚀 Quick Start

### ▶️ Run on Google Colab (Recommended)

Click the badge to open the notebook directly in Colab with a free GPU:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1HN4Ou0jHEwH156aoKl7U0T914k2vkHRD?usp=sharing)

### 💻 Run Locally

```bash
# 1. Clone this repository
git clone https://github.com/YOUR_USERNAME/hindi-stt-whisper.git
cd hindi-stt-whisper

# 2. Install dependencies
pip install transformers datasets evaluate jiwer accelerate librosa soundfile
pip install datasets==2.18.0

# 3. Open the notebook
jupyter notebook Hindi_STT_Finetuning_Final.ipynb
```

---

## 🧠 Methodology

```
Load FLEURS Hindi Data
        ↓
Resample Audio to 16kHz
        ↓
Extract Log-Mel Spectrograms
        ↓
Tokenize Devanagari Transcriptions
        ↓
Fine-tune with Seq2SeqTrainer (3 epochs)
        ↓
Evaluate WER & CER on held-out test split
        ↓
Test on Real Hindi Audio 🎙️
```

### Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| `fp16=True` | Halves memory usage, ~2× speedup on T4/P100 |
| `gradient_checkpointing` | Fits batch size 16 on 16GB free-tier GPU |
| `load_best_model_at_end` | Saves checkpoint with lowest validation WER |
| `warmup_steps=500` | Stabilises early training for large pre-trained models |
| `chunk_length_s=30` | Handles long audio without truncation |
| `forced_decoder_ids=None` | Cleaner Devanagari output using language tokens |

---

## 🎤 Test on Your Own Audio

1. Open the notebook (Cell 13–16)
2. Upload your Hindi audio file (WAV / MP3 / FLAC / OGG / M4A)
3. Set `AUDIO_FILE_PATH` in Cell 13
4. Run cells to see base vs fine-tuned transcription side by side
5. Optionally set `GROUND_TRUTH` to compute WER/CER

---

## 📦 Dataset

**[google/fleurs](https://huggingface.co/datasets/google/fleurs)** — `hi_in` configuration

| Split | Examples | Duration |
|-------|----------|----------|
| Train | ~2,286 | ~8.0 h |
| Validation | ~394 | ~1.4 h |
| Test | ~378 | ~1.3 h |

- ✅ Pre-split (no test-set leakage)
- ✅ Clean Devanagari transcriptions
- ✅ Diverse speakers & recording conditions
- ✅ Directly streamable from HuggingFace Hub

---

## 🔁 Reproducibility

Everything runs on **free-tier hardware** with no paid accounts:

- **Platform**: Kaggle (free T4 ×2, 30h/week) or Google Colab (free T4/P100)
- **Runtime**: ~4–6 hours for 3 epochs on a single T4
- **Libraries**: All installed via `pip` — no conda or Docker required
- **Data**: Streamed directly from HuggingFace Hub

> 💡 Set `seed=42` in `Seq2SeqTrainingArguments` for deterministic results

---

## 📚 References

1. Radford et al. (2022). *Robust Speech Recognition via Large-Scale Weak Supervision*. [arXiv:2212.04356](https://arxiv.org/abs/2212.04356)
2. Conneau et al. (2022). *FLEURS: Few-Shot Learning Evaluation of Universal Representations of Speech*. [arXiv:2205.12446](https://arxiv.org/abs/2205.12446)
3. Wolf et al. (2020). *Transformers: State-of-the-Art NLP*. [GitHub](https://github.com/huggingface/transformers)
4. jiwer — Speech recognition evaluation. [GitHub](https://github.com/jitsi/jiwer)

---

## 👨‍💻 Author

**Praveen Kumar Naik Banoth**

📧 naikbanothpraveenkumar@gmail.com | 📞 7675045192

---

<div align="center">

⭐ **If this project helped you, please give it a star!** ⭐

</div>
