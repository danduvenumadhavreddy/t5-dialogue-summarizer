# T5 Dialogue Summarizer

A small NLP project that turns a chat conversation into a short summary. It uses a fine-tuned T5 model from Hugging Face, served through a FastAPI backend with a simple web page on top.

I built it to learn how a transformer project fits together end to end: dataset, preprocessing, fine-tuning, inference, API and frontend.

---

## What it does

Paste a conversation into the web page, click **Summarize**, and get back a few lines covering the main points. It works best on short, everyday chats like the ones in the SAMSum dataset (plans, requests, quick updates between friends or colleagues).

The model runs locally from a checkpoint you train yourself, so no external API is involved.

## How it works

```
conversation → tokenizer → T5 (encoder-decoder) → generate → decode → summary
```

| Term | What it means in this project |
|---|---|
| Seq2seq | T5 reads a sequence in (dialogue) and writes a sequence out (summary) |
| Tokenization | Text is split into subword tokens with the T5 tokenizer (SentencePiece) |
| Fine-tuning | A pretrained T5 is further trained on SAMSum dialogue/summary pairs |
| Inference | The saved model generates the summary when a request hits the API |
| Truncation | Inputs longer than the model's limit are cut to fit |

## Tech stack

| Part | Tool |
|---|---|
| Language | Python |
| Model + tokenizer | Hugging Face Transformers (`T5ForConditionalGeneration`) |
| Training / inference | PyTorch |
| Dataset | SAMSum |
| Backend | FastAPI |
| Frontend | HTML, CSS, JavaScript |

## Dataset

[SAMSum](https://huggingface.co/datasets/samsum) is a collection of messenger-style conversations, each paired with a human-written summary. The project uses three splits:

- `samsum-train`
- `samsum-validation`
- `samsum-test`

In my own run I fine-tuned on a subset of about **4,000 dialogue examples**, which kept training quick on limited hardware. The full training split is roughly 14.7k dialogues, so there is plenty of room to go bigger (see below).

## Model

- Architecture: `T5ForConditionalGeneration`
- Size: about **60.5M parameters**, small enough to run inference on a CPU
- Fine-tuned on SAMSum for dialogue summarization

**The trained model is not included in this repo** because the weights are too large for GitHub. You create your own by running the notebook, which saves the fine-tuned model and tokenizer to `saved_summary_model/`. The web app then loads from that folder.

## Project structure

```text
t5-dialogue-summarizer/
│
├── app.py                    # FastAPI app
├── index.html                # frontend
├── text_summarizer.ipynb     # data prep, fine-tuning, saving the model
│
├── samsum-train
├── samsum-validation
├── samsum-test
│
├── saved_summary_model/      # created by you when you run the notebook (not in the repo)
│
└── README.md
```

## Getting started

### 1. Clone the repo

```bash
git clone https://github.com/danduvenumadhavreddy/t5-dialogue-summarizer.git
cd t5-dialogue-summarizer
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

CPU-only PyTorch:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

If you have an NVIDIA GPU, install the CUDA build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/) instead. Training will be much faster.

Everything else:

```bash
pip install transformers fastapi "uvicorn[standard]" sentencepiece jinja2 jupyter
```

### 4. Train your own model

Open `text_summarizer.ipynb` and run it from top to bottom. At the end it saves the fine-tuned model and tokenizer into `saved_summary_model/` in the project root.

### 5. Start the app

```bash
uvicorn app:app --reload
```

Open `http://127.0.0.1:8000`, paste a conversation, and click **Summarize**.

## Training on more data

The 4,000-example subset is just what I used to keep training time reasonable. You can change the number of training examples in the notebook and use more of SAMSum if your hardware allows it. More data will usually give more consistent summaries.

Rough guide for choosing a setup:

| Setup | What to expect |
|---|---|
| CPU only | Fine for a few thousand examples, but slow. Expect long training times. |
| Free Google Colab GPU | A good option for the full training split. Download the saved model folder when it finishes. |
| Local NVIDIA GPU | Best for experimenting with learning rate, batch size and epochs. |

If you run out of memory, lower the batch size first. Training time grows roughly in proportion to the number of examples and epochs.

## Scope and notes

- My results come from a ~4,000-example fine-tune, so they fit short, casual dialogue similar to SAMSum best. Your results will depend on how much data and how many epochs you use.
- Inputs longer than the model's token limit are truncated.
- Runs locally. Deployment is not set up yet.
- Output quality has been checked by reading examples; a formal ROUGE evaluation is on the to-do list below.

## Roadmap

- [ ] Fine-tune on the full SAMSum training set
- [ ] Try different learning rates, batch sizes and epoch counts
- [ ] Evaluate with ROUGE and compare against the base pretrained T5
- [ ] Handle longer conversations better (chunking)
- [ ] Speed up CPU inference
- [ ] Deploy it so it can be tried online

## What I learned

- How a transformer project flows from raw dataset to a working app
- Tokenization, padding and truncation for seq2seq models
- Fine-tuning a pretrained T5 with Hugging Face and PyTorch
- Saving a model locally and loading it behind a FastAPI endpoint
- Connecting a backend to a plain HTML/JS frontend

---

