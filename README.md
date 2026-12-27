# GPT-From-Scratch

A small GPT-2-style language model, written from scratch in PyTorch and trained on
[OpenWebText](https://huggingface.co/datasets/Skylion007/openwebtext). I wrote it to actually understand how
these models work, instead of just calling them.

(It used to be called TrialGPT, until I found out that's already the name of a research paper.)

## What's in it

- **The model (`model.py`):** token and position embeddings, causal self-attention with a plain lower-triangular
  mask (no flash attention on my setup), a 4x MLP, pre-LayerNorm blocks, and an output head that shares its
  weights with the token embedding. Weights start with GPT-2's initialization, with the residual projections
  scaled down by `1/sqrt(2 * n_layer)`. It generates with temperature and top-k
  sampling.
- **The data (`data/openwebtext/preprocess.py`):** pulls OpenWebText from Hugging Face, keeps 10% for validation,
  tokenizes it with GPT-2's tokenizer (tiktoken) across several processes, and writes everything out as `train.bin`
  and `val.bin`, flat arrays of uint16 tokens.
- **Training (`train.py`):** batches are read straight from the `.bin` files with `np.memmap`, so the dataset
  never has to fit in RAM. It uses fp16 autocast with gradient scaling, gradient accumulation (32 micro-batches
  per step, for a bigger effective batch), gradient clipping, AdamW and a one-cycle learning-rate schedule.
  It evaluates every 100 steps, saves a checkpoint when validation loss improves, and can resume from it later
  with the step count and best loss intact.
- **Inference (`infer.py`):** loads the checkpoint and continues a prompt.

The default config is 10 layers, 8 heads, 768-d embeddings and a 256-token context.

## Running it

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

python data/openwebtext/preprocess.py   # downloads and tokenizes OpenWebText (big download, takes a while)
python train.py                         # set init_from = 'scratch' for the first run, 'resume' after that
python infer.py                         # change the prompt at the top of the file
```

All the knobs (model size, batch size, learning rate, steps) are variables at the top of `train.py`.

## Credits

- The architecture is GPT-2's, from OpenAI.
- The data pipeline and training loop follow the structure of Andrej Karpathy's
  [nanoGPT](https://github.com/karpathy/nanoGPT).
- Data: [OpenWebText](https://huggingface.co/datasets/Skylion007/openwebtext).
- Tokenizer: GPT-2's, through [tiktoken](https://github.com/openai/tiktoken).

## License

MIT
