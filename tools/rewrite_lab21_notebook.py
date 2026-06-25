import json
from pathlib import Path
from textwrap import dedent


NOTEBOOK = Path("notebooks/Lab21_LoRA_Finetuning_T4.ipynb")


def md(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": dedent(source).strip().splitlines(True),
    }


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": dedent(source).strip().splitlines(True),
    }


cells = [
    md(
        """
        # Lab 21 - LoRA / QLoRA Fine-tuning - Rank Experiment

        **AICB-P2T3 - Ngay 21 - Fine-tuning LLMs voi LoRA/QLoRA**

        Notebook nay duoc chuan hoa cho rubric Lab 21: train cung mot base model tren cung mot dataset voi `r=8`, `r=16`, `r=64`, sau do so sanh training time, peak VRAM, eval loss/perplexity, va trainable params.

        **Runtime bat buoc**: Google Colab/Jupyter co CUDA GPU that. Notebook se dung neu `torch.cuda.is_available() == False` de tranh sinh metric gia.
        """
    ),
    md(
        """
        ## Audit notebook goc

        Da audit `notebooks/Lab21_LoRA_Finetuning_T4.ipynb` truoc khi sua. Notebook goc co san GPU check, install cells, dataset loader, auto-detect cot (`instruction_vi`, `input_vi`, `output_vi`), token p95 analysis, Unsloth loader, LoRA wrapper, TRL/Transformers monkey-patch, va `safe_evaluate()` fallback manual batch=1.

        Phien ban nay giu cac helper do nhung lam chat hon: clean/dedup dataset, mac dinh model theo prompt (`unsloth/Llama-3.2-3B-Instruct-bnb-4bit`), train ca 3 rank qua mot `train_one_rank()`, save adapter ngay sau train, eval base model, tach artifacts vao `adapters/` va `results/`, save `loss_curve.png`, va tao `REPORT.md` tu metric that.
        """
    ),
    md("## 0. Setup & Environment Check"),
    code(
        """
        # Verify GPU is available before installing anything.
        !nvidia-smi
        """
    ),
    code(
        """
        import os
        import gc
        import json
        import math
        import random
        import time
        from pathlib import Path
        from textwrap import dedent

        import torch

        assert torch.cuda.is_available(), "GPU runtime can duoc bat. Colab: Runtime > Change runtime type > GPU."

        GPU_NAME = torch.cuda.get_device_name(0)
        GPU_VRAM_GB = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"GPU: {GPU_NAME}")
        print(f"VRAM: {GPU_VRAM_GB:.1f} GB")
        print(f"CUDA: {torch.version.cuda}")
        print(f"PyTorch: {torch.__version__}")

        if GPU_VRAM_GB < 14:
            raise RuntimeError("Lab nay can toi thieu GPU khoang 16GB VRAM (T4 hoac tuong duong).")
        elif GPU_VRAM_GB > 20:
            print("Note: GPU >20GB. Ban co the tang model qua bien LAB21_MODEL_NAME neu muon, nhung phai giu cung model cho ca 3 rank.")
        """
    ),
    code(
        """
        %%capture
        # Install dependencies pinned by the lab notes.
        # TRL >= 0.12, < 0.16 keeps SFTTrainer compatible with the monkey-patch below.
        !pip install -q --upgrade pip
        !pip install -q "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
        !pip install -q --upgrade "transformers>=4.46" peft accelerate bitsandbytes datasets matplotlib seaborn pandas safetensors
        !pip install -q --no-deps "trl>=0.12,<0.16"
        """
    ),
    code(
        """
        # Secure Hugging Face login.
        # Do NOT paste tokens into this notebook. In Colab, add a secret named HF_TOKEN,
        # or set os.environ["HF_TOKEN"] before running this cell.
        from huggingface_hub import login

        hf_token = os.environ.get("HF_TOKEN")
        try:
            from google.colab import userdata
            hf_token = hf_token or userdata.get("HF_TOKEN")
        except Exception:
            pass

        if hf_token:
            login(token=hf_token, add_to_git_credential=False)
            print("Hugging Face login OK via HF_TOKEN secret/env.")
        else:
            print("No HF_TOKEN secret found. If the model is gated, run: from huggingface_hub import login; login()")
        """
    ),
    code(
        """
        # Student/submission config. Edit these two fields before final submission.
        STUDENT_NAME = "<Ho ten>"
        STUDENT_ID = "<MSSV>"
        SUBMISSION_OPTION = "A"  # A lightweight ZIP, B HF Hub, C code-only
        HF_HUB_LINK = ""         # Fill only for Option B

        SEED = 42
        random.seed(SEED)
        torch.manual_seed(SEED)

        DATASET_NAME = "5CD-AI/Vietnamese-alpaca-gpt4-gg-translated"
        N_SAMPLES = 300  # rubric: 100-500 examples

        # Default requested by the prompt. Override only if GPU/OOM requires it.
        MODEL_NAME = os.environ.get("LAB21_MODEL_NAME", "unsloth/Llama-3.2-3B-Instruct-bnb-4bit")
        MAX_SEQ_CAP = int(os.environ.get("LAB21_MAX_SEQ_CAP", "1024"))

        # Effective batch size = batch size x grad accumulation = 8.
        PER_DEVICE_TRAIN_BATCH_SIZE = int(os.environ.get("LAB21_TRAIN_BS", "1"))
        GRADIENT_ACCUMULATION_STEPS = 8 // PER_DEVICE_TRAIN_BATCH_SIZE
        assert PER_DEVICE_TRAIN_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS == 8

        GPU_COST_USD_PER_HOUR = float(os.environ.get("LAB21_GPU_COST_PER_HOUR", "0.35"))

        root_name = f"lab21_{STUDENT_ID}" if not STUDENT_ID.startswith("<") else "lab21_SUBMISSION"
        OUTPUT_DIR = Path(os.environ.get("LAB21_OUTPUT_DIR", f"/content/{root_name}" if Path("/content").exists() else root_name))
        ADAPTER_DIR = OUTPUT_DIR / "adapters"
        RESULTS_DIR = OUTPUT_DIR / "results"
        ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)

        print(f"Model key: {MODEL_NAME}")
        print(f"Output dir: {OUTPUT_DIR.resolve()}")
        print(f"Effective batch size: {PER_DEVICE_TRAIN_BATCH_SIZE} x {GRADIENT_ACCUMULATION_STEPS} = 8")
        """
    ),
    md(
        """
        ## 1. Dataset Preparation

        Yeu cau: 100-500 samples Alpaca format, clean/dedup, output >=10 tokens, token length p95, split 90/10 seed 42.
        """
    ),
    code(
        """
        from datasets import Dataset, load_dataset

        raw_all = load_dataset(DATASET_NAME, split="train")
        raw_all = raw_all.shuffle(seed=SEED)
        print(f"Loaded raw dataset: {len(raw_all):,} rows")
        print(f"Columns: {raw_all.column_names}")
        print(raw_all[0])
        """
    ),
    code(
        """
        cols = raw_all.column_names

        def pick_col(candidates, required=True):
            col = next((c for c in candidates if c in cols), None)
            if required and col is None:
                raise KeyError(f"Khong tim thay cot nao trong {candidates}. Columns={cols}")
            return col

        INSTRUCTION_COL = pick_col(["instruction", "instruction_vi", "prompt", "question"])
        INPUT_COL = pick_col(["input", "input_vi", "context"], required=False)
        OUTPUT_COL = pick_col(["output", "output_vi", "response", "answer"])
        print(f"Using columns: instruction={INSTRUCTION_COL}, input={INPUT_COL}, output={OUTPUT_COL}")

        ALPACA_TEMPLATE = \"\"\"### Instruction:\\n{instruction}\\n\\n### Input:\\n{input}\\n\\n### Response:\\n{output}\"\"\"
        ALPACA_TEMPLATE_NO_INPUT = \"\"\"### Instruction:\\n{instruction}\\n\\n### Response:\\n{output}\"\"\"
        ALPACA_TEMPLATE_INFER = \"\"\"### Instruction:\\n{instruction}\\n\\n### Response:\\n\"\"\"

        BAD_PLACEHOLDERS = {"", "...", "n/a", "na", "none", "null", "<instruction>", "<output>"}

        def as_text(value):
            if value is None:
                return ""
            return str(value).strip()

        def to_alpaca_record(example):
            instruction = as_text(example.get(INSTRUCTION_COL))
            input_text = as_text(example.get(INPUT_COL)) if INPUT_COL else ""
            output = as_text(example.get(OUTPUT_COL))

            if instruction.lower() in BAD_PLACEHOLDERS or output.lower() in BAD_PLACEHOLDERS:
                return None
            if len(output.split()) < 10:
                return None

            text = (ALPACA_TEMPLATE.format(instruction=instruction, input=input_text, output=output)
                    if input_text else
                    ALPACA_TEMPLATE_NO_INPUT.format(instruction=instruction, output=output))
            return {"instruction": instruction, "input": input_text, "output": output, "text": text}

        records = []
        seen = set()
        for example in raw_all:
            rec = to_alpaca_record(example)
            if rec is None:
                continue
            key = (rec["instruction"].lower(), rec["input"].lower(), rec["output"].lower())
            if key in seen:
                continue
            seen.add(key)
            records.append(rec)
            if len(records) >= N_SAMPLES:
                break

        assert 100 <= len(records) <= 500, f"Need 100-500 clean records, got {len(records)}"
        ds = Dataset.from_list(records)
        print(f"Clean Alpaca dataset: {len(ds)} samples")
        print(ds[0]["text"][:800])
        """
    ),
    code(
        """
        import numpy as np
        import matplotlib.pyplot as plt
        from transformers import AutoTokenizer

        base_tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        if base_tokenizer.pad_token is None:
            base_tokenizer.pad_token = base_tokenizer.eos_token

        lengths = [len(base_tokenizer.encode(row["text"])) for row in ds]
        p50 = int(np.percentile(lengths, 50))
        p95 = int(np.percentile(lengths, 95))
        p99 = int(np.percentile(lengths, 99))
        rounded_p95 = 1 << (max(p95, 256) - 1).bit_length()
        MAX_SEQ_LENGTH = min(MAX_SEQ_CAP, rounded_p95)

        print("Token length distribution:")
        print(f"  min={min(lengths)}, max={max(lengths)}, p50={p50}, p95={p95}, p99={p99}")
        print(f"  rounded_p95={rounded_p95}, selected max_seq_length={MAX_SEQ_LENGTH}")
        if MAX_SEQ_LENGTH < rounded_p95:
            print(f"WARNING: max_seq_length capped at {MAX_SEQ_CAP}. Raise LAB21_MAX_SEQ_CAP and rerun if VRAM allows.")

        plt.figure(figsize=(8, 3.5))
        plt.hist(lengths, bins=40, color="#0E2A52", edgecolor="white")
        plt.axvline(p95, color="#C8102E", linestyle="--", label=f"p95 = {p95}")
        plt.axvline(MAX_SEQ_LENGTH, color="green", linestyle="--", label=f"chosen = {MAX_SEQ_LENGTH}")
        plt.xlabel("Tokens")
        plt.ylabel("Count")
        plt.title("Token length distribution")
        plt.legend()
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / "token_length_histogram.png", dpi=180)
        plt.show()
        """
    ),
    code(
        """
        split = ds.train_test_split(test_size=0.1, seed=SEED)
        train_ds = split["train"]
        eval_ds = split["test"]

        DATASET_META = {
            "dataset_name": DATASET_NAME,
            "n_samples": len(ds),
            "train_samples": len(train_ds),
            "eval_samples": len(eval_ds),
            "instruction_col": INSTRUCTION_COL,
            "input_col": INPUT_COL,
            "output_col": OUTPUT_COL,
            "token_min": int(min(lengths)),
            "token_max": int(max(lengths)),
            "token_p50": p50,
            "token_p95": p95,
            "token_p99": p99,
            "max_seq_length": int(MAX_SEQ_LENGTH),
            "rounded_p95": int(rounded_p95),
            "seed": SEED,
        }
        (RESULTS_DIR / "dataset_meta.json").write_text(json.dumps(DATASET_META, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Train: {len(train_ds)} | Eval: {len(eval_ds)}")
        """
    ),
    md(
        """
        ## 2. Model Loading + LoRA Config

        Baseline lab spec: `target_modules=["q_proj", "v_proj"]`, `lora_dropout=0`, `use_gradient_checkpointing="unsloth"`. Chi thay `rank` va `alpha` giua cac run.
        """
    ),
    code(
        """
        from unsloth import FastLanguageModel

        TARGET_MODULES = ["q_proj", "v_proj"]

        def cleanup_cuda():
            gc.collect()
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass

        def load_base_model():
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=MODEL_NAME,
                max_seq_length=MAX_SEQ_LENGTH,
                dtype=None,
                load_in_4bit=True,
            )
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            return model, tokenizer

        def wrap_with_lora(model, rank, alpha, target_modules=TARGET_MODULES):
            return FastLanguageModel.get_peft_model(
                model,
                r=rank,
                lora_alpha=alpha,
                target_modules=target_modules,
                lora_dropout=0,
                bias="none",
                use_gradient_checkpointing="unsloth",
                random_state=SEED,
            )

        def count_trainable_params(model):
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            total = sum(p.numel() for p in model.parameters())
            return int(trainable), int(total)
        """
    ),
    md(
        """
        ## 3. TRL Trainer Helpers

        `safe_evaluate()` dung `trainer.evaluate()` truoc, neu gap OOM/callback bug thi fallback manual eval batch=1.
        """
    ),
    code(
        """
        from trl import SFTTrainer
        from transformers import TrainingArguments, Trainer
        import inspect
        import pandas as pd
        import trl
        import transformers

        print(f"trl: {trl.__version__} | transformers: {transformers.__version__}")

        try:
            import unsloth.models._utils as _u_utils
            _underlying_init = getattr(_u_utils, "_original_trainer_init", Trainer.__init__)
            if not getattr(_underlying_init, "_aliased", False):
                def _aliased_trainer_init(self, *args, **kwargs):
                    if "tokenizer" in kwargs and "processing_class" not in kwargs:
                        kwargs["processing_class"] = kwargs.pop("tokenizer")
                    return _underlying_init(self, *args, **kwargs)
                _aliased_trainer_init._aliased = True
                _u_utils._original_trainer_init = _aliased_trainer_init
                print("Patched unsloth original trainer init")
        except Exception as exc:
            print(f"Unsloth trainer patch skipped: {exc}")

        if "tokenizer" not in inspect.signature(Trainer.__init__).parameters:
            _orig_trainer_init = Trainer.__init__
            if not getattr(_orig_trainer_init, "_aliased", False):
                def _trainer_init_alias(self, *args, **kwargs):
                    if "tokenizer" in kwargs and "processing_class" not in kwargs:
                        kwargs["processing_class"] = kwargs.pop("tokenizer")
                    return _orig_trainer_init(self, *args, **kwargs)
                _trainer_init_alias._aliased = True
                Trainer.__init__ = _trainer_init_alias
                print("Patched transformers Trainer.__init__")

        try:
            from trl import SFTConfig
            HAS_SFTCONFIG = True
        except ImportError:
            HAS_SFTCONFIG = False

        TA_PARAMS = inspect.signature(TrainingArguments.__init__).parameters
        EVAL_KEY = "eval_strategy" if "eval_strategy" in TA_PARAMS else "evaluation_strategy"
        SFT_PARAMS = inspect.signature(SFTTrainer.__init__).parameters
        SUPPORTS_OLD_KWARGS = "dataset_text_field" in SFT_PARAMS

        def make_trainer(model, tokenizer, train_dataset, eval_dataset, output_subdir, **overrides):
            base_kwargs = dict(
                output_dir=str(OUTPUT_DIR / output_subdir),
                per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
                per_device_eval_batch_size=1,
                eval_accumulation_steps=4,
                prediction_loss_only=True,
                gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
                warmup_ratio=0.10,
                num_train_epochs=3,
                learning_rate=2e-4,
                lr_scheduler_type="cosine",
                fp16=not torch.cuda.is_bf16_supported(),
                bf16=torch.cuda.is_bf16_supported(),
                logging_steps=5,
                save_strategy="no",
                optim="adamw_8bit",
                weight_decay=0.01,
                seed=SEED,
                report_to="none",
            )
            base_kwargs[EVAL_KEY] = "no"
            base_kwargs.update(overrides)

            if HAS_SFTCONFIG:
                sft_extra = dict(dataset_text_field="text", packing=False, max_seq_length=MAX_SEQ_LENGTH)
                sft_params = inspect.signature(SFTConfig.__init__).parameters
                sft_extra = {k: v for k, v in sft_extra.items() if k in sft_params}
                valid_base = {k: v for k, v in base_kwargs.items() if k in sft_params}
                args = SFTConfig(**valid_base, **sft_extra)
            else:
                args = TrainingArguments(**base_kwargs)

            trainer_kwargs = {"model": model, "train_dataset": train_dataset, "eval_dataset": eval_dataset, "args": args}
            if "processing_class" in SFT_PARAMS:
                trainer_kwargs["processing_class"] = tokenizer
            else:
                trainer_kwargs["tokenizer"] = tokenizer
            if SUPPORTS_OLD_KWARGS:
                trainer_kwargs.update(dict(dataset_text_field="text", max_seq_length=MAX_SEQ_LENGTH, packing=False))
            return SFTTrainer(**trainer_kwargs)

        def safe_evaluate(trainer):
            cleanup_cuda()
            try:
                from transformers.utils.notebook import NotebookProgressCallback
                trainer.remove_callback(NotebookProgressCallback)
            except Exception:
                pass

            try:
                metrics = trainer.evaluate()
                return float(metrics["eval_loss"])
            except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                print(f"trainer.evaluate() failed ({type(exc).__name__}: {exc}). Falling back to manual eval...")

            cleanup_cuda()
            model = trainer.model
            model.eval()
            eval_dl = trainer.get_eval_dataloader()
            total_loss, n_batches = 0.0, 0
            with torch.no_grad():
                for batch in eval_dl:
                    batch = {k: v.to(model.device) for k, v in batch.items() if hasattr(v, "to")}
                    out = model(**batch)
                    total_loss += float(out.loss.item())
                    n_batches += 1
                    del out, batch
                    torch.cuda.empty_cache()
            return total_loss / max(n_batches, 1)
        """
    ),
    md(
        """
        ## 4. Rank Experiment

        Train 3 adapters doc lap: `r=8 alpha=16`, `r=16 alpha=32`, `r=64 alpha=128`.
        """
    ),
    code(
        """
        RANK_GRID = [(8, 16), (16, 32), (64, 128)]

        def train_one_rank(rank, alpha):
            print(f"\\n========== Training rank r={rank}, alpha={alpha} ==========")
            cleanup_cuda()
            torch.cuda.reset_peak_memory_stats()

            model, tokenizer = load_base_model()
            model = wrap_with_lora(model, rank=rank, alpha=alpha)
            trainable_params, total_params = count_trainable_params(model)
            print(f"Trainable params: {trainable_params:,} ({100 * trainable_params / total_params:.4f}% of {total_params:,})")

            trainer = make_trainer(model, tokenizer, train_ds, eval_ds, f"trainer_r{rank}")

            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.time()
            trainer.train()
            torch.cuda.synchronize()
            train_time_sec = time.time() - t0
            peak_vram_gb = torch.cuda.max_memory_allocated() / 1e9

            adapter_path = ADAPTER_DIR / f"r{rank}"
            adapter_path.mkdir(parents=True, exist_ok=True)
            trainer.save_model(str(adapter_path))
            print(f"Saved adapter: {adapter_path}")

            eval_loss = safe_evaluate(trainer)
            perplexity = float(math.exp(eval_loss)) if math.isfinite(eval_loss) else float("nan")
            print(f"Eval loss: {eval_loss:.4f} | Perplexity: {perplexity:.2f}")

            history = []
            for row in trainer.state.log_history:
                row = dict(row)
                row["rank"] = rank
                history.append(row)
            history.append({"rank": rank, "step": trainer.state.global_step, "eval_loss": eval_loss})

            metrics = {
                "rank": rank,
                "alpha": alpha,
                "trainable_params": trainable_params,
                "total_params": total_params,
                "train_time_sec": train_time_sec,
                "train_time_min": train_time_sec / 60,
                "peak_vram_gb": peak_vram_gb,
                "eval_loss": eval_loss,
                "eval_perplexity": perplexity,
                "adapter_path": str(adapter_path),
            }

            del trainer, model, tokenizer
            cleanup_cuda()
            torch.cuda.reset_peak_memory_stats()
            return metrics, history

        rank_results = []
        loss_history_rows = []
        for rank, alpha in RANK_GRID:
            metrics, history = train_one_rank(rank, alpha)
            rank_results.append(metrics)
            loss_history_rows.extend(history)

        rank_df = pd.DataFrame(rank_results).sort_values("rank").reset_index(drop=True)
        loss_history_df = pd.DataFrame(loss_history_rows)
        loss_history_df.to_csv(RESULTS_DIR / "loss_history.csv", index=False)
        rank_df
        """
    ),
    md("## 5. Base Model Evaluation + Loss Curve"),
    code(
        """
        def evaluate_base_model():
            # Evaluate the 4-bit base model without SFTTrainer. Trainer refuses a
            # purely quantized base model because it assumes construction means
            # fine-tuning. Base perplexity only needs a no-grad forward pass.
            print("\\n========== Evaluating base model ==========")
            cleanup_cuda()
            model, tokenizer = load_base_model()
            FastLanguageModel.for_inference(model)
            model.eval()

            losses = []
            with torch.no_grad():
                for row in eval_ds:
                    encoded = tokenizer(
                        row["text"],
                        return_tensors="pt",
                        truncation=True,
                        max_length=MAX_SEQ_LENGTH,
                    )
                    encoded = {k: v.to(model.device) for k, v in encoded.items()}
                    labels = encoded["input_ids"].clone()
                    out = model(**encoded, labels=labels)
                    losses.append(float(out.loss.item()))
                    del encoded, labels, out
                    torch.cuda.empty_cache()

            eval_loss = sum(losses) / max(len(losses), 1)
            perplexity = float(math.exp(eval_loss)) if math.isfinite(eval_loss) else float("nan")
            del model, tokenizer
            cleanup_cuda()
            return eval_loss, perplexity

        base_eval_loss, base_perplexity = evaluate_base_model()
        base_row = {
            "rank": "Base",
            "alpha": "-",
            "trainable_params": "-",
            "total_params": "-",
            "train_time_sec": "-",
            "train_time_min": "-",
            "peak_vram_gb": "-",
            "eval_loss": base_eval_loss,
            "eval_perplexity": base_perplexity,
            "adapter_path": "-",
        }

        summary_df = pd.concat([rank_df, pd.DataFrame([base_row])], ignore_index=True)
        summary_df.to_csv(RESULTS_DIR / "rank_experiment_summary.csv", index=False)
        print(summary_df.to_string(index=False))
        """
    ),
    code(
        """
        plt.figure(figsize=(9, 4.5))
        plotted = False
        for rank in [8, 16, 64]:
            subset = loss_history_df[(loss_history_df["rank"] == rank) & (loss_history_df.get("loss", pd.Series(dtype=float)).notna())]
            if not subset.empty:
                plt.plot(subset["step"], subset["loss"], label=f"train r={rank}")
                plotted = True

        for _, row in rank_df.iterrows():
            train_rows = loss_history_df[(loss_history_df["rank"] == row["rank"]) & (loss_history_df.get("loss", pd.Series(dtype=float)).notna())]
            if not train_rows.empty:
                plt.scatter([train_rows["step"].max()], [row["eval_loss"]], marker="x", s=80, label=f"final eval r={int(row['rank'])}")

        plt.xlabel("Step")
        plt.ylabel("Loss")
        plt.title("Loss Curve - Rank Experiment")
        plt.grid(alpha=0.3)
        if plotted:
            plt.legend()
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / "loss_curve.png", dpi=180)
        plt.show()
        print(f"Saved: {RESULTS_DIR / 'loss_curve.png'}")
        """
    ),
    md(
        """
        ## 6. Qualitative Comparison

        Dung danh sach prompt co dinh, khong cherry-pick. Sau khi xem output, dien `assessment` la `improved`, `same`, hoac `degraded` va viet nhan xet ngan gon truoc khi generate report cuoi.
        """
    ),
    code(
        """
        TEST_PROMPTS = [
            "Giải thích khái niệm machine learning cho người mới bắt đầu.",
            "Viết đoạn code Python tính số Fibonacci thứ n.",
            "Liệt kê 5 nguyên tắc thiết kế UI/UX.",
            "Tóm tắt sự khác biệt giữa LoRA và QLoRA.",
            "Phân biệt prompt engineering, RAG, và fine-tuning.",
            "Khi nào nên dùng RAG thay vì fine-tuning?",
            "Giải thích cách hoạt động của Flash Attention.",
            "List 3 câu hỏi phỏng vấn cho ML Engineer junior.",
            "Cho biết ưu điểm của Transformer so với RNN.",
            "Cách evaluate performance của một LLM fine-tuned model?",
        ]
        QUAL_N = int(os.environ.get("LAB21_QUAL_N", "5"))
        print(f"Qualitative prompts: using first {QUAL_N} / {len(TEST_PROMPTS)}")
        """
    ),
    code(
        """
        from peft import PeftModel

        def generate_response(model, tokenizer, prompt, max_new_tokens=200):
            FastLanguageModel.for_inference(model)
            text = ALPACA_TEMPLATE_INFER.format(instruction=prompt)
            inputs = tokenizer(text, return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=0.7,
                    top_p=0.9,
                    do_sample=True,
                    pad_token_id=tokenizer.eos_token_id,
                )
            full = tokenizer.decode(out[0], skip_special_tokens=True)
            return full.split("### Response:")[-1].strip()

        selected_prompts = TEST_PROMPTS[:QUAL_N]

        cleanup_cuda()
        base_gen_model, base_gen_tok = load_base_model()
        base_outputs = []
        for i, prompt in enumerate(selected_prompts, start=1):
            print(f"\\n--- Base prompt {i}: {prompt}")
            base_resp = generate_response(base_gen_model, base_gen_tok, prompt)
            base_outputs.append(base_resp)
            print("BASE:", base_resp[:500])
        del base_gen_model, base_gen_tok
        cleanup_cuda()

        ft_base_model, ft_tok = load_base_model()
        ft_model = PeftModel.from_pretrained(ft_base_model, str(ADAPTER_DIR / "r16"))

        qualitative_results = []
        for i, (prompt, base_resp) in enumerate(zip(selected_prompts, base_outputs), start=1):
            print(f"\\n--- Fine-tuned prompt {i}: {prompt}")
            ft_resp = generate_response(ft_model, ft_tok, prompt)
            qualitative_results.append({
                "prompt": prompt,
                "base": base_resp,
                "finetuned_r16": ft_resp,
                "assessment": "needs_review",
                "notes": "Replace after reading both outputs: improved | same | degraded.",
            })
            print("FT  :", ft_resp[:500])

        qual_df = pd.DataFrame(qualitative_results)
        qual_path = RESULTS_DIR / "qualitative_comparison.csv"
        qual_df.to_csv(qual_path, index=False)
        print(f"Saved: {qual_path}")

        del ft_model, ft_base_model, ft_tok
        cleanup_cuda()
        qual_df
        """
    ),
    code(
        """
        # IMPORTANT: manually review qualitative_comparison.csv, then replace assessment/notes below.
        VALID_ASSESSMENTS = {"improved", "same", "degraded"}
        manual_assessments = ["" for _ in range(len(qual_df))]
        manual_notes = ["" for _ in range(len(qual_df))]

        # Example after reviewing:
        # manual_assessments = ["improved", "same", "improved", "same", "degraded"]
        # manual_notes = [
        #     "More concise and beginner-friendly.",
        #     "Both answers are usable.",
        #     "Fine-tuned answer follows the requested list format better.",
        #     "No meaningful difference.",
        #     "Fine-tuned answer became too generic.",
        # ]

        if all(x in VALID_ASSESSMENTS for x in manual_assessments) and all(manual_notes):
            qual_df["assessment"] = manual_assessments
            qual_df["notes"] = manual_notes
            qual_df.to_csv(RESULTS_DIR / "qualitative_comparison.csv", index=False)
            print("Qualitative labels saved.")
        else:
            print("Qualitative labels still need human review before final REPORT.md.")
        qual_df
        """
    ),
    md(
        """
        ## 7. Optional Bonus - Push r16 Adapter to Hugging Face Hub

        Dung cell nay neu lam Option B (+5). Can Hugging Face token co quyen Write, da login bang `HF_TOKEN` o phan setup.
        """
    ),
    code(
        """
        PUSH_TO_HUB = True
        HUB_REPO_ID = "duckkk123/lab21-llama32-3b-r16"

        if PUSH_TO_HUB:
            assert HUB_REPO_ID and not HUB_REPO_ID.startswith("your-username/"), "Set HUB_REPO_ID first."
            r16_path = ADAPTER_DIR / "r16"
            assert (r16_path / "adapter_config.json").exists(), f"Missing adapter_config.json in {r16_path}"
            assert any(r16_path.glob("adapter_model.*")), f"Missing adapter weights in {r16_path}"

            from huggingface_hub import HfApi
            api = HfApi()
            api.create_repo(repo_id=HUB_REPO_ID, repo_type="model", exist_ok=True)
            api.upload_folder(
                repo_id=HUB_REPO_ID,
                repo_type="model",
                folder_path=str(r16_path),
                path_in_repo=".",
            )
            HF_HUB_LINK = f"https://huggingface.co/{HUB_REPO_ID}"
            links_path = OUTPUT_DIR / "LINKS.md"
            links_path.write_text(f"# Links\\n- Hugging Face adapter: {HF_HUB_LINK}\\n", encoding="utf-8")
            print(f"Pushed r16 adapter: {HF_HUB_LINK}")
            print(f"Saved: {links_path}")
        else:
            print("PUSH_TO_HUB=False. Set True after editing HUB_REPO_ID to claim Option B bonus.")
        """
    ),
    md(
        """
        ## 8. Generate REPORT.md

        Cell nay chi nen chay sau khi co metric that trong CSV va da review qualitative labels.
        """
    ),
    code(
        '''
        def fmt_num(value, digits=4):
            try:
                if value == "-" or pd.isna(value):
                    return "-"
                return f"{float(value):.{digits}f}"
            except Exception:
                return str(value)

        def fmt_int(value):
            try:
                if value == "-" or pd.isna(value):
                    return "-"
                return f"{int(float(value)):,}"
            except Exception:
                return str(value)

        def md_escape(text):
            return str(text).replace("|", "\\\\|").replace("\\n", "<br>")

        summary_for_report = pd.read_csv(RESULTS_DIR / "rank_experiment_summary.csv")
        qual_for_report = pd.read_csv(RESULTS_DIR / "qualitative_comparison.csv")
        meta = json.loads((RESULTS_DIR / "dataset_meta.json").read_text(encoding="utf-8"))

        if (qual_for_report["assessment"] == "needs_review").any():
            print("WARNING: qualitative_comparison.csv still has assessment=needs_review. Review and rerun this cell before submission.")

        rank_only = summary_for_report[summary_for_report["rank"].astype(str) != "Base"].copy()
        rank_only["eval_perplexity_num"] = pd.to_numeric(rank_only["eval_perplexity"], errors="coerce")
        rank_only["train_time_min_num"] = pd.to_numeric(rank_only["train_time_min"], errors="coerce")
        best_ppl_rank = int(rank_only.loc[rank_only["eval_perplexity_num"].idxmin(), "rank"])
        fastest_rank = int(rank_only.loc[rank_only["train_time_min_num"].idxmin(), "rank"])
        rank_only["roi_score"] = rank_only["eval_perplexity_num"] * (
            rank_only["train_time_min_num"] / rank_only["train_time_min_num"].min()
        )
        best_roi_rank = int(rank_only.loc[rank_only["roi_score"].idxmin(), "rank"])

        total_train_minutes = float(rank_only["train_time_min_num"].sum())
        total_cost = total_train_minutes / 60 * GPU_COST_USD_PER_HOUR

        rank_table_lines = [
            "| Rank | Trainable Params | Train Time | Peak VRAM | Eval Loss | Perplexity |",
            "|------|------------------|------------|-----------|-----------|------------|",
        ]
        for _, row in summary_for_report.iterrows():
            rank = str(row["rank"])
            train_time = "-" if rank == "Base" else f"{float(row['train_time_min']):.1f} min"
            vram = "-" if rank == "Base" else f"{float(row['peak_vram_gb']):.2f} GB"
            rank_table_lines.append(
                f"| {rank} | {fmt_int(row['trainable_params'])} | {train_time} | {vram} | "
                f"{fmt_num(row['eval_loss'])} | {fmt_num(row['eval_perplexity'], 2)} |"
            )
        rank_table = "\\n".join(rank_table_lines)

        qual_lines = [
            "| # | Prompt | Base | Fine-tuned r=16 | Nhận xét |",
            "|---|--------|------|----------------|----------|",
        ]
        for i, row in qual_for_report.head(max(5, QUAL_N)).iterrows():
            note = f"{row.get('assessment', '')}: {row.get('notes', '')}"
            qual_lines.append(
                f"| {i+1} | {md_escape(row['prompt'])} | {md_escape(str(row['base'])[:500])} | "
                f"{md_escape(str(row['finetuned_r16'])[:500])} | {md_escape(note)} |"
            )
        qual_table = "\\n".join(qual_lines)

        r8_ppl = float(rank_only.loc[rank_only["rank"].astype(str) == "8", "eval_perplexity_num"].iloc[0])
        r16_ppl = float(rank_only.loc[rank_only["rank"].astype(str) == "16", "eval_perplexity_num"].iloc[0])
        r64_ppl = float(rank_only.loc[rank_only["rank"].astype(str) == "64", "eval_perplexity_num"].iloc[0])
        delta_8_16 = r8_ppl - r16_ppl
        delta_16_64 = r16_ppl - r64_ppl
        if delta_16_64 <= 0:
            diminishing_sentence = "Diminishing returns xuất hiện rõ ở r=64: tăng rank không làm perplexity giảm so với r=16."
        elif delta_16_64 < max(delta_8_16, 1e-9) * 0.5:
            diminishing_sentence = "Diminishing returns bắt đầu sau r=16: r=64 vẫn cải thiện nhưng mức giảm perplexity nhỏ hơn nhiều so với bước r=8 lên r=16."
        else:
            diminishing_sentence = "Trong run này chưa thấy diminishing returns mạnh; r=64 vẫn đem lại cải thiện đáng kể, đổi lại chi phí train/VRAM cao hơn."

        report = f"""# Lab 21 - Evaluation Report
        **Học viên**: {STUDENT_NAME} - {STUDENT_ID}   **Ngày nộp**: {time.strftime('%Y-%m-%d')}   **Option**: {SUBMISSION_OPTION}

        ## 1. Setup
        - Base model: `{MODEL_NAME}`
        - Dataset: `{meta['dataset_name']}`, {meta['n_samples']} samples ({meta['train_samples']} train + {meta['eval_samples']} eval)
        - max_seq_length: {meta['max_seq_length']} (p95 = {meta['token_p95']}, rounded up = {meta['rounded_p95']})
        - GPU: {GPU_NAME}, {GPU_VRAM_GB:.1f} GB VRAM
        - Training cost ước tính: ${total_cost:.2f} (~{total_train_minutes:.1f} phút @ ${GPU_COST_USD_PER_HOUR}/hr)
        - HF Hub link (nếu Option B): {HF_HUB_LINK or 'N/A'}

        ## 2. Rank Experiment Results
        {rank_table}

        ## 3. Loss Curve Analysis
        `results/loss_curve.png` ghi lại training loss cho các rank và final eval loss marker. Nếu train loss giảm đều nhưng eval loss/perplexity không giảm tương ứng, đó là dấu hiệu adapter đang học format/style của tập train nhiều hơn là cải thiện khả năng tổng quát. Với dataset nhỏ 300 samples, overfitting là rủi ro thật, đặc biệt ở rank cao vì adapter có nhiều bậc tự do hơn. Cần đọc đường r=16 và r=64 cạnh nhau: nếu r=64 train loss đẹp hơn nhưng eval không tốt hơn, rank cao đang đem lại capacity thừa.

        ## 4. Qualitative Comparison (>=5 examples)
        {qual_table}

        ## 5. Conclusion về Rank Trade-off
        Trên dataset này, rank có ROI tốt nhất theo metric tự động trong notebook là r={best_roi_rank}, trong khi rank có perplexity thấp nhất là r={best_ppl_rank} và rank train nhanh nhất là r={fastest_rank}. Điều quan trọng là LoRA không cập nhật toàn bộ base weights; nó freeze ma trận gốc W0 và chỉ học low-rank update ΔW = B·A, với rank r nhỏ hơn rất nhiều so với kích thước ma trận gốc. Vì vậy tăng r làm adapter có nhiều capacity hơn, nhưng cũng tăng trainable params, VRAM và thời gian train. {diminishing_sentence} Nếu deploy production, tôi sẽ chọn r={best_roi_rank} trừ khi yêu cầu chất lượng bắt buộc phải tối ưu perplexity tuyệt đối. Với dữ liệu nhỏ và mục tiêu style/format tiếng Việt, rank vừa đủ thường đáng tin hơn rank lớn: r cao có thể học noise và không giải quyết knowledge gap, vì knowledge gap nên xử lý bằng RAG thay vì fine-tuning.

        ## 6. What I Learned
        - LoRA/QLoRA phù hợp để dạy format, giọng văn và cách trả lời nhất quán; nó không phải cách tốt để nhét kiến thức mới vào model.
        - Save adapter ngay sau training là thói quen quan trọng vì eval có thể OOM trên T4, nhưng checkpoint vẫn phải an toàn.
        - So sánh rank chỉ có ý nghĩa khi giữ nguyên base model, dataset, seed và hyperparameters; nếu thay nhiều biến cùng lúc thì bảng perplexity không còn trả lời câu hỏi về rank nữa.
        """

        report = dedent(report)
        report_path = OUTPUT_DIR / "REPORT.md"
        report_path.write_text(report, encoding="utf-8")
        print(f"Saved report: {report_path}")
        print(report[:3000])
        '''
    ),
    md(
        """
        ## 9. Submission Checklist

        Sau khi chay xong tren GPU that:

        - `REPORT.md` da co so lieu that, khong con placeholder quan trong.
        - `notebook.ipynb` da Clear All Outputs truoc khi nop.
        - `adapters/r16/adapter_model.safetensors` va `adapter_config.json` ton tai.
        - `results/rank_experiment_summary.csv` co r=8, r=16, r=64 va Base.
        - `results/qualitative_comparison.csv` co >=5 prompts va assessment da review.
        - `results/loss_curve.png` ton tai.

        Mac dinh nop Option A: ZIP thu muc `lab21_<MSSV>/`, co the chi include adapter r16 neu LMS gioi han dung luong nhung CSV phai giu du 3 rank.
        """
    ),
]


notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
        "colab": {"provenance": []},
        "accelerator": "GPU",
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}


NOTEBOOK.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"Rewrote {NOTEBOOK} with {len(cells)} cleared cells.")
