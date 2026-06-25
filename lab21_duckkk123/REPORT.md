# Lab 21 - Evaluation Report
**Hoc vien**: Luong - duckkk123   **Ngay nop**: 2026-06-25   **Option**: C

## 1. Setup
- Base model: `unsloth/Llama-3.2-3B-Instruct-bnb-4bit`
- Dataset: `5CD-AI/Vietnamese-alpaca-gpt4-gg-translated`, 300 samples (270 train + 30 eval)
- max_seq_length: 1024 (p95 = 537, rounded up = 1024)
- GPU: Tesla T4, 15.6 GB VRAM
- Estimated training cost: $0.10 (~16.6 min @ $0.35/hr)
- HF Hub link (Option B only): N/A

## 2. Rank Experiment Results
| Rank | Trainable Params | Train Time | Peak VRAM | Eval Loss | Perplexity |
|------|------------------|------------|-----------|-----------|------------|
| 8 | 2,293,760 | 5.5 min | 6.02 GB | 1.6494 | 5.20 |
| 16 | 4,587,520 | 5.5 min | 6.85 GB | 1.6386 | 5.15 |
| 64 | 18,350,080 | 5.5 min | 7.80 GB | 1.6384 | 5.15 |
| Base | - | - | - | 2.1376 | 8.48 |

## 3. Loss Curve Analysis
`results/loss_curve.png` shows that training loss decreases for all three ranks. The higher-rank adapter often reaches lower train loss, especially r=64, which is expected because it has more trainable capacity. However, final eval loss for r=16 and r=64 is almost identical: 1.638631 vs 1.638415. The gain from r=64 is tiny compared with its 4x trainable parameters and higher peak VRAM. This suggests that the extra capacity mostly learns train-set style/patterns rather than improving generalization on the eval set. There is no severe overfitting signal where eval loss explodes, but the diminishing return after r=16 is clear.

## 4. Qualitative Comparison (>=5 examples)
| # | Prompt | Base | Fine-tuned r=16 | Comment |
|---|--------|------|----------------|---------|
| 1 | Explain machine learning for beginners. | Correct but long and academic. | Shorter and easier for beginners. | improved: better beginner tone. |
| 2 | Write Python code for Fibonacci number n. | Gives a clear Python function. | Mixes explanation and code with weak formatting. | degraded: base follows the requested code format better. |
| 3 | List 5 UI/UX design principles. | Usable list. | Also usable, but generic. | same: both are acceptable. |
| 4 | Summarize LoRA vs QLoRA. | Hallucinates LoRA as Linear Regression with Attention. | Hallucinates LoRA as Short-term Linear Attention. | degraded: fine-tuning did not fix factual knowledge. |
| 5 | Distinguish prompt engineering, RAG, and fine-tuning. | Incorrectly explains RAG as Role Allocation Game. | More relevant about RAG, though still generic. | improved: less wrong, but still needs grounding. |

## 5. Conclusion ve Rank Trade-off
On this dataset, r=16 gives the best ROI. Rank 8 is the cheapest setting and uses the least VRAM, but its perplexity is 5.20, worse than r=16. Increasing to r=16 reduces perplexity to 5.15 while keeping memory and training time reasonable on a T4. Rank 64 has 18.35M trainable parameters, about 4x r=16, and peak VRAM rises to 7.80 GB, but perplexity only changes from 5.148117 to 5.147004. That is a clear diminishing return: higher rank adds capacity but almost no measurable eval improvement. Mechanically, LoRA freezes the base weights W0 and learns only a low-rank update Delta W = B*A, where rank r is much smaller than the original matrix dimensions. Higher r increases adapter capacity, but with a small 300-sample dataset it can learn noise or format patterns instead of robust behavior. For production, I would deploy r=16 because it balances quality, VRAM, training time, and adapter size. The qualitative LoRA/QLoRA failure also confirms the golden rule: fine-tuning teaches style and format, not knowledge gaps; factual grounding should come from RAG.

## 6. What I Learned
- Higher rank is not automatically better: r=64 lowers train loss but barely improves eval perplexity over r=16.
- Both base and fine-tuned outputs can hallucinate LoRA/QLoRA facts, so RAG is still needed for knowledge-heavy answers.
- Saving adapters immediately after training matters because evaluation or generation can fail after the expensive part is already done.
