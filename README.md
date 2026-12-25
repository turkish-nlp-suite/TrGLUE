<img src="https://raw.githubusercontent.com/turkish-nlp-suite/.github/main/profile/trgluelogo.png" alt="TrGLUE Turkish Natural Language Understanding Benchmark Logo" width="30%" height="30%">

# TrGLUE: The First Non-Translate Natural Language Understanding Benchmark for Turkish

**TrGLUE** is a Natural Language Understanding (NLU) benchmarking dataset for Turkish, inspired by the original GLUE benchmark. You can download all datasets from the **[TrGLUE Hugging Face repository](https://huggingface.co/datasets/turkish-nlp-suite/TrGLUE)**. For full details on the tasks, statistics, and data curation process, please visit the Hugging Face dataset card.

## Benchmarking

Benchmarking scripts can be found under `scripts/`. To run a single task, execute `run_single.sh`:

```bash
#!/bin/bash

# Pick the task accordingly; here we use CoLA as an example

python3 run_trglue.py \
  --model_name_or_path dbmdz/bert-base-turkish-cased \
  --task_name cola \
  --max_seq_length 128 \
  --output_dir berturk \
  --num_train_epochs 5 \
  --learning_rate 2e-5 \
  --per_device_train_batch_size 128 \
  --per_device_eval_batch_size 128 \
  --do_train \
  --do_eval \
  --do_predict
  ```

  
Available task names are:
- cola
- mnli
- sst2
- mrpc
- qnli
- qqp
- rte
- stsb

To run all tasks sequentially, execute run_all.sh. Benchmarking results for BERTurk and a handful of LLMs can be found in the [TrGLUE Hugging Face repo](https://huggingface.co/datasets/turkish-nlp-suite/TrGLUE) and the [research paper](https://arxiv.org/abs/2512.22100).


## Reproducing Paper Results
Below are the batch sizes and learning rates used to replicate the paper results:

```
RTE, STS-B, MRPC: batch size 16, lr 3e-5
All other datasets: batch size 128, lr 2e-5
```

We also provide `run_repro.sh` preconfigured with the parameters above—if you want to reproduce the paper results, we recommend running this script directly. All reported results are averaged over 5 different random seeds: `1, 4, 21, 40, 124`.

## Blog Posts

- **[TrGLUE, Native and No-Nonsense: A Turkish Benchmark You Can Trust (Turkish NLP Suite Blog)](https://turkish-nlp-suite.github.io/2025/12/19/trglue/)**
- **[Introducing TrGLUE on Google Developer Experts (GDE) Medium Blog](https://medium.com/p/5d37b75f91ad)**

## Publication & Citation
TrGLUE is introduced alongside [SentiTurca](https://huggingface.co/datasets/turkish-nlp-suite/SentiTurca) in our preprint: [Introducing TrGLUE and SentiTurca (arXiv:2512.22100)](https://arxiv.org/abs/2512.22100).

```
@misc{altinok2025introducingtrgluesentiturcacomprehensive,
      title={Introducing TrGLUE and SentiTurca: A Comprehensive Benchmark for Turkish General Language Understanding and Sentiment Analysis}, 
      author={Duygu Altinok},
      year={2025},
      eprint={2512.22100},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={[https://arxiv.org/abs/2512.22100](https://arxiv.org/abs/2512.22100)}, 
}
```


