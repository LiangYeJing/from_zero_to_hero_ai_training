# From Zero to One: AI Training

## 1. Why This Project?

There is one topic that is almost impossible to avoid when discussing introductory AI training projects. It is, in a way, the undisputed king of this space: **MiniMind**.

So, why move away from MiniMind and build something different?

The reason is actually quite simple. Its datasets are too good, and its training process is too smooth.

"Brother, things have been going a little too smoothly for me."

I have always believed that **data speaks for itself**.

Back in 2023, when I was moving from my freshman to sophomore year, GPT was already quite capable. During a practical training course, we were asked to build a video player. I tried repeatedly to get AI to write a simple looping playback script, but it just couldn't get it right.

At the time, Mr. Dong Pengjie from Qingruan told me something:

> Rubbish in, rubbish out.

I fed it rubbish prompts, so naturally, I got rubbish answers in return.

(Well, Mr Dong, what did you know? These days, even rubbish in has a chance of producing gold.)

Model training works in much the same way. Whatever data you feed into a model is what it gets to learn from. Problems inherent in the data do not simply disappear because the model has a more sophisticated architecture or more parameters.

**You cannot turn rubbish into gold simply by training harder!**

Therefore, I believe the first lesson in AI training should not be running a training script or blindly following someone else's configuration until the Loss starts going down.

It should be:

**Data Collection, Data Processing, and Data Analysis.**

Before starting any training process, we should first understand what our data actually looks like.

For example:

- How large is the dataset? Is its distribution balanced? Does it contain duplicates, noise, incorrect labels, or anomalous samples?
- Is a small dataset sufficient for the training objective? If not, should we consider data augmentation, synthetic data generation, or other ways of expanding it?
- What are the characteristics of the task? Do different tasks require different preprocessing strategies?
- How should dataset size, data quality, and model capacity be matched?
- Is there any data leakage between training and test sets? Does the training data genuinely represent the scenarios the model will encounter in practice?

These questions should be addressed before training begins.

In fact, **training configurations should be determined by the data, rather than copied blindly from existing projects.**

How much data do we have, and what model size is appropriate? How many epochs should we train? What learning rate should we use? How should we choose the batch size?

There should never be one universally correct answer to these questions. Nor should we automatically adopt a configuration simply because an open-source project happens to use it.

Different data, different tasks, and different models naturally call for different training strategies.

---

## 2. What Is Good? What Is Bad? How Do We Evaluate Training?

Another question that we cannot avoid is:

**How do we determine whether a training process is actually effective? What makes a model good?**

We often say that a computer starts up quickly or slowly.

But what exactly does "fast" or "slow" mean?

If one second is slow and 0.5 seconds is fast, what about 0.6 seconds?

Without a clearly defined measurement standard, these descriptions are ultimately relative.

The same applies to model training.

We often see the Loss going down and the Accuracy going up, and immediately conclude that the model is training well.

But there are several questions worth asking:

- Does a decreasing Loss necessarily indicate an improvement in model capability?
- What does it mean when Training Loss decreases while Validation Loss increases?
- If two models have different Loss values, does that necessarily mean their actual capabilities are different?
- Why might a model perform extremely well on the training set but poorly on the test set?
- Is training for one Epoch better than training for ten? How do we decide?
- How do we identify underfitting and overfitting, and find an appropriate balance between them?

A Benchmark is essentially a dataset with clearly defined tasks and evaluation criteria, used to measure a model's performance on specific capabilities.

However, we should not treat Benchmarks as the only answer.

A single metric can only describe one aspect of model capability. Different tasks require different evaluation methods, and even for the same task, multiple metrics may be necessary to understand a model's actual performance.

That is why this project will also establish an **Evaluation Pipeline**.

Rather than evaluating a model only once after training is complete, we want to continuously observe its performance throughout training, Epoch by Epoch.

This includes:

- Training Loss for every Epoch.
- Validation Loss for every Epoch.
- Task-specific metrics such as Accuracy, F1, Precision, and Recall.
- Performance comparisons between different models on the same test set.
- Convergence speed and final performance under different training configurations.
- Training time, GPU memory consumption, and computational resource costs.

We should be able to see clearly what we gain from training for one more Epoch, and what additional cost we have to pay.

Instead of blindly accepting an Epoch count that someone else has already chosen, we should understand why that number is appropriate for our own experiment.

**Training is not about making Loss go down. It is about understanding what the model has actually learned, and whether it has improved in the ways we intended.**

---

## 3. Train Is All You Need? Of Course Not.

There is another issue that I believe deserves equal attention.

In many introductory training projects, once model training is complete, the entire process is considered finished.

Train is all you need?

**Inference is lost.**

The model has been trained. Now what?

Ultimately, models are built to be used.

If we focus exclusively on Training and ignore Inference, we have only completed one part of the model lifecycle.

There are many other questions we need to consider:

- How should a model be deployed? How do we adapt it to different hardware platforms?
- How can we accelerate inference? Where are the performance bottlenecks in different model architectures?
- How can we reduce GPU memory consumption and inference latency?
- What are the differences between Batch Inference and Streaming Inference?
- How do different decoding strategies affect performance?
- Can MTP (Multi-Token Prediction) be combined with speculative decoding to further improve generation efficiency?
- How do Greedy Decoding and Sampling affect both output quality and inference performance?

These are not problems that a single training script can solve.

Moreover, Training and Inference are not completely independent stages.

Model architecture, parameter scale, and weight organization during training all influence subsequent deployment and inference. Conversely, performance bottlenecks discovered during inference may lead us to reconsider our model architecture and training strategies.

Therefore, I hope this project will evolve beyond a simple Training Framework.

It should gradually cover the complete workflow, from data preparation and model training to evaluation, deployment, and inference optimization.

**We should not only know how to train a model, but also how to make the trained model actually useful.**

---

## 4. Not Just Transformers: Different Models, Different Data, Different Problems

There is one more thing that needs to be made clear:

This project is not designed exclusively for training Transformers.

Transformers are certainly important, but the world of AI does not begin and end with Transformers.

I hope to gradually implement and explore different types of models, including but not limited to:

- **CNN:** Understanding local receptive fields, convolution, pooling, and feature extraction.
- **RNN / LSTM / GRU:** Understanding sequence modeling, temporal dependencies, gradient propagation, and gating mechanisms.
- **MLP:** Starting from the fundamentals of neural networks, including forward propagation, backpropagation, and optimization.
- **Transformer:** Understanding Self-Attention, Multi-Head Attention, positional encoding, residual connections, and the fundamental training process of modern language models.
- **Other Architectures:** Introducing different network architectures and training methods as actual tasks and research requirements emerge.

At the same time, the project will not revolve around a single dataset.

Different models should be explored with different types of data and tasks:

- Image classification, object recognition, and other computer vision tasks.
- Text classification, sequence modeling, and other NLP tasks.
- Time-series forecasting and analysis.
- Multimodal data processing and cross-modal tasks.
- Other tasks introduced according to practical requirements.

I hope to establish a relatively unified experimental framework for comparing different models, datasets, and training strategies.

Of course, this does not mean that every model must follow exactly the same training pipeline.

CNNs, LSTMs, and Transformers have their own architectural characteristics. Images, text, and time-series data also have fundamentally different properties.

What we want to unify is experiment management, data management, evaluation methodologies, and result tracking, rather than forcing every model into the same training procedure.

Only then can we begin to understand:

- How do different models compare when solving the same task?
- Why does the same model behave differently on different datasets?
- What happens when we change model capacity, training strategies, or hyperparameters while keeping the dataset fixed?

These are the kinds of questions worth answering through actual experiments.

---

## 5. One Force Can Break Ten Thousand Techniques, but Sometimes We Need Leverage

There is a saying that I quite agree with:

**One force can break ten thousand techniques.**

When we have sufficient computational resources, sufficient data, and sufficiently large models, many problems can indeed be addressed through scaling.

More data, larger models, and longer training often lead to stronger model capabilities.

But reality does not always work that way.

We cannot always assume that we will have enough data, enough GPUs, or enough computational resources. Nor can we afford to start every experiment from scratch, spending enormous amounts of time and computational cost.

Quite often, we simply do not have that much force to begin with.

That is when we need to learn how to achieve more with less.

For example:

- When data is limited, how can data augmentation, data filtering, and synthetic data generation improve data utilization?
- When computational resources are limited, how should we select an appropriate model size and training strategy?
- When model parameters are constrained, how can architectural design and parameter-efficient fine-tuning improve performance?
- When training is expensive, how can pretrained weights, transfer learning, and knowledge distillation reduce redundant computation?
- When inference resources are limited, how can quantization, caching, and speculative decoding improve inference efficiency?

These techniques are not about introducing complexity for its own sake. They are about finding better solutions under real-world constraints.

I also do not believe in innovation for the sake of innovation.

(Teacher Fei, I'm not a coward!)

If a simple method already solves the problem well, there is no reason to force a new technique into the solution just because it sounds more sophisticated.

We should first understand the problem, and then decide which method is appropriate.

When we have the resources, one force can break ten thousand techniques.

When we do not, we learn to use leverage.

And these two approaches are not mutually exclusive.

---

## 6. What Are We Actually Trying to Build?

Ultimately, this project is neither an attempt to reimplement MiniMind nor simply an effort to train a large language model from scratch.

I would rather build it into an **AI Experimentation Platform covering the entire workflow, from data and models to training, evaluation, inference, and optimization.**

Within this project:

1. **Data is the Starting Point.** Learn how to collect, clean, analyze, and construct datasets, and understand the relationship between data quality and model capability.
2. **Models Are the Foundation.** Go beyond Transformers and gradually implement CNNs, LSTMs, RNNs, MLPs, and other architectures to understand their underlying design principles.
3. **Training Is the Process.** Investigate the relationships between dataset size, model capacity, optimizers, learning rates, and training strategies.
4. **Evaluation Provides the Evidence.** Establish a complete Evaluation Pipeline and use reproducible experiments and metrics to determine what a model has actually learned.
5. **Inference Makes It Practical.** Explore model deployment, inference acceleration, decoding strategies, and resource optimization so that trained models can be put to real use.
6. **Experiments Are at the Core.** Preserve experiment configurations, training logs, evaluation results, and resource consumption records so that every experiment is explainable, comparable, and reproducible.

I hope every experiment can answer a specific question, rather than simply demonstrate that a piece of code runs successfully.

- Why does this model perform better?
- Why is this dataset more difficult to train on?
- Why does increasing the number of model parameters fail to deliver the expected improvement?
- Why does Training Loss keep decreasing while actual performance gets worse?
- Why can a smaller model sometimes achieve better results in a particular scenario?

We need to conduct experiments ourselves, observe what happens, analyze the underlying reasons, and then decide what to improve next.

**Do not settle for simply getting a model to run. More importantly, understand why it runs, and why it sometimes fails.**

That is ultimately why I want to build this project.

Going from Zero to One is not simply about training a model from scratch.

It is about building, from the ground up, the ability to understand, train, evaluate, and optimize AI models.


---

## 7. Eight chapters, not eight disconnected projects

| Chapter | Implementation |
|---|---|
| [01 Data Collection](01_data_collection/README.md) | Acquisition, inspection, cleaning, schema, persistence |
| [02 Classical Neural Networks](02_classical_neural_networks/README.md) | MLP, RNN, LSTM, GRU |
| [03 CNN](03_convolutional_neural_networks/README.md) | LeNet, SmallCNN |
| [04 Transformer](04_transformer/README.md) | BPE, Encoder, GPT, ViT, multi-source training corpus |
| [05 Evaluation](05_evaluation/README.md) | History comparison and checkpoint replay |
| [06 Reinforcement Learning](06_reinforcement_learning/README.md) | REINFORCE with verifiable reward and frozen reference |
| [07 Distillation](07_distillation/README.md) | Logit distillation, hard labels, optional MTP heads |
| [08 Inference](08_inference/README.md) | Greedy, KV cache, draft/MTP speculative decoding |

Chapter 01 data feed Chapters 02–04. Chapter 04 GPT feeds optional RL, distillation and inference; Chapter 05 reads artifacts from all training chapters. Training checkpoints are retained after every epoch. Evaluation and inference produce reports rather than new model weights.

## 8. Server setup

```bash
source .venv/bin/activate
uv pip install -r 01_data_collection/requirements.txt
for d in 01_data_collection 02_classical_neural_networks 03_convolutional_neural_networks 04_transformer; do
    uv pip install -e "./$d" --no-deps
 done
bash validate.sh
```

Install compatible torch/torchvision for the server first; do not blindly replace working CUDA builds. For a fresh CPU environment, `uv pip install -r requirements.txt` is another option. Each chapter documents its own data and commands. The archive contains source, not datasets, weights, caches or virtual environments.

Minimality and consistency: do not add an abstraction without a real need, and do not force unlike tasks into the same training objective. RL is a verifiable REINFORCE teaching baseline, MTP uses independent future-token heads, and inference is a single-request greedy reference, not a production serving engine. Full-data results and GPU performance still require server validation.
