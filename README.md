# Sigmoid Head for Quality Estimation under Language Ambiguity

This repository provides the implementation of the method proposed in  
📄 *[Sigmoid Head for Quality Estimation under Language Ambiguity](https://arxiv.org/abs/2601.00680)*.

## Overview

Modern language models (LMs) typically consist of the **softmax output head**, which produce probability distributions over the vocabulary. However, in scenarios with **language ambiguity**, where multiple outputs are equally valid, this leads to a key limitation:

> The probability mass is distributed across multiple valid options, which can misleadingly suggest low confidence or poor output quality.

To address this issue, the paper introduces the **Sigmoid Head for Quality Estimation (QE)**:

- An additional **unembedding head** on top of a pre-trained LM  
- Uses **sigmoid activation** instead of softmax  
- Trained with **ambiguity-aware negative sampling**  
- Produces token-level **quality score**

Unlike softmax, sigmoid removes the constraint that probabilities of all tokens at an output step must sum to one. As a result, multiple tokens can simultaneously receive high probability, which better matches settings where multiple outputs are correct.


## Repository Structure

The main components of the pipeline are:

- `train_sigmoid_head.py`  
  Train the sigmoid head on top of a frozen language model.

- `inference_sigmoid_head.py`  
  Run inference using the LM augmented with the sigmoid head to produce quality scores.

- `evaluate.py`  
  Evaluate quality estimation performance using standard QE metrics.

- `run.sh`  
  Example script demonstrating the full pipeline.

## Sigmoid Head checkpoints and usages on Huggingface:
- [SigmoidHead-TowerInstruct-7B-v0.2](https://huggingface.co/tuanh23/SigmoidHead-TowerInstruct-7B-v0.2)
- [SigmoidHead-OLMo-2-0425-1B-SFT](https://huggingface.co/tuanh23/SigmoidHead-OLMo-2-0425-1B-SFT)
