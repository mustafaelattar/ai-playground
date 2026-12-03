# AI Playground

Interactive labs that show how AI algorithms really work, from basic machine learning up to CNNs and sequence models. Every lab runs entirely in the browser: no server, no install.

**Live site:** https://ai-playground.melattar.com

## What's here

| Path | What it is |
| --- | --- |
| `index.html` | The whole playground in one self-contained file (all modules, sidebar navigation) |
| `module0/` … `module5/` | The same labs as separate pages, one folder per module, each with its own overview `index.html` |
| `source/` | The shared lab engine and the Python scripts that generate the pages |

## Modules

- **Module 0 – Foundations** (8 labs): vectors, distance, loss, gradient descent, cross-validation, bias and variance, metrics, feature scaling
- **Module 1 – Classic supervised learning** (11 labs): linear and polynomial regression, logistic regression, k-NN, naive Bayes, trees, forests, boosting, SVMs, ridge and lasso
- **Module 2 – Unsupervised learning** (8 labs): k-means, hierarchical, DBSCAN, GMM, PCA, t-SNE, isolation forest, Apriori
- **Module 3 – Neural networks** (7 labs): perceptron, activations, MLP, backpropagation, optimisers, deep networks, regularisation
- **Module 4 – Convolutional networks and computer vision** (10 labs): pixels, convolution, pooling, CNNs, ResNet, transfer learning, detection, segmentation, saliency, adversarial examples
- **Module 5 – Text and sequence models** (8 labs): bag of words and TF-IDF, BPE tokenisation, n-grams, word embeddings, RNN, LSTM/GRU, encoder–decoder, hidden Markov models

## Running locally

Open `index.html` in any modern browser. That's it.

## Hosting

Served with GitHub Pages from the `main` branch root. `CNAME` points the site at `ai-playground.melattar.com`, and `.nojekyll` serves the files as they are.

The scripts in `source/` were written for the original authoring workspace and use its absolute paths; adjust them before regenerating pages.
