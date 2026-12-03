# AI Playground

A hands-on course in how AI works: 52 short lectures, each built around an interactive lab, from basic machine learning up to CNNs and sequence models. Every lab runs entirely in the browser: no server, no install.

**Live site:** https://ai-playground.melattar.com

## What's here

| Path | What it is |
| --- | --- |
| `index.html` | Course home: how the course works and the full syllabus |
| `notes/` | Lecture notes: one overview per module (`notes/moduleN/index.html`) and one lecture per lab, with lab screenshots in `notes/img/` |
| `playground.html` | The whole playground in one self-contained file (all modules, sidebar navigation) |
| `module0/` … `module5/` | The labs as separate pages, one folder per module, each with its own overview `index.html` |
| `source/` | The shared lab engine and the Python scripts that generate the pages |
| `source/site/` | The course site generator: lecture text in `content/mN.py`, `build_site.py`, `notes.css`, and the screenshot scripts |

## Modules

- **Module 0 – Foundations** (8 labs): vectors, distance, loss, gradient descent, cross-validation, bias and variance, metrics, feature scaling
- **Module 1 – Classic supervised learning** (11 labs): linear and polynomial regression, logistic regression, k-NN, naive Bayes, trees, forests, boosting, SVMs, ridge and lasso
- **Module 2 – Unsupervised learning** (8 labs): k-means, hierarchical, DBSCAN, GMM, PCA, t-SNE, isolation forest, Apriori
- **Module 3 – Neural networks** (7 labs): perceptron, activations, MLP, backpropagation, optimisers, deep networks, regularisation
- **Module 4 – Convolutional networks and computer vision** (10 labs): pixels, convolution, pooling, CNNs, ResNet, transfer learning, detection, segmentation, saliency, adversarial examples
- **Module 5 – Text and sequence models** (8 labs): bag of words and TF-IDF, BPE tokenisation, n-grams, word embeddings, RNN, LSTM/GRU, encoder–decoder, hidden Markov models

## Running locally

Open `index.html` in any modern browser. That's it. For the labs on their own, open `playground.html`, which works offline as a single file.

## Updating the lecture notes

Edit the text in `source/site/content/mN.py`, then run `python3 source/site/build_site.py` from the repository root. It rebuilds `index.html` and `notes/`, and adds the "Notes" button to any lab page that lacks it (safe to run again after regenerating labs). To refresh screenshots, serve the folder on port 8765 and run `node source/site/shoot.js RAW_DIR`, then `python3 source/site/shrink.py RAW_DIR notes/img`.

## Hosting

Served with GitHub Pages from the `main` branch root. `CNAME` points the site at `ai-playground.melattar.com`, and `.nojekyll` serves the files as they are.

The scripts in `source/` were written for the original authoring workspace and use its absolute paths; adjust them before regenerating pages.
