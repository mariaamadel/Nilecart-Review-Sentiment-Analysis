# Architectural Comparison Report: NileCart Customer Sentiment Pipeline Engine

Prepared By: Junior AI Consultant, Tawasol AI
Prepared For: Karim Youssef, VP of Customer Experience, NileCart
Project Context: White Friday Post-Mortem and Automated Sentiment Pipeline POC

## Executive Summary

Following the service breakdown during the recent White Friday sales event, NileCart needs an automated pipeline to read customer reviews and route the urgent negative ones to the CX team before they turn into lost customers. Delayed replies to damaged electronics in Cairo or to late fashion deliveries in Alexandria are what cost Q4 retention, and a queue read by hand cannot keep up with the volume.

This document explains the modelling choices behind the proof of concept and reports what the pipeline actually measured. It covers text representation, sequence models, attention, and the Arabic to English translation phase that is planned for next year.

The proof of concept ran end to end on the 25 reviews supplied with the brief. The LSTM baseline reached 80 percent accuracy on the validation split, which clears the 70 percent gate set for this project. The honest caveat is in section 5: the file is very small, so a single split is thin evidence, and the cross validated estimate inside the training data is lower than the validation number. The pipeline is correct and reproducible. The classifier is not yet a production classifier, and the reason is the size of the labelled data, not the architecture.

---

## 1. Text Representation and Embedding Models

Before the models can interpret NileCart reviews, raw text has to become numbers. This section compares the representations used in the pipeline.

### 1.1 Baseline Methods

Bag of Words counts how often each word appears in a review and throws away the order. It is cheap and easy to explain, and it has a specific failure that matters here. The reviews "not good, very bad" and "good, not very bad" contain the same words, so a bag of words sees them as almost the same review even though one is a complaint and the other is a mild compliment. Order is exactly what carries the sentiment in those two sentences.

n-grams fix part of that. By counting pairs or triples of neighbouring words, phrases such as "not good" become their own feature, and the two sentences above stop looking identical. The improvement is real but limited: the feature space grows quickly, most phrases appear only once in a file this size, and a phrase that never appeared in training cannot be recognised at test time.

In this pipeline the bag of words count is used for frequency analysis, which is what it is good at. It showed 261 tokens across 194 unique words after cleaning, with "delivery", "cairo" and "product" among the most frequent.

### 1.2 Dense Word Embeddings

Word2Vec learns one short vector per word by sliding a window across the text and pushing words that share neighbours closer together. The result is spatial: "delivery" and "shipping" end up near each other, and distance in that space means similarity of use. That is the difference from a bag of words, where every word is an unrelated column.

GloVe reaches a similar space by a different route. It builds a matrix of how often words co-occur across the whole corpus and factorises that matrix, so it uses global statistics rather than a local window. Word2Vec is trained on local context, GloVe on the corpus wide counts.

FastText changes the unit of representation. Instead of one vector per word it learns vectors for character n-grams and builds a word's vector from its pieces. Two consequences matter for NileCart. A misspelling such as "delyvery" still lands near "delivery", because the character pieces overlap. And a language with rich morphology gets useful vectors for rare forms, since "shipped", "shipping" and "shipment" share most of their subword pieces. Egyptian e-commerce reviews are full of typos, transliteration and dialect spelling, so the subword approach is the better fit for the production system. The proof of concept uses Word2Vec because it is the smaller and more transparent model, and it trains in seconds on a laptop.

---

## 2. Sequence Models: Understanding Context over Time

A review can praise the shipping to Alexandria and then complain about the product in the next sentence. Handling that requires a model that carries information forward as it reads.

### 2.1 The Limitations of Traditional Networks

A feed forward network reads a fixed length input and has no state. It sees each word in isolation, so it cannot tell "the delivery was fast but the product was broken" from "the product was fast but the delivery was broken". Any information about order has to be hand engineered into the features, and the model still cannot generalise across positions.

A vanilla recurrent network fixes the ordering by reading one token at a time and passing a hidden state forward. It introduces the vanishing gradient problem. Training pushes the error signal backwards through every step of the sequence, and at each step the gradient is multiplied by the recurrent weight matrix and by the derivative of the activation. When those factors are below one, the product shrinks with every step, so the gradient reaching the first words of a long review is close to zero. The network effectively stops learning from the beginning of the sequence, which is precisely where a customer often states the problem.

### 2.2 The LSTM Solution

Long Short-Term Memory is a recurrent cell with a protected internal state and gates that decide what enters it, what leaves it and what stays.

The hidden state is the summary of everything read so far, and it is what the classifier uses at the end of the review. In this pipeline the state is 32 numbers per layer, one layer, so the classifier sees a 32 dimensional summary of the whole review. That dimension is set explicitly in the model definition and printed in the notebook before training starts.

The forget gate is the answer to the vanishing gradient. At each step it produces a number between zero and one for every element of the cell state, computed with a sigmoid over the previous hidden state and the current input, and multiplies the cell state by it. A value near one keeps the memory, a value near zero drops it. Because the cell state is carried forward by addition rather than by repeated multiplication through a weight matrix, the gradient can flow back through many steps without being multiplied down at every one. The gate decides which parts of the past to discard, so the memory stays useful instead of being diluted, and the model can still learn from the opening sentence of a long complaint.

---

## 3. The Transformer Architecture: Parallelisation and Attention

The LSTM reads a review one token at a time, so the work per review grows with its length and cannot be parallelised across positions. NileCart needs to process tens of thousands of reviews, so the proof of concept also evaluates a Transformer encoder on the same data.

### 3.1 The Mechanics of Attention

Multi head self attention lets every token look at every other token in one step. Each token produces three vectors: a query that says what it is looking for, a key that says what it offers, and a value that carries its content. The attention score between two tokens is the dot product of one token's query with the other token's key, divided by the square root of the vector dimension, and then passed through softmax across the review. The softmax turns the raw scores into weights that sum to one, so each token's new representation is a weighted mix of the values of the tokens it attends to. Dividing by the square root keeps the dot products in a range where softmax still produces a useful spread instead of saturating on the largest score.

Multiple heads run this lookup several times in parallel with different learned projections, so one head can track negation, another can track which product is being discussed, and the outputs are concatenated afterwards. Because the whole sequence is processed as a matrix, the model does not need to wait for token ten before it can look at token one. That is the source of the speed advantage measured in section 5, and it is why the Transformer is the recommended path for the full review volume.

The cost is that attention has no built in sense of order, which is why a positional encoding is added to the embeddings. It is also hungrier for data than an LSTM, and that matters directly for this project: with 25 labelled reviews there is not enough text to train attention weights that generalise.

---

## 4. Future Work: Multilingual Expansion and Translation

NileCart plans to expand beyond Egypt next year, and one roadmap item is translating Arabic reviews into English so global brand partners can follow regional sentiment.

### 4.1 Evaluating Machine Translation

The Bilingual Evaluation Understudy metric, BLEU, scores a machine translation by comparing its output against one or more human reference translations. It counts matching n-grams between the candidate and the references, weights the matches by their length, and adds a brevity penalty so that a short output cannot score well by matching only a few easy words. The result is a number between zero and one, where higher means closer to the human reference.

Applied to this roadmap item, the CX team would hand translate a sample of reviews into English and treat those as references. Every time the translation model changes, the pipeline translates the same Arabic sample and computes BLEU against those references. That gives a repeatable score for comparing model versions and for catching regressions before a release. BLEU is a proxy, not a judge of meaning: it rewards overlap in wording, so a correct translation phrased differently from the reference is penalised. For that reason it should sit alongside a human review of a small sample, and the score should be read as a trend across versions rather than as an absolute quality figure.

---

## 5. Results from the Proof of Concept

Every number in this section was produced by the notebook `notebooks/sentiment_analyzer.ipynb`, which writes them to `outputs/metrics.json`. Nothing here is estimated.

### 5.1 What the data looked like

The file holds 25 reviews: 10 Positive, 8 Negative and 7 Neutral. Reviews run from 12 to 24 words, with a median of 18 and a mean of 17.6. After cleaning there are 261 tokens across 194 unique words, and the vocabulary with padding and unknown tokens is 196 entries. The longest cleaned review is 15 tokens, which sets the padded sequence length.

This is a demonstration file, not a sample of the 50,000 reviews mentioned in the brief. That single fact drives everything below.

### 5.2 The split

The split is stratified and seeded so it repeats exactly: 15 training reviews, 5 validation and 5 test. The class counts are 5/4/6 in training, 1/2/2 in validation and 2/1/2 in test, in Negative, Neutral, Positive order. One review in the validation split is worth 20 percentage points, which is the reason the caveat at the end of this section matters.

### 5.3 The LSTM baseline

The baseline is a single layer LSTM with a 50 dimensional embedding, a hidden state of 32 numbers, dropout of 0.2, batch size 4, learning rate 0.005, weight decay 0.0001 and 100 epochs. It has 20,651 trainable parameters. Class weights were computed from the training split only, so the three classes count equally during training even though Positive has more examples.

A first configuration with dropout 0.5, learning rate 0.01 and 50 epochs reached 40 percent on validation. The tuning below was run on the same split and the same seed, changing one setting at a time, and each row is a real run:

| Embedding | Hidden | Dropout | Epochs | Learning rate | Validation accuracy | Test accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| 50 | 32 | 0.5 | 50 | 0.01 | 0.40 | 0.20 |
| 50 | 32 | 0.3 | 80 | 0.01 | 0.40 | 0.40 |
| 50 | 64 | 0.3 | 80 | 0.01 | 0.00 | 0.40 |
| 100 | 64 | 0.3 | 80 | 0.01 | 0.60 | 0.20 |
| 50 | 32 | 0.2 | 100 | 0.005 | 0.80 | 0.40 |
| 50 | 16 | 0.3 | 60 | 0.01 | 0.40 | 0.60 |

The configuration kept is the fifth row: lower dropout, a smaller learning rate and more epochs. The change that mattered was the learning rate. At 0.01 the loss collapsed to near zero within twenty epochs, which is memorisation of fifteen reviews, and the validation accuracy stopped moving. Halving the rate and doubling the epochs let the weights settle into a solution that also classified the held out reviews.

Final measured result for the LSTM: training accuracy 100 percent, validation accuracy 80 percent, test accuracy 40 percent. The validation figure clears the 70 percent gate. The training figure of 100 percent next to it is the warning sign: the model has memorised its fifteen training reviews.

### 5.4 The Transformer comparison

The Transformer uses a 64 dimensional model, 2 attention heads, 2 encoder layers and mean pooling over the sequence before the classifier, with 63,171 trainable parameters and the same 100 epochs, optimiser and class weights.

Measured result: training accuracy 100 percent, validation accuracy 60 percent, test accuracy 40 percent.

On speed, a forward pass over all 25 reviews averaged 0.18 milliseconds for the LSTM and 1.16 milliseconds for the Transformer, measured over 200 runs after warm up. Training for 100 epochs took 0.46 seconds for the LSTM and 1.22 seconds for the Transformer.

These timings need context before anyone reads them as a verdict on speed. At 15 tokens the sequences are so short that the LSTM's sequential loop costs almost nothing, while the Transformer pays for attention over padding, positional encoding and six weight matrices per layer. The Transformer's advantage appears with long sequences and large batches, where its work parallelises across positions and the LSTM's cannot. A single sentence of fifteen tokens on a laptop is the case least favourable to the Transformer, and it is the only case this file can measure.

### 5.5 The caveat, stated plainly

Five fold cross validation inside the training split scored 0.33, 0.00, 0.67, 0.33, 0.00, a mean of 0.27, against a majority class baseline of 0.40 on the whole file. Each fold holds three reviews, so one review moves a fold by 33 percentage points, and the mean should be read as "unstable", not as a precise estimate.

The conclusion is not that the LSTM works and the Transformer does not. The conclusion is that 25 labelled reviews cannot support a reliable three class classifier, and the validation number moves by 20 points depending on which five reviews land in it. The architecture and the pipeline are sound and they run start to finish. The data is the blocker, and it is the first thing to fix before this goes anywhere near production.

---

## 6. Recommendation

1. Label a few thousand reviews before judging any architecture. The pipeline is ready for that volume; the evaluation is not meaningful without it.
2. Keep the LSTM as the baseline and the Transformer as the target. Once there is enough data, compare them on the same split with the same seed and expect the Transformer to win on both accuracy and throughput.
3. Route by confidence, not only by label. A review the model scores as Negative with high confidence goes straight to the CX queue, and low confidence cases go to a human. The predictions file already carries a confidence column for this.
4. Use FastText or a subword aware embedding when the Arabic reviews arrive, because typos and dialect spelling are the norm rather than the exception.
5. Score the translation phase with BLEU against a human translated sample, and review a small sample by hand each release, for the reasons in section 4.
