# a) Data preparation
import numpy as np
import re
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Lambda, Dense

# Define corpus
data = """Deep learning (also known as deep structured learning) is part of a broader family of machine learning methods based on artificial neural networks with representation learning. Learning can be supervised, semi-supervised or unsupervised. Deep-learning architectures such as deep neural networks, deep belief networks, deep reinforcement learning, recurrent neural networks, convolutional neural networks and Transformers have been applied to fields including computer vision, speech recognition, natural language processing, machine translation, bioinformatics, drug design, medical image analysis, climate science, material inspection and board game programs, where they have produced results comparable to and in some cases surpassing human expert performance."""
print(data)

# Split paragraph into sentences for basic preprocessing
sentences = [s for s in data.split('.') if s.strip()]
print(f"Num sentences: {len(sentences)}")

# Clean sentences deterministically
def clean_text(s: str) -> str:
    s = re.sub('[^A-Za-z0-9]+', ' ', s)
    # Remove single-letter tokens (keeps digits)
    s = re.sub(r'(?:^| )\w(?: |$)', ' ', s).strip()
    return s.lower()

clean_sent = [clean_text(s) for s in sentences if s.strip()]
print(f"Total sentences: {len(sentences)} | Cleaned: {len(clean_sent)}")
print('Sample cleaned sentences:', clean_sent[:2])

# Tokenize
tokenizer = Tokenizer()
tokenizer.fit_on_texts(clean_sent)
sequences = tokenizer.texts_to_sequences(clean_sent)

# Build mappings
word_to_index = tokenizer.word_index
index_to_word = {v: k for k, v in word_to_index.items()}
print(f"Vocab size: {len(word_to_index)} | Num sequences: {len(sequences)}")
print('First sequence (indices):', sequences[0][:10])
print('First sequence (tokens):', [index_to_word[i] for i in sequences[0][:10]])
print(list(index_to_word.items())[:10])

# b) Generate training data (CBOW with window size 2 -> 4-word context)
vocab_size = len(tokenizer.word_index) + 1
emb_size = 64
context_size = 2  # words on each side of target

contexts = []
targets = []
for sequence in sequences:
    if len(sequence) < 2 * context_size + 1:
        continue
    for i in range(context_size, len(sequence) - context_size):
        target = sequence[i]
        context = [sequence[i - 2], sequence[i - 1], sequence[i + 1], sequence[i + 2]]
        contexts.append(context)
        targets.append(target)

print(f"Generated {len(contexts)} (context, target) pairs from {len(sequences)} sequences.")
print(f"Context length: {len(contexts[0]) if contexts else 0}, Vocab size: {vocab_size}")

# Convert contexts and targets to numpy arrays
X = pad_sequences(contexts, maxlen=2 * context_size)
Y = np.array(targets)
print(X.shape, Y.shape)

# c) Define and train CBOW model (Embedding -> mean -> softmax over vocab)
model = Sequential([
    tf.keras.layers.Input(shape=(2 * context_size,), dtype='int32'),
    Embedding(input_dim=vocab_size, output_dim=emb_size),
    Lambda(lambda x: tf.reduce_mean(x, axis=1)),
    Dense(vocab_size, activation='softmax')
])
model.summary()

model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

history = model.fit(X, Y, epochs=30, batch_size=32, verbose=1)

# Plot training loss and accuracy
import matplotlib.pyplot as plt
plt.figure(figsize=(6, 4))
plt.plot(history.history['loss'], label='loss')
plt.plot(history.history['accuracy'], label='accuracy')
plt.xlabel('Epoch')
plt.title('Training metrics')
plt.legend()
plt.show()

# d) Output: simple in-vocab prediction demo using contexts from training
def predict_target(context_words, topk=5):
    """Given 4 context words from the training vocab, return top-k predictions."""
    idxs = [word_to_index.get(w, 0) for w in context_words]
    x = pad_sequences([idxs], maxlen=2 * context_size)
    probs = model.predict(x, verbose=0)[0]
    # Skip index 0 (padding) if present
    probs = probs.copy()
    if probs.shape[0] > 0:
        probs[0] = 0.0
    top = probs.argsort()[-topk:][::-1]
    return [(index_to_word.get(i, "<PAD>"), float(probs[i])) for i in top]

# Choose an index in the first sequence that has 2 tokens on each side
i = 3
seq = sequences[0]
if len(seq) >= 2 * context_size + 1 and i < len(seq) - context_size:
    ctx = [seq[i - 2], seq[i - 1], seq[i + 1], seq[i + 2]]
    ctx_words = [index_to_word[j] for j in ctx]
    print("Context:", ctx_words)
    print("Top-5 predictions:", predict_target(ctx_words, topk=5))
else:
    print("Not enough tokens to form a context in the first sequence.")

# Optional: Example for arbitrary inputs
test_sentences = ["deep neural networks convolutional", "learning methods based representation"]
for sent in test_sentences:
    ctx_words = [w for w in sent.split()]
    if len(ctx_words) != 4:
        print("Needs exactly 4 words:", sent)
        continue
    print("Context:", ctx_words)
    print("Top-5:", predict_target(ctx_words))