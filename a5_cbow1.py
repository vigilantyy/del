# a) Data preparation
import re
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, GlobalAveragePooling1D, Dense

# Load corpus from the given txt file
file_path = "ASS 5 CBOW alice_in_wonderland TEXT FILE 2.txt"
with open(file_path, "r", encoding="utf-8") as f:
    data = f.read()

print("Loaded text:\n", data)

# Split into sentences (or keep as a single block if there's only one period)
sentences = [s for s in data.split(".") if s.strip()]
print(f"\nNum sentences: {len(sentences)}")

def clean_text(s: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", " ", s)
    # Remove single-letter tokens (keeps digits)
    s = re.sub(r"(?:^| )\w(?: |$)", " ", s).strip()
    return s.lower()

clean_sent = [clean_text(s) for s in sentences if s.strip()]
print("Cleaned sample:", clean_sent[0][:120], "...")

# Tokenize
tokenizer = Tokenizer()
tokenizer.fit_on_texts(clean_sent)
sequences = tokenizer.texts_to_sequences(clean_sent)

word_to_index = tokenizer.word_index
index_to_word = {v: k for k, v in word_to_index.items()}
print(f"Vocab size: {len(word_to_index)} | Num sequences: {len(sequences)}")

# b) Generate training data (CBOW with window size 2 -> 4-word context)
vocab_size = len(word_to_index) + 1
emb_size = 64
context_size = 2

contexts = []
targets = []
for sequence in sequences:
    if len(sequence) < 2 * context_size + 1:
        continue
    for i in range(context_size, len(sequence) - context_size):
        target = sequence[i]
        context = [
            sequence[i - 2],
            sequence[i - 1],
            sequence[i + 1],
            sequence[i + 2],
        ]
        contexts.append(context)
        targets.append(target)

X = pad_sequences(contexts, maxlen=2 * context_size)
Y = np.array(targets)
print(f"Generated {len(contexts)} (context, target) pairs.")
print("X shape:", X.shape, "| Y shape:", Y.shape)

# c) Define and train CBOW model
model = Sequential([
    tf.keras.layers.Input(shape=(2 * context_size,), dtype="int32"),
    Embedding(input_dim=vocab_size, output_dim=emb_size),
    GlobalAveragePooling1D(),  # Safer than Lambda in Keras 3
    Dense(vocab_size, activation="softmax"),
])
model.summary()

model.compile(
    loss="sparse_categorical_crossentropy",
    optimizer="adam",
    metrics=["accuracy"],
)
history = model.fit(X, Y, epochs=50, batch_size=16, verbose=1)

# Plot training loss and accuracy
plt.figure(figsize=(6, 4))
plt.plot(history.history["loss"], label="loss")
plt.plot(history.history["accuracy"], label="accuracy")
plt.xlabel("Epoch")
plt.title("Training metrics")
plt.legend()
plt.show()

# d) Output: predict target word from 4 context words
def predict_target(context_words, topk=5):
    idxs = [word_to_index.get(w.lower(), 0) for w in context_words]
    x = pad_sequences([idxs], maxlen=2 * context_size)
    probs = model.predict(x, verbose=0)[0].copy()
    probs[0] = 0.0  # ignore padding index
    top = probs.argsort()[-topk:][::-1]
    return [(index_to_word.get(i, "<PAD>"), round(float(probs[i]), 4)) for i in top]

# Test with contexts from the Alice in Wonderland text
test_contexts = [
    ["was", "nothing", "very", "remarkable"],   # expects: "so"
    ["hear", "the", "say", "to"],               # expects: "rabbit"
    ["ran", "across", "field", "after"],        # expects: "the"
]

for ctx in test_contexts:
    print(f"\nContext: {ctx}")
    print("Top-5 predictions:", predict_target(ctx))