import re
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

# ==========================================
# PART 1: N-Gram Sequences (PDF Concept 2)
# Accepts a sentence and generates 1-gram to 4-gram sequences
# ==========================================
sentence = input("Enter a sentence: ").strip()
if not sentence:
    sentence = (
        "deep learning and agentic ai build autonomous intelligent agents"
    )

tokens = re.findall(r"\b\w+\b", sentence.lower())


def get_ngrams(token_list: list[str], n: int) -> list[tuple[str, ...]]:
    return [tuple(token_list[i : i + n]) for i in range(len(token_list) - n + 1)]


print("\n--- N-Gram Language Model Sequences ---")
print("Unigram (1-gram)  :", get_ngrams(tokens, 1))
print("Bigram (2-gram)   :", get_ngrams(tokens, 2))
print("Trigram (3-gram)  :", get_ngrams(tokens, 3))
print("Four-gram (4-gram):", get_ngrams(tokens, 4))

# ==========================================
# PART 2: CBOW & Skip-gram Models (Word2Vec)
# ==========================================
vocab = sorted(set(tokens))
word2idx = {w: i for i, w in enumerate(vocab)}
vocab_size = len(vocab)
embed_dim = 16


class CBOWModel(nn.Module):
    """Continuous Bag of Words: predicts target word from context words."""

    def __init__(self, vocab_size: int, embed_dim: int):
        super().__init__()
        self.embeddings = nn.Embedding(vocab_size, embed_dim)
        self.linear = nn.Linear(embed_dim, vocab_size)

    def forward(self, context_idxs):
        emb = self.embeddings(context_idxs).mean(dim=1)
        return self.linear(emb)


class SkipGramModel(nn.Module):
    """Skip-gram: predicts surrounding context words from a center word."""

    def __init__(self, vocab_size: int, embed_dim: int):
        super().__init__()
        self.embeddings = nn.Embedding(vocab_size, embed_dim)
        self.linear = nn.Linear(embed_dim, vocab_size)

    def forward(self, target_idx):
        emb = self.embeddings(target_idx)
        return self.linear(emb)


print("\n--- Neural Word Embedding Models ---")
if vocab_size >= 3:
    cbow = CBOWModel(vocab_size, embed_dim)
    skipgram = SkipGramModel(vocab_size, embed_dim)

    context_sample = torch.tensor([[word2idx[tokens[0]], word2idx[tokens[2]]]])
    target_sample = torch.tensor([word2idx[tokens[1]]])

    print("CBOW Output Logits Shape     :", cbow(context_sample).shape)
    print("Skip-gram Output Logits Shape:", skipgram(target_sample).shape)


# ==========================================
# PART 3: Recurrent Language Models (RNN, LSTM, GRU)
# ==========================================
class RecurrentLanguageModel(nn.Module):

    def __init__(
        self, vocab_size: int, embed_dim: int, hidden_dim: int, arch: str = "RNN"
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        if arch == "RNN":
            self.rnn = nn.RNN(embed_dim, hidden_dim, batch_first=True)
        elif arch == "LSTM":
            self.rnn = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        elif arch == "GRU":
            self.rnn = nn.GRU(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        out, _ = self.rnn(self.embed(x))
        return self.fc(out)


print("\n--- Recurrent Neural Language Models ---")
seq_tensor = torch.tensor([[word2idx[w] for w in tokens]])
for model_type in ["RNN", "LSTM", "GRU"]:
    rlm = RecurrentLanguageModel(
        vocab_size, embed_dim=16, hidden_dim=32, arch=model_type
    )
    output_logits = rlm(seq_tensor)
    print(f"{model_type} Output Shape :", output_logits.shape)

# ==========================================
# PART 4: Transformer Language Model (BERT)
# ==========================================
print("\n--- Transformer Language Model (BERT) ---")
bert_model_name = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(bert_model_name)
bert = AutoModel.from_pretrained(bert_model_name)

encoded_input = tokenizer(sentence, return_tensors="pt")
with torch.no_grad():
    bert_outputs = bert(**encoded_input)

print(
    "BERT Last Hidden State Shape:", bert_outputs.last_hidden_state.shape
)