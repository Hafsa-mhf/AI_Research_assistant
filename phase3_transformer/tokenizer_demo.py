
"""
Phase 3, step 0: see what a transformer tokenizer actually does.

No training here. The point is to understand the input format before
fine-tuning anything.

The big difference from phase 1:
  TF-IDF   -> each document becomes a vector of word counts, order destroyed
  DistilBERT -> each document becomes a sequence of token IDs, order kept
"""

from transformers import DistilBertTokenizerFast


tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

text = "Bell nonlocality and the local polytope for N=3 Wigner's friend scenarios"

print("Original text:")
print(text)
print()


tokens = tokenizer.tokenize(text)
print("Tokens:")
print(tokens)
print()


ids = tokenizer.convert_tokens_to_ids(tokens)
print("Token IDs:")
print(ids)
print()


encoded = tokenizer(
    text,
    max_length=32,
    padding="max_length",
    truncation=True,
    return_tensors="pt",
)

print("input_ids shape:", encoded["input_ids"].shape)
print("input_ids:", encoded["input_ids"][0].tolist())
print()
print("attention_mask:", encoded["attention_mask"][0].tolist())
print()


print("Decoded back:")
print(tokenizer.decode(encoded["input_ids"][0]))
print()

print("Vocabulary size:", tokenizer.vocab_size)
