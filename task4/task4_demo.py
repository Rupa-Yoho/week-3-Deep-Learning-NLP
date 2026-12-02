"""Task 4a - DistilBERT tokenizer output + sentiment-analysis and NER pipelines.

Needs internet access to download models from the Hugging Face Hub (run locally or on Colab).
Run: python task4_demo.py
"""
from transformers import AutoTokenizer, pipeline

tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
sentences = ["The delivery was terrible but the support was great.",
             "Unbelievably smooth checkout!"]
for s in sentences:
    enc = tok(s)
    print("\nSentence :", s)
    print("Tokens :", tok.convert_ids_to_tokens(enc["input_ids"]))
    print("Input ids :", enc["input_ids"])
    print("Attention mask :", enc["attention_mask"])

# batch with padding shows what the attention mask is for
batch = tok(sentences, padding=True)
print("\nPadded batch attention masks:", batch["attention_mask"])

test3 = ["I love this phone, the battery lasts for days.",
         "The courier from DHL damaged my package in Chennai.",
         "Customer service was rude and never solved my problem."]

print("\n--- sentiment-analysis pipeline ---")
sent = pipeline("sentiment-analysis") # default: distilbert-base-uncased-finetuned-sst-2-english
for t, r in zip(test3, sent(test3)):
    print(f"{r['label']:8s} {r['score']:.3f} {t}")

print("\n--- ner pipeline ---")
ner = pipeline("ner", aggregation_strategy="simple")
ner_texts = ["Tim Cook announced new Apple products in California.",
             "My order from Amazon never reached Chennai.",
             "Sundar Pichai said Google will open an office in Bangalore."]
for t in ner_texts:
    print(t)
    for e in ner(t):
        print(f" {e['entity_group']:5s} {e['word']:15s} {e['score']:.3f}")