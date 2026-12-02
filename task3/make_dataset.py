
import random
import pandas as pd

random.seed(7)

aspects = [
    "the delivery", "the packaging", "the customer support", "the mobile app", "the checkout process",
    "the product quality", "the battery life", "the refund process", "the website", "the price",
    "the installation", "the sound quality", "the screen", "the return policy", "the sizing",
    "the warranty service", "the order tracking", "the build quality", "the setup guide", "the staff",
]
openers = ["", "", "honestly ", "overall ", "to be fair ", "i think ", "for me ", "personally "]
pos_ops = [
    "was excellent", "was really good", "exceeded my expectations", "was great and fast",
    "was impressive", "worked perfectly", "was better than I expected", "was smooth and easy",
    "was fantastic", "is very good value", "was not bad at all", "could not have been better",
    "was surprisingly pleasant", "left me very happy", "was quick and helpful",
]
neg_ops = [
    "was terrible", "was really disappointing", "was awful and slow", "did not work at all",
    "was worse than I expected", "was confusing and frustrating", "was not good at all",
    "is not worth the money", "was a complete waste", "left me very angry",
    "was rude and unhelpful", "broke after two days", "was not as described", "never arrived on time",
    "could have been much better",
]
neu_ops = [
    "was okay", "was average", "was fine I guess", "was as described", "was neither good nor bad",
    "was acceptable", "was what I expected", "was normal", "did the job", "was so-so",
    "arrived on the expected date", "was about the same as the older version",
    "was standard", "had a few good and a few bad points", "was just alright",
]
# Closing phrases are SHARED across classes so they carry no label information.
extras = ["", "", "", " this time", " as always", " for the price", " after a week of use",
          " compared to last time", " on my second order", " in my opinion", " , to be honest"]

def make(label, ops, n, contrast_ops=None, p_contrast=0.0):
    """Contrast sentences ('A was <other-class opinion> but B <label opinion>') are labelled by the
    LAST clause. They contain words of the opposite class, which a bag-of-words model finds hard."""
    out = set()
    while len(out) < n:
        a, b = random.sample(aspects, 2); o = random.choice(openers)
        if contrast_ops and random.random() < p_contrast:
            text = f"{o}{a} {random.choice(contrast_ops)} but {b} {random.choice(ops)}"
        else:
            text = f"{o}{a} {random.choice(ops)}{random.choice(extras)}"
        text = text.strip().replace(" ", " ")
        text = text[0].upper() + text[1:]
        if random.random() < 0.5:
            text += "."
        out.add(text)
    return [(t, label) for t in out]

rows = make("positive", pos_ops, 140, contrast_ops=neg_ops, p_contrast=0.35) \
     + make("negative", neg_ops, 140, contrast_ops=pos_ops, p_contrast=0.35) \
     + make("neutral", neu_ops, 140, contrast_ops=neu_ops, p_contrast=0.2)
random.shuffle(rows)
df = pd.DataFrame(rows, columns=["text", "label"]).drop_duplicates("text")
df.to_csv("feedback.csv", index=False)
print(df.label.value_counts().to_string(), "\ntotal:", len(df))
print(df.head(5).to_string())