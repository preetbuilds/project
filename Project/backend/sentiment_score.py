# from transformers import pipeline
# import pandas as pd
# classifier = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")

# data = pd.read_csv("./outputs/raw_responses.csv")
# for text in data["response_text"]:
#     result = classifier(text)
#     print(result)


# from textblob import TextBlob
# import pandas as pd

# data = pd.read_csv("./outputs/raw_responses.csv")
# for text in data["response_text"]:
#     blob = TextBlob(text=text)
#     print(blob.sentiment.polarity)


# import spacy
# from spacytextblob.spacytextblob import SpacyTextBlob
# import pandas as pd


# nlp = spacy.load("en_core_web_sm")

# spacy_text_blob = SpacyTextBlob(nlp)
# if "spacytextblob" not in nlp.pipe_names:
#     nlp.add_pipe("spacytextblob")

# data = pd.read_csv("./outputs/raw_responses.csv")

# for text in data["response_text"]:
#     doc = nlp(text)
#     print(doc._.blob.polarity)


from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import torch.nn.functional as F
import pandas as pd

# Load model and tokenizer once


def get_polarity(text):
    """Return polarity score between -1 (negative) and +1 (positive)"""
    model_name = "cardiffnlp/twitter-roberta-base-sentiment-latest"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    inputs = tokenizer(text, return_tensors="pt", truncation=True)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = F.softmax(outputs.logits, dim=-1)
    # probs order: [negative, neutral, positive]
    polarity = (-1 * probs[0][0] + 0 * probs[0][1] + 1 * probs[0][2]).item()
    return polarity

# Load your dataset
data = pd.read_csv("./outputs/raw_responses.csv")

# Apply polarity function to each LLM response
data['polarity'] = data['response_text'].apply(get_polarity)

# Optional: save results
data.to_csv("./outputs/scored_responses.csv", index=False)

# Quick check
print(data[[ 'polarity']])




