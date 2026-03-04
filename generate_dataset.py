import pandas as pd
import numpy as np
import random

np.random.seed(42)
random.seed(42)

positive_reviews = [
    "This product is absolutely amazing and exceeded all my expectations",
    "Fantastic quality, I am very happy with this purchase",
    "Excellent service and fast delivery, highly recommend",
    "Great value for money, will definitely buy again",
    "Outstanding product, works perfectly and looks great",
    "I love this item, it is exactly what I was looking for",
    "Superb quality and arrived quickly, very satisfied",
    "Best purchase I have made in a long time, truly wonderful",
    "Incredible product, exceeded expectations in every way",
    "Very happy with this, great quality and fast shipping",
    "Perfect in every way, highly recommend to everyone",
    "Brilliant product, works flawlessly and looks stunning",
    "Wonderful experience shopping here, will come back again",
    "Top notch quality, I am thoroughly impressed",
    "Amazing value, this is the best product I have ever bought",
]

negative_reviews = [
    "This product is terrible and broke after one day of use",
    "Very disappointed with the quality, waste of money",
    "Awful experience, the item arrived damaged and unusable",
    "Worst purchase ever, does not work as described at all",
    "Horrible product, completely fell apart within a week",
    "Extremely unhappy with this purchase, do not buy",
    "Poor quality and terrible customer service experience",
    "Defective item, stopped working after just two uses",
    "Total waste of money, product is nothing like advertised",
    "Very bad quality, broke immediately upon first use",
    "Disgusting quality, I want my money back right now",
    "Terrible product, misleading description and poor build",
    "Never buying from here again, absolute rubbish product",
    "Appalling service and the product does not work at all",
    "Dreadful experience, item arrived late and was broken",
]

neutral_reviews = [
    "The product is okay, nothing special but does the job",
    "It is average, meets basic expectations nothing more",
    "Decent product for the price, could be better though",
    "Works as described, nothing outstanding about it",
    "Fairly standard product, delivery was on time",
    "It is alright, not the best but not the worst either",
    "Mediocre quality, acceptable for the price paid",
    "Reasonable product, arrived on time and works fine",
    "Not bad, not great, somewhere in the middle overall",
    "Does what it says, no surprises good or bad here",
    "Satisfactory product, met basic needs nothing more",
    "Average experience, product is functional but plain",
    "It works fine, nothing to complain about but nothing to praise",
    "Standard item, delivery was okay and product is usable",
    "Neither impressed nor disappointed, just an okay product",
]

reviews = []
sentiments = []

for _ in range(3400):
    reviews.append(random.choice(positive_reviews) + " " + random.choice(["overall", "definitely", "truly", "really", ""]))
    sentiments.append("Positive")

for _ in range(3300):
    reviews.append(random.choice(negative_reviews) + " " + random.choice(["unfortunately", "sadly", "honestly", ""]))
    sentiments.append("Negative")

for _ in range(3300):
    reviews.append(random.choice(neutral_reviews) + " " + random.choice(["I suppose", "I think", "maybe", ""]))
    sentiments.append("Neutral")

df = pd.DataFrame({
    'ReviewID': range(1, len(reviews)+1),
    'Review': reviews,
    'Sentiment': sentiments
})

df = df.sample(frac=1, random_state=42).reset_index(drop=True)
df.to_csv('sentiment_dataset.csv', index=False)
print(f"Dataset created! Shape: {df.shape}")
print(f"Sentiment distribution:\n{df['Sentiment'].value_counts()}")
