"""import pandas as pd

fake = pd.read_csv("data/fake.csv")
real = pd.read_csv("data/true.csv")

print("Fake news shape:", fake.shape)
print("Real news shape:", real.shape)

print("\nFake columns:", fake.columns.tolist())
print("\nSample fake article:")

print(fake["text"].iloc[0][:300])"""

import pandas as pd

fake = pd.read_csv('data/Fake.csv')
real = pd.read_csv('data/True.csv')

# See what columns exist
print(fake.head())
print(fake.columns)

# See how many articles in each
print("Fake articles:", len(fake))
print("Real articles:", len(real))

# See what a fake article looks like
print(fake['text'][0])