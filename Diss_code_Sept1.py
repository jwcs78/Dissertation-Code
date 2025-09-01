###### IMPORT LIBRARIES & DATA ######

# Import libraries
import pandas as pd
import re
from scipy.stats import shapiro, mannwhitneyu
from nltk.sentiment.vader import SentimentIntensityAnalyzer
analyzer = SentimentIntensityAnalyzer()
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from scipy.stats import spearmanr

# User must update the folder path here
folder_path = r"C:\UPDATE_FILE_PATH"

# Import raw tweet CSV files as Pandas dataframes
tweets_2023_raw = pd.read_csv(f"{folder_path}\2023 Consolidated CSV.csv")
tweets_2024_raw = pd.read_csv(f"{folder_path}\2024 Consolidated CSV.csv")

# Print counts of raw data pulled for each year
print(f'\nPosts in 2023 raw data: {tweets_2023_raw.shape[0]}')
print(f'Posts in 2024 raw data: {tweets_2024_raw.shape[0]}')

# Delete columns with personally identifiable information
PII_cols = ['id', 'thread_id', 'link', 'author', 'author_fullname', 'author_id','author_avatar_url', 'author_banner_url', 'retweeted_user', 'mentions']
tweets_2023 = tweets_2023_raw.drop(columns=PII_cols)
tweets_2024 = tweets_2024_raw.drop(columns=PII_cols)




###### CLEAN TWEETS ######

# Create function to preprocess text for sentiment analysis
def preprocess(text):
    text = re.sub(r'http\S+|www\.\S+', '', text) # Remove links (anything with http + non-whitespace and www. + non-whitespace)
    text = re.sub(r'@\w+', '', text) # Remove mention (@ + following word characters)
    text = re.sub(r'#', '', text) # Remove hashtag symbol only, but keep content for sentiment analysis
    text = re.sub(r'\s+', ' ', text).strip() # Replace multiple spaces with single space; remove leading and trailing spaces
    text = text.replace("â€™", "'")  # Fix apostrophe formatting
    return text

# Apply preprocess function to 2023 and 2024 datasets
tweets_2023['body'] = tweets_2023['body'].apply(preprocess)
tweets_2024['body'] = tweets_2024['body'].apply(preprocess)

# Copy datasets before removing duplicates
tweets_2023_all = tweets_2023.copy()
tweets_2024_all = tweets_2024.copy()

# Remove duplicates
tweets_2023 = tweets_2023.drop_duplicates(subset='body')
tweets_2024 = tweets_2024.drop_duplicates(subset='body')

# Create dataset of removed duplicates for counting purposes
duplicates_2023 = tweets_2023_all[~tweets_2023_all.index.isin(tweets_2023.index)]
duplicates_2024 = tweets_2024_all[~tweets_2024_all.index.isin(tweets_2024.index)]

# Print counts of duplicates removed
print(f'\nDuplicates dropped from 2023 data after preprocessing: {duplicates_2023.shape[0]}')
print(f'Duplicates dropped from 2024 data after preprocessing: {duplicates_2024.shape[0]}')




###### FILTER OUT SPOTIFY TEMPLATED TWEETS ###### 

# Define patterns that indicate the tweet is template-generated (for 2023)
patterns_2023 = [
    r'.*is my\s+\d+\s+artist of 2023.*',
    r'.*Giving thanks to.*for all the music.*',
    r'.*my 2023 on , all wrapped up.*',
    r'.*my Sound Town for 2023.*',
    r'.*Think you topped that.*',
    r'.*my top 5 artists of 2023.*topped your list.*',
    r'.*my top 5 songs of 2023.*topped your chart.*',
    r'.*my top song of 2023.*was yours.*',
    r'.*one of my top 5 artists this year.*made your list.*',
    r'.*I enjoyed every one of the\s+\d{1,3}(?:,\d{3})*\s+minutes I spent with you in 2023.*',
    r'.*this year.*I spent\s+\d{1,3}(?:,\d{3})*\s+minutes listening.*',
    r'.*my 100th song on Spotify Wrapped.*',
    r'.*my Spotify Wrapped top songs.*',
    r'.*What was in your ears this year.*',
    r'.*Countries in my Spotify wrapped top 100.*'
]

# Repeat for 2024
patterns_2024 = [
    r'.*is my\s+\d+\s+artist of 2024\.*',
    r'.*how much I listened in 2024\. My biggest day was.*',
    r'.*songs, and these topped my list.*',
    r'.*times in 2024\. Have a listen.*',
    r'.*I spent\s+\d{1,3}(?:,\d{3})*\s+minutes with.*',
    r'.*I spent\s+\d{1,3}(?:,\d{3})*\s+minutes listening to podcasts like these.*',
    r'.*How did you evolve this year.*',
    r'.*My\s+\d+\s+song of 2024, by.*',
    r'.*Out of\s+\d{1,3}(?:,\d{3})*\s+artists.*these were the ones on top.*',
    r'.*I listened for\s+\d{1,3}(?:,\d{3})*\s+minutes in 2024.*',
    r'.*played my top song\s+\d{1,3}(?:,\d{3})*\s+times in 2024.*'
]

# Combine all template patterns into a single string for each year
combined_patterns_2023 = '|'.join(patterns_2023)
combined_patterns_2024 = '|'.join(patterns_2024)

# Idenitify and remove templated posts in 2023
template_mask_2023 = tweets_2023['body'].str.contains(combined_patterns_2023, case=False, na=False)  # Identify templated posts
tweets_2023_templates = tweets_2023[template_mask_2023] # Create dataframe of templated posts
tweets_2023 = tweets_2023[~template_mask_2023]  # Remove templated posts
print(f"\nSpotify template posts removed from 2023 data: {template_mask_2023.sum()}")

# Repeat for 2024
template_mask_2024 = tweets_2024['body'].str.contains(combined_patterns_2024, case=False, na=False)
tweets_2024_templates = tweets_2024[template_mask_2024]
tweets_2024 = tweets_2024[~template_mask_2024]
print(f"Spotify template posts removed from 2024 data: {template_mask_2024.sum()}")

print(f"\nFinal count of 2023 posts for sentiment analysis: {len(tweets_2023)}")
print(f"Final count of 2024 posts for sentiment analysis: {len(tweets_2024)}\n")




##### EXPLORATORY DATA ANALYSIS - SUMMARY STATS #####

# Add column for tweet length (number of characters) to each dataset
tweets_2023['tweet_length'] = tweets_2023['body'].str.len()
tweets_2024['tweet_length'] = tweets_2024['body'].str.len()

# Print tweet length stats
print("2023:\n", tweets_2023['tweet_length'].describe().round(2), "\n")
print("2024:\n", tweets_2024['tweet_length'].describe().round(2), "\n")


# Create list of columns for engagement stat
metrics = ['like_count', 'retweet_count', 'reply_count', 'impression_count']

# Print summary stats for each metric above
for metric in metrics:
    print(f"{metric.upper()}")
    print("2023:\n", tweets_2023[metric].describe().round(2), "\n")
    print("2024:\n", tweets_2024[metric].describe().round(2), "\n")





###### BOXPLOTS - ENGAGEMENT STATS ######

# Add a year column to each dataset
tweets_2023['year'] = 2023
tweets_2024['year'] = 2024

# Combine into one dataframe
combined_engagementstats = pd.concat([
    tweets_2023[['like_count','retweet_count','reply_count','impression_count','year']],
    tweets_2024[['like_count','retweet_count','reply_count','impression_count','year']]
], ignore_index=True)

# Add 1 to all metrics to avoid zero values
combined_engagementstats['like_count_log'] = combined_engagementstats['like_count'] + 1
combined_engagementstats['retweet_count_log'] = combined_engagementstats['retweet_count'] + 1
combined_engagementstats['reply_count_log'] = combined_engagementstats['reply_count'] + 1
combined_engagementstats['impression_count_log'] = combined_engagementstats['impression_count'] + 1

# Create list of metrics + capitalized titles for plots
metrics = ["like_count", "retweet_count", "reply_count", "impression_count"]
titles = ["Likes", "Reposts", "Comments", "Views"]

# Add 1 to all metrics to avoid zero values
for metric in metrics:
    combined_engagementstats[metric + "_plus1"] = combined_engagementstats[metric] + 1

# Set plot style
sns.set(style='whitegrid')

# Plot as 2 by 2 grid
fig, axes = plt.subplots(2, 2, figsize=(14, 11))
axes = axes.flatten()
colors = ['thistle', 'lightblue']

# Create custom x-axis labels
x_labels = {2023: '2023 Posts', 2024: '2024 Posts'}

# Loop through each metric to create all 4 subplots
for i, metric in enumerate(metrics):
    ax = axes[i]
    # Create boxplot for given metric
    sns.boxplot(
        x='year',
        y=metric + "_plus1",
        data=combined_engagementstats,
        palette=colors,
        ax=ax
    )
    
    # Set y axis to log scale
    ax.set_yscale('log')
    
    # Create title and axis labels
    ax.set_title(titles[i], weight='bold', fontsize=19)
    ax.set_xlabel('Year', fontsize=16)
    ax.set_ylabel('log$_{10}$(' + titles[i] + ' + 1)', fontsize=16)
    ax.set_xticklabels([x_labels[int(label.get_text())] for label in ax.get_xticklabels()])
    ax.tick_params(axis='x', labelsize=15)  
    ax.tick_params(axis='y', labelsize=15)  
    
    # Calculate median score to add to plots
    medians = combined_engagementstats.groupby('year')[metric].median()
    
    # Add median label just above median lines
    xticks = ax.get_xticks()
    for tick, label in zip(xticks, medians):
        ax.text(
            tick, label + 1.04,
            f'Median: {label:.0f}', 
            horizontalalignment='center',
            size=15,
            color='black',
            weight='bold'
        )

# Display 4 plots
plt.tight_layout()
plt.show()





###### VADER SENTIMENT ANALYSIS - SUMMARY STATS ######

# Create empty list to score 2023 VADER scores
vader_2023 = []

# Calculate sentiment scores for each tweet in 2023
for text in tweets_2023['body']:
    vader_score = analyzer.polarity_scores(text)
    vader_2023.append(vader_score['compound'])  # Scores range from -1 to 1

# Add scores as new column
tweets_2023['VADER_score'] = vader_2023  

# Print VADER score summary stats
print("\n2023 VADER Summary Stats:\n", tweets_2023['VADER_score'].describe()) 

# Repeat for 2024
vader_2024 = []

for text in tweets_2024['body']:
    vader_score = analyzer.polarity_scores(text)
    vader_2024.append(vader_score['compound'])

tweets_2024['VADER_score'] = vader_2024

print("\n2024 VADER Summary Stats:\n", tweets_2024['VADER_score'].describe())

# Create function to classify each tweet as pos, neg, or neutral based on standard VADER thresholds
def classify_sentiment(score):
    if score >= 0.05:
        return 'Positive'
    elif score <= -0.05:
        return 'Negative'
    else:
        return 'Neutral'

# Apply function to each dataset; store resulting sentiment values in new column 'sentiment'
tweets_2023['sentiment'] = tweets_2023['VADER_score'].apply(classify_sentiment)
tweets_2024['sentiment'] = tweets_2024['VADER_score'].apply(classify_sentiment)

# Add 'year' column to each dataset, then combine datasets for plotting purposes
tweets_2023['year'] = '2023'
tweets_2024['year'] = '2024'
combined_VADER = pd.concat([tweets_2023, tweets_2024], ignore_index=True)

# Print count of tweets that are pos/neg/neu for each year
print("\nVADER Sentiment Counts by Year:")
print(combined_VADER.groupby(['year', 'sentiment']).size())





###### VADER SENTIMENT ANALYSIS - TEST FOR STATISTICAL SIGNIFICANCE ######

# Shapiro-Wilk test to check for normality of 2023 VADER scores
print("\n2023 Sentiment Normality Check - VADER:\n", shapiro(tweets_2023['VADER_score']))

# Repeat for 2024
print("\n2024 Sentiment Normality Check - VADER:\n", shapiro(tweets_2024['VADER_score']))

# Mann-Whitney U test to see if difference in VADER scores between 2023 and 2024
print("\nMann-Whitney U Test Results - VADER:")
print(mannwhitneyu(tweets_2023['VADER_score'], tweets_2024['VADER_score'], alternative='two-sided'),"\n")





###### BERT-BASED SENTIMENT ANALYSIS ######

# Set up BERT-based sentiment model
bert_model = AutoModelForSequenceClassification.from_pretrained("nlptown/bert-base-multilingual-uncased-sentiment")
bert_tokenizer = AutoTokenizer.from_pretrained("nlptown/bert-base-multilingual-uncased-sentiment")
bert_sentiment = pipeline(
    "sentiment-analysis",
    model=bert_model,
    tokenizer=bert_tokenizer,
    device=-1
)

# Create empty lists to store BERT scores and confidence scores
bert_results_2023 = []
bert_scores_2023 = []
bert_confidence_2023 = []

# Convert tweets to list for purposes for for loop
tweets_list_2023 = tweets_2023['body'].tolist()

# Run BERT model on 2023 dataset
print("Starting BERT analysis for 2023...")

for i in range(0, len(tweets_list_2023), 16):
    batch = tweets_list_2023[i:i+16] # Batch to improve speed
    bert_results_2023.extend(bert_sentiment(batch))

# Extract scores and confidence from bert_results_2023
for r in bert_results_2023:
    bert_scores_2023.append(int(r['label'].split()[0])) # Convert score to integer
    bert_confidence_2023.append(r['score']) # Confidence score

# Add BERT results for 2023 back to original dataset
tweets_2023['bert_stars'] = bert_scores_2023
tweets_2023['bert_confidence'] = bert_confidence_2023

# Print 2023 results - scores + confidence
print("\n2023 Sentiment Summary Stats (BERT Stars):", tweets_2023['bert_stars'].describe())
print("\n2023 Sentiment Summary Stats (BERT Confidence):", tweets_2023['bert_confidence'].describe())

# Repeat all BERT steps for 2024
bert_results_2024 = []
bert_scores_2024 = []
bert_confidence_2024 = []

tweets_list_2024 = tweets_2024['body'].tolist()

print("Starting BERT analysis for 2024...")

for i in range(0, len(tweets_list_2024), 16):
    batch = tweets_list_2024[i:i+16]
    bert_results_2024.extend(bert_sentiment(batch))

for r in bert_results_2024:
    bert_scores_2024.append(int(r['label'].split()[0]))
    bert_confidence_2024.append(r['score'])

tweets_2024['bert_stars'] = bert_scores_2024
tweets_2024['bert_confidence'] = bert_confidence_2024

print("\n2024 Sentiment Summary Stats (BERT Stars):", tweets_2024['bert_stars'].describe())
print("\n2024 Sentiment Summary Stats (BERT Confidence):", tweets_2024['bert_confidence'].describe())





###### BERT SENTIMENT ANALYSIS - TEST FOR STATISTICAL SIGNIFICANCE ######

# Shapiro-Wilks test to check for normality of 2023 BERT scores
print("\n2023 Sentiment Normality Check - BERT:\n", shapiro(tweets_2023['bert_stars']))

# Repeat for 2024
print("\n2024 Sentiment Normality Check - BERT:\n", shapiro(tweets_2024['bert_stars']))

# Mann-Whitney U test to compare BERT scores between 2023 and 2024
print("\nMann-Whitney U Test Results - BERT:")
print(mannwhitneyu(tweets_2023['bert_stars'], tweets_2024['bert_stars'], alternative='two-sided'))





###### VADER AND BERT PLOTS -- 2023 VS. 2024 #####

# Set style and plot size
sns.set(style='whitegrid')
fig, axes = plt.subplots(1, 2, figsize=(12, 5)) # Side by side plots

## VADER SENTIMENT ANALYSIS - BOXPLOT ##
ax1 = axes[0]

# Create boxplot
ax = sns.boxplot(
    x='year',
    y='VADER_score',
    data=combined_VADER,
    palette=['thistle', 'lightblue'],
    medianprops={'color': 'black', 'linewidth': 3},  # Add median line
    ax=ax1
)

# Calculate summary statistics for each year
VADER_summary_stats = combined_VADER.groupby('year')['VADER_score'].describe()

# Add lables for min, Q1, median, Q3, and max
xticks = ax.get_xticks()
for i, year in enumerate(VADER_summary_stats.index):
    stats = VADER_summary_stats.loc[year]
    ax.text(i, stats['min'] - 0.05, f'Min: {stats["min"]:.2f}', ha='center', weight='bold', fontsize=12)
    #ax.text(i, stats['25%'] - 0.1, f'Q1: {stats["25%"]:.2f}', ha='center', weight='bold', fontsize=12)
    ax.text(i, stats['50%'] + 0.04, f'Median & Q1: {stats["50%"]:.2f}', ha='center', weight='bold', fontsize=12)
    ax.text(i, stats['75%'] + 0.04, f'Q3: {stats["75%"]:.2f}', ha='center', weight='bold', fontsize=12)
    ax.text(i, stats['max'] + 0.02, f'Max: {stats["max"]:.2f}', ha='center', weight='bold', fontsize=12)

# Set y-axis range to match VADER score scale (-1 to 1)
ax1.set_ylim(-1, 1)

# Add axis labels
ax.set_xlabel("Year", fontsize=14)
ax.set_ylabel("VADER Score (-1 to 1)", fontsize=14)
ax.set_xticklabels(['2023 Posts', '2024 Posts'], fontsize=14)

# Add plot title
ax.set_title("Experiment 1 (VADER)", fontsize=15, fontweight='bold', y=1.05)

## BERT SENTIMENT ANALYSIS - BARPLOT ##
ax2 = axes[1]

# Combine datasets for plotting purposes
combined_BERT = pd.concat([tweets_2023, tweets_2024], ignore_index=True)

# Calculate proportion of tweets across BERT scores for each year
BERT_proportions = combined_BERT.groupby(['year', 'bert_stars']).size().reset_index(name='count') # Count number of posts with each score per year
total_per_year = BERT_proportions.groupby('year')['count'].transform('sum') # Calc total tweets per year
BERT_proportions['percentage'] = (BERT_proportions['count'] / total_per_year) * 100 # Calc percentage

# Ensure years are treated as integers
BERT_proportions['year'] = BERT_proportions['year'].astype(int)

# Create barplot
ax = sns.barplot(
    x='bert_stars',
    y='percentage',
    hue='year',
    data=BERT_proportions,
    palette=['thistle', 'lightblue'],
    width=0.7,
    ax = ax2
)

# Add axis labels
ax.set_xlabel("BERT Stars (1 to 5)", fontsize=14)
ax.set_ylabel("Percentage of Posts", fontsize=14)
ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
ax2.set_ylim(0, 55)

# Add labels to bars
for container in ax.containers:
    ax.bar_label(container, fmt='%.1f%%', padding=3, fontsize=12, weight='bold')

# Add legend stating "2023" and "2024"
handles, _ = ax.get_legend_handles_labels()
ax.legend(handles=handles, labels=["2023", "2024"])

# Add plot title
ax.set_title("Experiment 2 (BERT)", fontsize=15, fontweight='bold', y=1.05)

# Display side-by-side plots
plt.show()





###### CREATE NEW DATASETS OF AI-RELATED POSTS ######

# Create list of ways to say AI --> AI, A.I, or artificial intelligence
AI_phrases = [
    r'.*\bAI\b.*',
    r'.*\bA\.I\.\b.*',
    r'.*\bartificial intelligence.*'
]

# Combine patterns into single string
AI_strings = '|'.join(AI_phrases)

#  Create AI_mentioned column in tweets_2023
tweets_2023['AI_mentioned'] = tweets_2023['body'].str.contains(AI_strings, case=False, na=False)

# Repeat for 2024
tweets_2024['AI_mentioned'] = tweets_2024['body'].str.contains(AI_strings, case=False, na=False)

# Create 2 additional datasets for 2024 to compare AI posts vs. non-AI posts
AI_mask_2024 = tweets_2024['body'].str.contains(AI_strings, case=False, na=False)
tweets_2024_AI = tweets_2024[AI_mask_2024] # AI posts
tweets_2024_non_AI = tweets_2024[~AI_mask_2024] # non-AI posts





###### CALC % OF AI POSTS IN 2024 ######

# Combine both years into one new dataframe for AI analyses
combined_AI = pd.concat([tweets_2023, tweets_2024], ignore_index=True)

# Create new dataset of 2023 and 2024 AI-related posts
combined_AI_mentions = combined_AI[combined_AI['AI_mentioned'] == True]

# Count number of AI posts per year
ai_year_counts = combined_AI_mentions['year'].value_counts().reset_index()
ai_year_counts.columns = ['year', 'count']

# Calc what % of 2024 posts mentioned AI
percentAI_2024 = (tweets_2024['AI_mentioned'].sum()/len(tweets_2024))*100
print(f"Count of AI posts in 2024: {tweets_2024['AI_mentioned'].sum()}")
print(f"Percentage of AI posts in 2024: {percentAI_2024:.2f}%")

# Calc what % of negative 2024 posts mentioned AI -- for VADER
num_negative_vader = tweets_2024['sentiment'].isin({"Negative"}).sum()
num_negative_vader_AI = tweets_2024_AI['sentiment'].isin({"Negative"}).sum()
print(f"Proportion of negative posts by BERT (1-2 stars) in AI posts (2024): {num_negative_vader_AI / num_negative_vader * 100}")

# Calc what % of negative 2024 posts mentioned AI -- for BERT (neg = 1 or 2 stars)
num_negative_bert = tweets_2024['bert_stars'].isin([1, 2]).sum() 
num_negative_bert_AI = tweets_2024_AI['bert_stars'].isin([1, 2]).sum()
print(f"Proportion of negative posts by BERT (1-2 stars) in AI posts (2024): {num_negative_bert_AI / num_negative_bert * 100}")

# Print count of tweets that are pos/neg/neu AI vs. non-AI posts
print("\nVADER Sentiment Counts by AI vs. non-AI:")
print(combined_AI.groupby(['AI_mentioned', 'sentiment']).size())





###### SENTIMENT ANALYSIS FOR 2024 AI VS. NON-AI POSTS ######

# Compare VADER summary stats of 2024 AI vs. non-AI posts
print("\n2024 VADER Summary Stats - AI Posts only:\n", tweets_2024_AI['VADER_score'].describe())
print("\n2024 VADER Summary Stats - Non-AI Posts only:\n", tweets_2024_non_AI['VADER_score'].describe())

# Shapiro-Wilk test to check for normality
print("\n2024 VADER Normality Check - AI Posts only:", shapiro(tweets_2024_AI['VADER_score']))
print("\n2024 VADER Normality Check - Non-AI Posts only:", shapiro(tweets_2024_non_AI['VADER_score']))

# Mann-Whitney U test to compare VADER scores between 2024 AI vs. non-AI posts
print("\nMann-Whitney U Test Results for VADER - 2024 AI vs. Non-AI:")
print(mannwhitneyu(tweets_2024_AI['VADER_score'], tweets_2024_non_AI['VADER_score'], alternative='two-sided'))

# Repeat for BERT scores
print("\n2024 BERT Summary Stats - AI Posts only:", tweets_2024_AI['bert_stars'].describe())
print("\n2024 BERT Summary Stats - Non-AI Posts only:", tweets_2024_non_AI['bert_stars'].describe())

print("\n2024 BERT Normality Check - AI Posts only:", shapiro(tweets_2024_AI['bert_stars']))
print("\n2024 BERT Normality Check - Non-AI Posts only:", shapiro(tweets_2024_non_AI['bert_stars']))

print("\nMann-Whitney U Test Results for BERT - 2024 AI vs. Non-AI:")
print(mannwhitneyu(tweets_2024_AI['bert_stars'], tweets_2024_non_AI['bert_stars'], alternative='two-sided'))





###### VADER AND BERT PLOTS -- 2024 AI VS. NON AI #####

# Set style and plot size
sns.set(style='whitegrid')
fig, axes = plt.subplots(1, 2, figsize=(12, 5)) # Side by side plots


## VADER SENTIMENT ANALYSIS - BOXPLOT ##
ax1 = axes[0]

# Create boxplot
order=[True, False] # Put in logical Yes/No order
ax = sns.boxplot(
    x='AI_mentioned',
    y='VADER_score',
    data=combined_AI,
    palette=['thistle', 'lightblue'],
    order=order,
    medianprops={'color': 'black', 'linewidth': 3},  # Add median line
    ax=ax1
)

# Calculate VADER summary statistics for AI vs. non-AI posts
VADER_summary_stats_AI = tweets_2024.groupby('AI_mentioned')['VADER_score'].describe()

# Add min, Q1, median, Q3, and max labels to plot
xticks = ax.get_xticks()
for i, value in enumerate(order):
    stats = VADER_summary_stats_AI.loc[value]  # Match Yes/No order
    ax.text(i, stats['min'] - 0.05, f'Min: {stats["min"]:.2f}', ha='center', weight='bold', fontsize=12)
    ax.text(i, stats['25%'] - 0.1, f'Q1: {stats["25%"]:.2f}', ha='center', weight='bold', fontsize=12)
    ax.text(i, stats['50%'] + 0.04, f'Median: {stats["50%"]:.2f}', ha='center', weight='bold', fontsize=12)
    ax.text(i, stats['75%'] + 0.07, f'Q3: {stats["75%"]:.2f}', ha='center', weight='bold', fontsize=12)
    ax.text(i, stats['max'] + 0.02, f'Max: {stats["max"]:.2f}', ha='center', weight='bold', fontsize=12)

# Set y-axis range to match VADER score scale (-1 to 1)
ax1.set_ylim(-1, 1)

# Add axis labels
ax.set_xlabel("AI Mentioned in Post", fontsize=14)
ax.set_ylabel("VADER Score (-1 to 1)", fontsize=14)
ax.set_xticklabels(["2024 AI Posts", "2024 Non-AI Posts"], fontsize=14)

# Set plot title
ax.set_title("Experiment 3 (VADER)", fontsize=15, fontweight='bold', y=1.05)

## BERT SENTIMENT ANALYSIS - BARPLOT ##
ax2 = axes[1]

# Combine datasets for plotting purposes
combined_BERT_AI = pd.concat([tweets_2023, tweets_2024], ignore_index=True)

# Calculate proportion of tweets across BERT scores for each year
BERT_proportions_AI = combined_BERT_AI.groupby(['AI_mentioned', 'bert_stars']).size().reset_index(name='count') # Count number of posts with each score per year
total_per_year_AI = BERT_proportions_AI.groupby('AI_mentioned')['count'].transform('sum') # Calc total tweets per year
BERT_proportions_AI['percentage'] = (BERT_proportions_AI['count'] / total_per_year_AI) * 100 # Calc percentage

# Ensure years are treated as integers
BERT_proportions_AI['AI_mentioned'] = BERT_proportions_AI['AI_mentioned'].astype(int)

# Create barplot
ax = sns.barplot(
    x='bert_stars',
    y='percentage',
    hue='AI_mentioned',
    data=BERT_proportions_AI,
    palette=['thistle', 'lightblue'],
    width=0.7,
    ax = ax2,
    hue_order=[True, False]
)

# Add axis labels
ax.set_xlabel("BERT Stars (1 to 5)", fontsize=14)
ax.set_ylabel("Percentage of Posts", fontsize=14)
ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
ax2.set_ylim(0, 69)

# Add labels to bars
for container in ax.containers:
    ax.bar_label(container, fmt='%.1f%%', padding=3, fontsize=12, weight='bold')
    
# Add legend with specific labels
handles, _ = ax.get_legend_handles_labels()
ax.legend(handles=handles, labels=["2024 AI Posts", "2024 Non-AI Posts"])

# Add plot title
ax.set_title("Experiment 4 (BERT)", fontsize=15, fontweight='bold', y=1.05)

# Show side-by-side plots
plt.show()





##### VIEW MOST NEGATIVE 2024 TWEETS ABOUT AI #####

# Sort by and view most negative 2024 tweets about AI
most_neg_vader_2024 = tweets_2024_AI.sort_values(by='VADER_score') # Sort by most negative VADER score
print(most_neg_vader_2024[['body', 'VADER_score']].head(15)) # View 15 most negative

# Repeat for BERT
most_neg_bert_2024 = tweets_2024_AI.sort_values(by='bert_stars') # Sort by most negative BERT score
print(most_neg_bert_2024[['body', 'bert_stars']].head(15)) # View 15 most negative





##### CORRELATION BETWEEN BERT AND VADER SCORES #####
# Caclulate Spearman correlation
spearman_corr, spearman_pvalue = spearmanr(combined_BERT['VADER_score'], combined_BERT['bert_stars'])
print(f"Spearman correlation: {spearman_corr:.3f} (p={spearman_pvalue:.3f})")

# Create boxplot of VADER vs. BERT scores
# Set plot size
plt.figure(figsize=(6,5))

# Create boxplot
ax = sns.boxplot(
    x='bert_stars', 
    y='VADER_score', 
    data=combined_BERT,
    color='lightblue'
)

# Calculate median score to add labels to each box
medians_corr = combined_BERT.groupby('bert_stars')['VADER_score'].median()

# Add median labels just above median lines
for xtick, bert_star in enumerate(sorted(combined_BERT['bert_stars'].unique())):
    median_val = medians_corr[bert_star]
    ax.text(
        xtick, median_val + 0.02,  # Put label just above median line
        f'{median_val:.2f}', 
        horizontalalignment='center',
        size=10,
        color='black',
        weight='semibold'
    )

# Add axis labels
plt.xlabel('BERT Number of Stars (1-5)')
plt.ylabel('VADER Sentiment Score (-1 to 1)')

# Display plot
plt.show()


