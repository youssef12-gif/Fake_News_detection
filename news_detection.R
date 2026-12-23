# ==========================================
# Fake News Detection Project
# ==========================================
#setwd("E:\\\\university\\\\Semesters\\\\Fifth semester\\\\Statistical inference\\\\project")
#getwd()
# 1. Load Required Libraries

library(dplyr)
library(ggplot2)
library(tm)
library(SnowballC)
library(e1071)
library(rpart)
library(randomForest)
library(caret)
library(tidytext)

# ==========================================
# 2. Load Dataset
# ==========================================

news <- read.csv("news.csv",
                 stringsAsFactors = FALSE,
                 check.names = FALSE,
                 fill = TRUE)

# Display first 6 rows
head(news)
# Display dataset dimensions
dim(news)
# Display column names
names(news)
# Display dataset structure
str(news)

# ==========================================
# 3. Data Cleaning
# ==========================================

# Only the first 4 columns are real; the other 137 are overflow garbage
news <- news[, 1:4]
colnames(news) <- c("id", "title", "text", "label")

# Check labels before filtering
table(news$label, useNA = "ifany")

# Keep only valid labels (this also removes the broken/shifted rows)
news <- news %>% filter(label %in% c("FAKE", "REAL"))

# Trim whitespace
news$title <- trimws(news$title)
news$text  <- trimws(news$text)

dim(news)

# ==========================================
# 4. Handle Missing Values and Duplicates
# ==========================================

# Missing / empty values
colSums(is.na(news))
sum(news$text == "")
sum(news$title == "")

# Remove rows with empty text or title
news <- news %>% filter(text != "", title != "")

# Duplicates
sum(duplicated(news$text))
news <- news %>% distinct(text, .keep_all = TRUE)

# Final types
news$id    <- NULL
news$label <- factor(news$label, levels = c("FAKE", "REAL"))

# Verify
dim(news)
table(news$label)
colSums(is.na(news))
str(news)

# ==========================================
# 5. Feature Engineering
# ==========================================

news <- news %>%
  mutate(
    text_length      = nchar(text),
    word_count       = lengths(strsplit(text, "\\s+")),
    title_length     = nchar(title),
    title_word_count = lengths(strsplit(title, "\\s+")),
    exclam_count     = nchar(gsub("[^!]", "", text)),
    question_count   = nchar(gsub("[^?]", "", text)),
    caps_ratio       = nchar(gsub("[^A-Z]", "", text)) / pmax(nchar(text), 1),
    title_caps_ratio = nchar(gsub("[^A-Z]", "", title)) / pmax(nchar(title), 1)
  )

# Check
summary(news[, c("text_length","word_count","title_length",
                 "exclam_count","question_count","caps_ratio","title_caps_ratio")])

# Mean of each feature by label
news %>%
  group_by(label) %>%
  summarise(across(where(is.numeric), mean))
# Remove very short texts  <-- ADD HERE
news <- news %>% filter(word_count >= 20)
rownames(news) <- NULL
dim(news)
table(news$label)
# ==========================================
# 6. Data Visualization (3 plots)
# ==========================================

# Plot 1: Histogram of word count, FAKE vs REAL
par(mfrow = c(1, 2))
hist(news$word_count[news$label == "FAKE"], col = "red",
     breaks = seq(0, 6000, by = 200), xlab = "Word count",
     main = "FAKE: Word Count")
hist(news$word_count[news$label == "REAL"], col = "lightblue",
     breaks = seq(0, 6000, by = 200), xlab = "Word count",
     main = "REAL: Word Count")
par(mfrow = c(1, 1))

# Plot 2: Boxplot of uppercase ratio by label
plot(news$label, news$caps_ratio, col = c("red", "lightblue"),
     xlab = "Label", ylab = "Uppercase ratio",
     main = "Uppercase Ratio by Label", ylim = c(0, 0.15))

# Plot 3: Scatter plot
plot(news$word_count, news$caps_ratio,
     col = ifelse(news$label == "FAKE", "red", "blue"),
     xlab = "Word count", ylab = "Uppercase ratio",
     main = "Word Count vs Uppercase Ratio", ylim = c(0, 0.15))
legend("topright", legend = c("FAKE", "REAL"), col = c("red", "blue"))

# ==========================================
# 7. Text Preprocessing
# ==========================================

corpus <- VCorpus(VectorSource(news$text))

corpus <- tm_map(corpus, content_transformer(tolower))
corpus <- tm_map(corpus, content_transformer(function(x) gsub("[^a-z ]", " ", x)))
corpus <- tm_map(corpus, removeWords, stopwords("english"))
corpus <- tm_map(corpus, stemDocument)
corpus <- tm_map(corpus, stripWhitespace)

# Before / after for the first article
substr(news$text[1], 1, 300)
substr(as.character(corpus[[1]]), 1, 300)

# ==========================================
# 8. Document-Term Matrix and TF-IDF
# ==========================================

dtm <- DocumentTermMatrix(corpus)
dim(dtm)                                  # before reduction

dtm <- removeSparseTerms(dtm, 0.90)
dim(dtm)                                  # after reduction

dtm_tfidf <- weightTfIdf(dtm)

# ==========================================
# 9. Train/Test Split
# ==========================================

# Safety check: documents with no terms left after sparse removal
empty_docs <- which(rowSums(as.matrix(dtm)) == 0)
length(empty_docs)

# Convert DTMs to data frames (counts and TF-IDF)
df_counts <- as.data.frame(as.matrix(dtm))
df_tfidf  <- as.data.frame(as.matrix(dtm_tfidf))

# Make column names valid for R models (rpart / randomForest need this)
colnames(df_counts) <- make.names(colnames(df_counts), unique = TRUE)
colnames(df_tfidf)  <- make.names(colnames(df_tfidf),  unique = TRUE)

# Add the label
df_counts$label <- news$label
df_tfidf$label  <- news$label

# Stratified 80/20 split (same rows for every model)
set.seed(123)
train_idx <- createDataPartition(news$label, p = 0.8, list = FALSE)

train_counts <- df_counts[train_idx, ]
test_counts  <- df_counts[-train_idx, ]
train_tfidf  <- df_tfidf[train_idx, ]
test_tfidf   <- df_tfidf[-train_idx, ]

# Check
dim(train_counts); dim(test_counts)
table(train_counts$label)
table(test_counts$label)

# ==========================================
# Setup for results (run once, before the first model)
# ==========================================

# helper function moved to the top so every model can use it
get_results <- function(name, cm) {
  data.frame(
    Model     = name,
    Accuracy  = unname(cm$overall["Accuracy"]),
    Precision = unname(cm$byClass["Precision"]),
    Recall    = unname(cm$byClass["Recall"]),
    F1        = unname(cm$byClass["F1"]),
    row.names = NULL
  )
}

# list that stores every confusion matrix
all_cms <- list()

# ==========================================
# 10. Naive Bayes
# ==========================================

# NB works best on categorical features, so convert counts to Yes/No
# (does the word appear in the article or not?)
convert_counts <- function(x) {
  factor(ifelse(x > 0, "Yes", "No"), levels = c("No", "Yes"))
}

word_cols <- setdiff(names(train_counts), "label")

train_nb <- as.data.frame(lapply(train_counts[, word_cols], convert_counts))
test_nb  <- as.data.frame(lapply(test_counts[,  word_cols], convert_counts))

# Train
nb_model <- naiveBayes(train_nb, train_counts$label, laplace = 1)
rm(train_nb); gc()                      # NEW: free memory

# Predict
nb_pred <- predict(nb_model, test_nb)

# Evaluate
nb_cm <- confusionMatrix(nb_pred, test_counts$label, positive = "REAL")
nb_cm

# Save the results for the final comparison
results <- get_results("Naive Bayes", nb_cm)
all_cms[["Naive Bayes"]] <- nb_cm       # NEW
results

save(results, all_cms, file = "all_results.RData")   # NEW: backup
rm(test_nb); gc()                       # NEW: free memory

# ==========================================
# 11. Decision Tree
# ==========================================

set.seed(123)
dt_model <- rpart(label ~ ., data = train_tfidf, method = "class",
                  control = rpart.control(cp = 0.005, maxdepth = 10))

# Predict and evaluate
dt_pred <- predict(dt_model, test_tfidf, type = "class")
dt_cm <- confusionMatrix(dt_pred, test_tfidf$label, positive = "REAL")
dt_cm

# Add to the results table
results <- rbind(results, get_results("Decision Tree", dt_cm))
all_cms[["Decision Tree"]] <- dt_cm     # NEW
results

save(results, all_cms, file = "all_results.RData")   # NEW: backup

# Plot the tree (base R, lab style)
plot(dt_model, uniform = TRUE, margin = 0.1, main = "Decision Tree")
text(dt_model, use.n = TRUE, cex = 0.7)

# Most important words
head(sort(dt_model$variable.importance, decreasing = TRUE), 10)

# ==========================================
# 12. SVM (Support Vector Machine)
# ==========================================

set.seed(123)
svm_model <- svm(label ~ ., data = train_tfidf,
                 kernel = "linear", cost = 1, scale = FALSE)

# Predict and evaluate
svm_pred <- predict(svm_model, test_tfidf)
svm_cm <- confusionMatrix(svm_pred, test_tfidf$label, positive = "REAL")
svm_cm

# Add to the results table and the list
results <- rbind(results, get_results("SVM", svm_cm))
all_cms[["SVM"]] <- svm_cm
results

save(results, all_cms, file = "all_results.RData")   # backup
gc()

# ==========================================
# 13. Random Forest
# ==========================================

rm(svm_model); gc()     # free memory before training

set.seed(123)
rf_model <- randomForest(label ~ ., data = train_tfidf,
                         ntree = 100, importance = TRUE)
rf_model

# Predict and evaluate
rf_pred <- predict(rf_model, test_tfidf)
rf_cm <- confusionMatrix(rf_pred, test_tfidf$label, positive = "REAL")
rf_cm

# Add to the results table and the list
results <- rbind(results, get_results("Random Forest", rf_cm))
all_cms[["Random Forest"]] <- rf_cm
results

save(results, all_cms, file = "all_results.RData")   # backup

# Top 10 most important words
imp <- importance(rf_model, type = 2)    # Mean Decrease in Gini
head(imp[order(-imp[, 1]), , drop = FALSE], 10)

# Importance plot (base R)
varImpPlot(rf_model, n.var = 15, main = "Random Forest: Top 15 Features")


