#sumedha 
# STAT 628 Course Project
# Loan Approval Prediction using Logistic Regression

library(tidyverse)
library(corrplot)
library(caret)          
library(car)           
library(pROC)
library(rpart)         
library(rpart.plot)     
library(randomForest)  
library(gridExtra)      
library(MASS)           

# Research Ques: What factors influence loan approval decisions?
# We'll predict LoanApproved (binary: 0=rejected, 1=approved)

# Loading the data
df <- read.csv("Loan.csv")

cat("Dataset Dimensions:\n")
print(dim(df))

print(head(df))
str(df)
summary(df)

# Check for missing values

print(colSums(is.na(df)))

# Check target variable distribution
cat("\nLoan Approval Distribution:\n")
table(df$LoanApproved)
prop.table(table(df$LoanApproved))

################################################################################
# EDA

# Visualizing our target variable
ggplot(df, aes(x = factor(LoanApproved))) +
  geom_bar(fill = c("red", "green"), alpha = 0.7) +
  labs(title = "Loan Approval Distribution",
       x = "Loan Approved (0=No, 1=Yes)",
       y = "Count") +
  theme_minimal()

# Visualize numerical variables
numerical_vars <- c("Age", "AnnualIncome", "CreditScore", "LoanAmount", 
                    "DebtToIncomeRatio", "CreditCardUtilizationRate")

# Boxplots for key var / loan approval

for(var in numerical_vars) {
  boxplot(df[[var]] ~ df$LoanApproved,
          main = paste(var, "by Loan Approval"),
          xlab = "Loan Approved",
          ylab = var,
          col = c("red", "green"))
}


# Correlation matrix (excluding RiskScore)
numeric_df <- df %>% 
  select_if(is.numeric) %>%
  select(-RiskScore, -LoanApproved)  

correlation_matrix <- cor(numeric_df, use = "complete.obs")
corrplot(correlation_matrix, method = "color", type = "upper", 
         tl.cex = 0.7, tl.col = "black")

################################################################################

#  DATA CLEANING

# Removing RiskScore and BaseInterestRate (perfectly correlated)
df_clean <- df %>% select(-RiskScore, -BaseInterestRate)

# Converting the  categorical variables to factors
categorical_vars <- c("EmploymentStatus", "EducationLevel", "MaritalStatus",
                      "HomeOwnershipStatus", "LoanPurpose")

df_clean[categorical_vars] <- lapply(df_clean[categorical_vars], as.factor)

# Target to factor
df_clean$LoanApproved <- as.factor(df_clean$LoanApproved)

# ApplicationDate - extracting  year, month
df_clean$ApplicationYear <- as.numeric(format(as.Date(df_clean$ApplicationDate), "%Y"))
df_clean$ApplicationMonth <- as.numeric(format(as.Date(df_clean$ApplicationDate), "%m"))
df_clean <- df_clean %>% select(-ApplicationDate)

# Check final cleaned data

str(df_clean)
################################################################################

#  TRAIN-TEST SPLIT (80/20)

set.seed(123)  # For reproducibility
train_index <- createDataPartition(df_clean$LoanApproved, p = 0.8, list = FALSE)
train_data <- df_clean[train_index, ]
test_data <- df_clean[-train_index, ]

cat("\nTraining Set Size:", nrow(train_data))
cat("\nTest Set Size:", nrow(test_data))

################################################################################

#  M1: LOGISTIC REGRESSION 

logit_full <- glm(LoanApproved ~ . , 
                  data = train_data, 
                  family = binomial(link = "logit"))

# Model summary
cat("\n LOGISTIC REGRESSION MODEL\n")
summary(logit_full)

# Multicollinearity (VIF)
cat("\n VIF \n")
vif_values <- vif(logit_full)
print(round(vif_values, 2))

# Variables with high VIF (>10)
cat("\nVariables with VIF > 10 (high multicollinearity):\n")
high_vif <- vif_values[vif_values > 10]
if(length(high_vif) > 0) {
  print(round(high_vif, 2))
  cat("\nConsider removing these variables for better model stability\n")
} else {
  cat("None found - model has acceptable multicollinearity levels\n")
}

#  stepAIC (Backward)

logit_step <- stepAIC(logit_full, direction = "backward", trace = 0)
summary(logit_step)

# Check VIF on final model
final_vif <- vif(logit_step)
print(round(final_vif, 2))
#FINAL MODEL
logit_final <- logit_step


################################################################################

# M2: DECISION TREE (To compare with Logistic regg. )

tree_model <- rpart(LoanApproved ~ ., 
                    data = train_data, 
                    method = "class",
                    control = rpart.control(cp = 0.001))

# Plot decision tree
rpart.plot(tree_model, main = "Decision Tree for Loan Approval")

################################################################################

# M3: RANDOM FOREST

rf_model <- randomForest(LoanApproved ~ ., 
                         data = train_data, 
                         ntree = 500,
                         mtry = sqrt(ncol(train_data)-1),
                         importance = TRUE)

print(rf_model)

################################################################################

#  OUT-OF-SAMPLE PREDICTIONS 

# Predictions on TEST set
# Logistic Regression
logit_pred_prob <- predict(logit_final, test_data, type = "response")
logit_pred_class <- ifelse(logit_pred_prob > 0.5, 1, 0)
logit_pred_class <- factor(logit_pred_class, levels = c(0, 1))

# Decision Tree
tree_pred_class <- predict(tree_model, test_data, type = "class")

# Random Forest
rf_pred_class <- predict(rf_model, test_data)

################################################################################

#  CONFUSION MATRICES 


# 1. LOGISTIC REGG.
cat("\n LOGISTIC REGRESSION \n")
cm_logit <- confusionMatrix(logit_pred_class, test_data$LoanApproved, positive = "1")
print(cm_logit)

# 2. DECISION TREE
cat("\n DECISION TREE \n")
cm_tree <- confusionMatrix(tree_pred_class, test_data$LoanApproved, positive = "1")
print(cm_tree)

# 3. RANDOM FOREST
cat("\n RANDOM FOREST \n")
cm_rf <- confusionMatrix(rf_pred_class, test_data$LoanApproved, positive = "1")
print(cm_rf)

################################################################################
#  MODEL COMPARISON TABLE

comparison_df <- data.frame(
  Model = c("Logistic Regression", "Decision Tree", "Random Forest"),
  Accuracy = c(cm_logit$overall['Accuracy'],
               cm_tree$overall['Accuracy'],
               cm_rf$overall['Accuracy']),
  Sensitivity = c(cm_logit$byClass['Sensitivity'],
                  cm_tree$byClass['Sensitivity'],
                  cm_rf$byClass['Sensitivity']),
  Specificity = c(cm_logit$byClass['Specificity'],
                  cm_tree$byClass['Specificity'],
                  cm_rf$byClass['Specificity']),
  Precision = c(cm_logit$byClass['Precision'],
                cm_tree$byClass['Precision'],
                cm_rf$byClass['Precision'])
)

comparison_df |>
  mutate(across(where(is.numeric), ~ round(.x, 4)))


#  ROC CURVES


# ROC for Logistic Regression
roc_logit <- roc(test_data$LoanApproved, logit_pred_prob)
plot(roc_logit, col = "blue", main = "ROC Curves Comparison", lwd = 2)

# ROC for Random Forest
rf_pred_prob <- predict(rf_model, test_data, type = "prob")[,2]
roc_rf <- roc(test_data$LoanApproved, rf_pred_prob)
lines(roc_rf, col = "red", lwd = 2)

# ROC for Decision Tree
tree_pred_prob <- predict(tree_model, test_data, type = "prob")[,2]
roc_tree <- roc(test_data$LoanApproved, tree_pred_prob)
lines(roc_tree, col = "green", lwd = 2)

legend("bottomright", 
       legend = c(paste("Logistic (AUC =", round(auc(roc_logit), 3), ")"),
                  paste("Random Forest (AUC =", round(auc(roc_rf), 3), ")"),
                  paste("Decision Tree (AUC =", round(auc(roc_tree), 3), ")")),
       col = c("blue", "red", "green"), lwd = 2)

cat("\nAUC Values:\n")
cat("Logistic Regression:", round(auc(roc_logit), 4), "\n")
cat("Random Forest:", round(auc(roc_rf), 4), "\n")
cat("Decision Tree:", round(auc(roc_tree), 4), "\n")

################################################################################


