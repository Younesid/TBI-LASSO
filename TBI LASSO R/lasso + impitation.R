# ============================================================
# FINAL CORRECTED CODE
# Multiple imputation + weighted stratified nested LASSO CV
# + post-LASSO pooled logistic OR table
# ============================================================

library(mice)
library(tidyr)
library(dplyr)
library(VIM)
library(tidyverse)
library(glmnet)
library(caret)
library(pROC)
library(ResourceSelection)
library(ggplot2)

set.seed(2016)

# ============================================================
# STEP 1: Load and prepare data
# ============================================================

raw_data <- read.csv(file.choose(), header = TRUE)

data <- raw_data[, c(
  "NUM", "ID",
  "FAV_DEV",
  "Pupils_reactivity_binary",
  "Age",
  "GCS_Classes",
  "Epistaxis_binary",
  "Rotterdam_binary"
)]

cat("Original FAV_DEV distribution:\n")
print(table(raw_data$FAV_DEV, useNA = "always"))

# Remove missing outcome rows BEFORE imputation
data <- data[!is.na(data$FAV_DEV), ]

cat("FAV_DEV distribution after removing missing outcome:\n")
print(table(data$FAV_DEV, useNA = "always"))

# Recode variables
data1 <- data %>%
  mutate(
    Outcome = factor(
      FAV_DEV,
      levels = c(0, 1),
      labels = c("Favorable", "Unfavorable")
    ),
    Rotterdam = factor(
      Rotterdam_binary,
      levels = c(0, 1),
      labels = c("1-3", "4-6")
    ),
    Severity = factor(
      GCS_Classes,
      levels = c(0, 1, 2),
      labels = c("Mild", "Moderate", "Severe")
    ),
    Pupils = factor(
      Pupils_reactivity_binary,
      levels = c(0, 1),
      labels = c("Reactive", "Unreactive")
    ),
    Age = as.numeric(Age),
    Epistaxis = factor(
      Epistaxis_binary,
      levels = c(0, 1),
      labels = c("No", "Yes")
    )
  ) %>%
  select(
    Outcome,
    Rotterdam,
    Severity,
    Pupils,
    Age,
    Epistaxis
  )

# ============================================================
# STEP 2: Missing data summary
# ============================================================

missing_summary <- sapply(data1, function(x) sum(is.na(x)))
missing_percentage <- sapply(data1, function(x) mean(is.na(x)) * 100)

cat("\nMissing values per variable:\n")
print(missing_summary)

cat("\nMissing percentage per variable:\n")
print(round(missing_percentage, 2))

write.csv(
  data.frame(
    Variable = names(missing_summary),
    Missing_n = as.numeric(missing_summary),
    Missing_percent = as.numeric(round(missing_percentage, 2))
  ),
  "missing_data_summary.csv",
  row.names = FALSE
)

# Optional visualization
aggr_plot <- aggr(
  data1,
  col = c("steelblue", "firebrick"),
  numbers = TRUE,
  sortVars = TRUE,
  labels = names(data1),
  cex.axis = 0.7,
  gap = 3,
  ylab = c("Missing data pattern", "Pattern")
)

# ============================================================
# STEP 3: Multiple imputation
# ============================================================

init <- mice(data1, maxit = 0)
meth <- init$method
pred <- init$predictorMatrix

# Use Outcome to impute predictors, but do not impute Outcome
pred[, "Outcome"] <- 1
pred["Outcome", ] <- 0
diag(pred) <- 0

meth["Outcome"] <- ""
meth["Severity"] <- ""
meth["Rotterdam"] <- "logreg"
meth["Pupils"] <- "logreg"
meth["Age"] <- "pmm"
meth["Epistaxis"] <- "logreg"

cat("\nImputation methods:\n")
print(meth)

missing_rate <- mean(is.na(data1)) * 100

if (missing_rate < 10) {
  m <- 10
} else if (missing_rate < 30) {
  m <- 20
} else if (missing_rate < 50) {
  m <- 30
} else {
  m <- 50
}

cat("\nOverall missing rate:", round(missing_rate, 1), "% -> Using m =", m, "\n")

imputed_data <- mice(
  data1,
  m = m,
  maxit = 10,
  method = meth,
  predictorMatrix = pred,
  seed = 2016,
  printFlag = TRUE
)

cat("\nImputation completed.\n")
print(summary(imputed_data))
print(imputed_data$loggedEvents)

# Optional convergence checks
plot(imputed_data)
densityplot(imputed_data)
stripplot(imputed_data)

# ============================================================
# STEP 4: Export one completed dataset only for descriptive use
# ============================================================

completed_data <- complete(imputed_data, 1)

cat("\nMissing values after imputation in completed dataset 1:\n")
print(sapply(completed_data, function(x) sum(is.na(x))))

completed_data_numeric <- data.frame(
  NUM = data$NUM,
  ID = data$ID,
  FAV_DEV = ifelse(completed_data$Outcome == "Favorable", 0, 1),
  Pupils_reactivity_binary = ifelse(completed_data$Pupils == "Reactive", 0, 1),
  Age = completed_data$Age,
  GCS_Classes = case_when(
    completed_data$Severity == "Mild" ~ 0,
    completed_data$Severity == "Moderate" ~ 1,
    completed_data$Severity == "Severe" ~ 2
  ),
  Epistaxis_binary = ifelse(completed_data$Epistaxis == "No", 0, 1),
  Rotterdam_binary = ifelse(completed_data$Rotterdam == "1-3", 0, 1)
)

write.csv(
  completed_data_numeric,
  "imputed_dataset_numeric_dataset1_only_for_descriptive_use.csv",
  row.names = FALSE
)

completed_data_labeled <- completed_data_numeric %>%
  mutate(
    FAV_DEV = factor(
      FAV_DEV,
      levels = c(0, 1),
      labels = c("Favorable", "Unfavorable")
    ),
    Pupils_reactivity_binary = factor(
      Pupils_reactivity_binary,
      levels = c(0, 1),
      labels = c("Reactive", "Unreactive")
    ),
    Epistaxis_binary = factor(
      Epistaxis_binary,
      levels = c(0, 1),
      labels = c("No", "Yes")
    ),
    Rotterdam_binary = factor(
      Rotterdam_binary,
      levels = c(0, 1),
      labels = c("1-3", "4-6")
    ),
    GCS_Classes = factor(
      GCS_Classes,
      levels = c(0, 1, 2),
      labels = c("Mild", "Moderate", "Severe")
    )
  )

write.csv(
  completed_data_labeled,
  "imputed_dataset_labeled_dataset1_only_for_descriptive_use.csv",
  row.names = FALSE
)

# ============================================================
# STEP 5: Post-LASSO pooled logistic regression
# This gives ORs, CI, and p-values.
# This is NOT the penalized LASSO coefficient table.
# ============================================================

post_lasso_fit <- with(
  imputed_data,
  glm(
    Outcome ~ Age + Severity + Pupils + Rotterdam + Epistaxis,
    family = binomial()
  )
)

pooled_results <- pool(post_lasso_fit)

pooled_beta <- summary(
  pooled_results,
  conf.int = TRUE,
  exponentiate = FALSE
)

post_lasso_OR_table <- pooled_beta %>%
  mutate(
    OR = exp(estimate),
    CI_lower = exp(`2.5 %`),
    CI_upper = exp(`97.5 %`)
  ) %>%
  select(
    term,
    estimate,
    std.error,
    statistic,
    p.value,
    OR,
    CI_lower,
    CI_upper
  )

print(post_lasso_OR_table)

write.csv(
  post_lasso_OR_table,
  "post_lasso_pooled_logistic_OR_table.csv",
  row.names = FALSE
)

# Apparent model statistics from post-LASSO logistic regression
# Do not report these as cross-validated LASSO performance metrics.

fit_list <- post_lasso_fit$analyses

post_lasso_apparent_stats <- lapply(fit_list, function(model) {
  
  null_model <- update(model, . ~ 1)
  
  LR_chi2 <- as.numeric(null_model$deviance - model$deviance)
  LR_df <- as.numeric(null_model$df.residual - model$df.residual)
  LR_p <- pchisq(LR_chi2, df = LR_df, lower.tail = FALSE)
  
  n <- length(model$y)
  
  CoxSnell_R2 <- 1 - exp((model$deviance - null_model$deviance) / n)
  Nagelkerke_R2 <- CoxSnell_R2 / (1 - exp(-null_model$deviance / n))
  
  data.frame(
    Nagelkerke_R2 = Nagelkerke_R2,
    AIC = AIC(model),
    Overall_Chi2 = LR_chi2,
    Overall_df = LR_df,
    Overall_p = LR_p
  )
})

post_lasso_apparent_stats_df <- do.call(rbind, post_lasso_apparent_stats)

post_lasso_apparent_stats_summary <- post_lasso_apparent_stats_df %>%
  summarise(
    Nagelkerke_R2_mean = mean(Nagelkerke_R2, na.rm = TRUE),
    Nagelkerke_R2_sd = sd(Nagelkerke_R2, na.rm = TRUE),
    AIC_mean = mean(AIC, na.rm = TRUE),
    AIC_sd = sd(AIC, na.rm = TRUE),
    Overall_Chi2_mean = mean(Overall_Chi2, na.rm = TRUE),
    Overall_Chi2_sd = sd(Overall_Chi2, na.rm = TRUE),
    Overall_df_mean = mean(Overall_df, na.rm = TRUE),
    Overall_df_sd = sd(Overall_df, na.rm = TRUE),
    Overall_p_mean = mean(Overall_p, na.rm = TRUE),
    Overall_p_sd = sd(Overall_p, na.rm = TRUE)
  )

print(post_lasso_apparent_stats_summary)

write.csv(
  post_lasso_apparent_stats_summary,
  "post_lasso_apparent_model_statistics_not_cv_lasso.csv",
  row.names = FALSE
)

# ============================================================
# STEP 6: Weighted stratified nested LASSO cross-validation
# ============================================================

all_imputed <- lapply(complete(imputed_data, "all"), function(df) {
  df %>%
    mutate(
      Outcome = factor(
        Outcome,
        levels = c("Favorable", "Unfavorable")
      )
    )
})

classification_threshold <- 0.30

safe_div <- function(num, den) {
  ifelse(den == 0, NA_real_, num / den)
}

calc_binary_metrics <- function(y_true, prob, threshold = classification_threshold) {
  
  pred_class <- ifelse(prob >= threshold, 1, 0)
  
  TP <- sum(pred_class == 1 & y_true == 1)
  TN <- sum(pred_class == 0 & y_true == 0)
  FP <- sum(pred_class == 1 & y_true == 0)
  FN <- sum(pred_class == 0 & y_true == 1)
  
  auc_val <- if (length(unique(y_true)) == 2) {
    as.numeric(
      pROC::auc(
        pROC::roc(
          response = y_true,
          predictor = prob,
          levels = c(0, 1),
          quiet = TRUE
        )
      )
    )
  } else {
    NA_real_
  }
  
  brier <- mean((y_true - prob)^2)
  brier_null <- mean((y_true - mean(y_true))^2)
  brier_skill <- 1 - (brier / brier_null)
  
  data.frame(
    AUC = auc_val,
    Brier = brier,
    BrierSkill = brier_skill,
    Sensitivity = safe_div(TP, TP + FN),
    Specificity = safe_div(TN, TN + FP),
    PPV = safe_div(TP, TP + FP),
    NPV = safe_div(TN, TN + FN),
    Accuracy = safe_div(TP + TN, length(y_true)),
    Observed_unfavorable_percent = mean(y_true == 1) * 100,
    Mean_predicted_risk_percent = mean(prob) * 100,
    Classified_unfavorable_percent = mean(prob >= threshold) * 100
  )
}

all_fold_metrics <- list()
all_cv_predictions <- list()

for (m_idx in seq_along(all_imputed)) {
  
  cat("\nRunning imputation", m_idx, "/", length(all_imputed), "\n")
  
  model_data <- all_imputed[[m_idx]] %>%
    filter(!is.na(Outcome))
  
  X <- model.matrix(
    ~ Rotterdam + Severity + Pupils + Age + Epistaxis,
    data = model_data
  )[, -1]
  
  y <- ifelse(model_data$Outcome == "Unfavorable", 1, 0)
  
  valid_idx <- complete.cases(X, y)
  X <- X[valid_idx, ]
  y <- y[valid_idx]
  
  # Outer stratified 10-fold CV
  set.seed(123)
  folds <- caret::createFolds(
    as.factor(y),
    k = 10,
    returnTrain = FALSE
  )
  
  fold_metrics <- vector("list", length(folds))
  
  for (i in seq_along(folds)) {
    
    test_idx <- folds[[i]]
    train_idx <- setdiff(seq_len(nrow(X)), test_idx)
    
    x_train <- X[train_idx, ]
    y_train <- y[train_idx]
    x_test <- X[test_idx, ]
    y_test <- y[test_idx]
    
    # Inner stratified 5-fold CV for lambda selection
    set.seed(1000 + m_idx + i)
    inner_folds <- caret::createFolds(
      as.factor(y_train),
      k = 5,
      returnTrain = FALSE
    )
    
    foldid <- rep(NA_integer_, length(y_train))
    for (j in seq_along(inner_folds)) {
      foldid[inner_folds[[j]]] <- j
    }
    
    cvfit <- cv.glmnet(
      x = x_train,
      y = y_train,
      family = "binomial",
      alpha = 1,
      foldid = foldid,
      type.measure = "auc"
    )
    
    prob_test <- as.numeric(
      predict(
        cvfit,
        newx = x_test,
        s = "lambda.min",
        type = "response"
      )
    )
    
    all_cv_predictions[[length(all_cv_predictions) + 1]] <- data.frame(
      Imputation = m_idx,
      Fold = i,
      y_test = y_test,
      prob_test = prob_test
    )
    
    fold_metrics[[i]] <- cbind(
      data.frame(
        Imputation = m_idx,
        Fold = i
      ),
      calc_binary_metrics(y_test, prob_test, threshold = classification_threshold)
    )
  }
  
  all_fold_metrics[[m_idx]] <- do.call(rbind, fold_metrics)
}

final_results_per_fold <- do.call(rbind, all_fold_metrics)
cv_predictions <- do.call(rbind, all_cv_predictions)

head(cv_predictions)
str(cv_predictions)

write.csv(
  final_results_per_fold,
  "weighted_stratified_lasso_performance_per_fold.csv",
  row.names = FALSE
)

write.csv(
  cv_predictions,
  "cross_validated_predictions_all_imputations.csv",
  row.names = FALSE
)

# ============================================================
# STEP 7: Performance per imputation using all out-of-fold predictions
# ============================================================

performance_by_imputation <- cv_predictions %>%
  group_by(Imputation) %>%
  group_modify(~{
    calc_binary_metrics(
      y_true = .x$y_test,
      prob = .x$prob_test,
      threshold = classification_threshold
    )
  }) %>%
  ungroup()

performance_summary <- performance_by_imputation %>%
  summarise(
    AUC_mean = mean(AUC, na.rm = TRUE),
    AUC_sd = sd(AUC, na.rm = TRUE),
    
    Brier_mean = mean(Brier, na.rm = TRUE),
    Brier_sd = sd(Brier, na.rm = TRUE),
    
    BrierSkill_mean = mean(BrierSkill, na.rm = TRUE),
    BrierSkill_sd = sd(BrierSkill, na.rm = TRUE),
    
    Sensitivity_mean = mean(Sensitivity, na.rm = TRUE),
    Sensitivity_sd = sd(Sensitivity, na.rm = TRUE),
    
    Specificity_mean = mean(Specificity, na.rm = TRUE),
    Specificity_sd = sd(Specificity, na.rm = TRUE),
    
    PPV_mean = mean(PPV, na.rm = TRUE),
    PPV_sd = sd(PPV, na.rm = TRUE),
    
    NPV_mean = mean(NPV, na.rm = TRUE),
    NPV_sd = sd(NPV, na.rm = TRUE),
    
    Accuracy_mean = mean(Accuracy, na.rm = TRUE),
    Accuracy_sd = sd(Accuracy, na.rm = TRUE),
    
    Observed_unfavorable_percent_mean =
      mean(Observed_unfavorable_percent, na.rm = TRUE),
    
    Mean_predicted_risk_percent_mean =
      mean(Mean_predicted_risk_percent, na.rm = TRUE),
    
    Classified_unfavorable_percent_mean =
      mean(Classified_unfavorable_percent, na.rm = TRUE)
  )

print(performance_by_imputation)
print(performance_summary)

write.csv(
  performance_by_imputation,
  "weighted_lasso_performance_by_imputation.csv",
  row.names = FALSE
)

write.csv(
  performance_summary,
  "weighted_lasso_performance_summary.csv",
  row.names = FALSE
)

# ============================================================
# STEP 8: Calibration per imputation
# ============================================================

cv_predictions <- cv_predictions %>%
  mutate(
    prob_test = pmin(pmax(prob_test, 1e-6), 1 - 1e-6),
    logit_pred = qlogis(prob_test)
  )

calibration_by_imputation <- cv_predictions %>%
  group_by(Imputation) %>%
  group_modify(~{
    
    fit_cal <- glm(
      y_test ~ logit_pred,
      data = .x,
      family = binomial()
    )
    
    data.frame(
      Calibration_Intercept = coef(fit_cal)[1],
      Calibration_Slope = coef(fit_cal)[2]
    )
  }) %>%
  ungroup()

calibration_summary <- calibration_by_imputation %>%
  summarise(
    Calibration_Intercept_mean =
      mean(Calibration_Intercept, na.rm = TRUE),
    Calibration_Intercept_sd =
      sd(Calibration_Intercept, na.rm = TRUE),
    Calibration_Slope_mean =
      mean(Calibration_Slope, na.rm = TRUE),
    Calibration_Slope_sd =
      sd(Calibration_Slope, na.rm = TRUE)
  )

print(calibration_by_imputation)
print(calibration_summary)

write.csv(
  calibration_by_imputation,
  "calibration_by_imputation.csv",
  row.names = FALSE
)

write.csv(
  calibration_summary,
  "calibration_summary.csv",
  row.names = FALSE
)

# ============================================================
# STEP 9: Hosmer-Lemeshow per imputation
# More stable than calculating H-L inside each small test fold
# ============================================================

hl_by_imputation <- cv_predictions %>%
  group_by(Imputation) %>%
  group_modify(~{
    
    HL <- tryCatch(
      ResourceSelection::hoslem.test(
        .x$y_test,
        .x$prob_test,
        g = 10
      ),
      error = function(e) NULL
    )
    
    data.frame(
      HL_chi2 = ifelse(is.null(HL), NA, as.numeric(HL$statistic)),
      HL_df = ifelse(is.null(HL), NA, as.numeric(HL$parameter)),
      HL_p = ifelse(is.null(HL), NA, HL$p.value)
    )
  }) %>%
  ungroup()

hl_summary <- hl_by_imputation %>%
  summarise(
    HL_chi2_mean = mean(HL_chi2, na.rm = TRUE),
    HL_chi2_sd = sd(HL_chi2, na.rm = TRUE),
    HL_p_mean = mean(HL_p, na.rm = TRUE),
    HL_p_sd = sd(HL_p, na.rm = TRUE)
  )

print(hl_by_imputation)
print(hl_summary)

write.csv(
  hl_by_imputation,
  "hosmer_lemeshow_by_imputation.csv",
  row.names = FALSE
)

write.csv(
  hl_summary,
  "hosmer_lemeshow_summary.csv",
  row.names = FALSE
)

# ============================================================
# STEP 10: Observed vs predicted percentages
# ============================================================

prediction_percentages_by_imputation <- performance_by_imputation %>%
  select(
    Imputation,
    Observed_unfavorable_percent,
    Mean_predicted_risk_percent,
    Classified_unfavorable_percent
  )

prediction_percentages_summary <- prediction_percentages_by_imputation %>%
  summarise(
    Observed_unfavorable_percent_mean =
      mean(Observed_unfavorable_percent, na.rm = TRUE),
    Observed_unfavorable_percent_sd =
      sd(Observed_unfavorable_percent, na.rm = TRUE),
    
    Mean_predicted_risk_percent_mean =
      mean(Mean_predicted_risk_percent, na.rm = TRUE),
    Mean_predicted_risk_percent_sd =
      sd(Mean_predicted_risk_percent, na.rm = TRUE),
    
    Classified_unfavorable_percent_mean =
      mean(Classified_unfavorable_percent, na.rm = TRUE),
    Classified_unfavorable_percent_sd =
      sd(Classified_unfavorable_percent, na.rm = TRUE)
  )

print(prediction_percentages_by_imputation)
print(prediction_percentages_summary)

write.csv(
  prediction_percentages_by_imputation,
  "observed_predicted_percentages_by_imputation.csv",
  row.names = FALSE
)

write.csv(
  prediction_percentages_summary,
  "observed_predicted_percentages_summary.csv",
  row.names = FALSE
)

# ============================================================
# STEP 11: Calibration plot
# ============================================================

calibration_plot_data <- cv_predictions %>%
  mutate(
    risk_group = ntile(prob_test, 10)
  ) %>%
  group_by(risk_group) %>%
  summarise(
    mean_predicted_probability = mean(prob_test, na.rm = TRUE),
    observed_event_rate = mean(y_test, na.rm = TRUE),
    bin_size = n(),
    .groups = "drop"
  )

write.csv(
  calibration_plot_data,
  "calibration_plot_data.csv",
  row.names = FALSE
)

calibration_plot <- ggplot(
  calibration_plot_data,
  aes(
    x = mean_predicted_probability,
    y = observed_event_rate
  )
) +
  geom_abline(
    intercept = 0,
    slope = 1,
    linetype = "dashed"
  ) +
  geom_smooth(
    data = cv_predictions,
    aes(
      x = prob_test,
      y = y_test
    ),
    method = "loess",
    se = TRUE,
    color = "blue"
  ) +
  geom_line(color = "black") +
  geom_point(
    aes(size = bin_size),
    color = "black"
  ) +
  scale_size_continuous(name = "Bin size") +
  coord_cartesian(
    xlim = c(0, 1),
    ylim = c(0, 1)
  ) +
  labs(
    x = "Mean predicted probability",
    y = "Observed event rate",
    title = "Calibration Plot"
  ) +
  theme_minimal() +
  theme(
    plot.title = element_text(size = 14),
    axis.title = element_text(size = 14),
    axis.text = element_text(size = 14),
    legend.title = element_text(size = 14),
    legend.text = element_text(size = 14)
  )

print(calibration_plot)

ggsave(
  filename = "calibration_plot_cross_validated.png",
  plot = calibration_plot,
  width = 7,
  height = 5,
  dpi = 300
)

# ============================================================
# STEP 12: ROC plot using all cross-validated predictions
# ============================================================

roc_cv <- pROC::roc(
  response = cv_predictions$y_test,
  predictor = cv_predictions$prob_test,
  levels = c(0, 1),
  quiet = TRUE
)

roc_coords <- pROC::coords(
  roc_cv,
  x = "all",
  ret = c("specificity", "sensitivity"),
  transpose = FALSE
) %>%
  mutate(
    one_minus_specificity = 1 - specificity
  ) %>%
  arrange(one_minus_specificity, sensitivity)

png(
  filename = "roc_plot_cross_validated.png",
  width = 1400,
  height = 1400,
  res = 300
)

plot(
  roc_coords$one_minus_specificity,
  roc_coords$sensitivity,
  type = "s",
  xlim = c(0, 1),
  ylim = c(0, 1),
  xlab = "1 - Specificity",
  ylab = "Sensitivity",
  main = "ROC Curve",
  lwd = 2
)

abline(a = 0, b = 1, lty = 2)

dev.off()

# ============================================================
# STEP 13: Final weighted LASSO models on full data
# For variable selection frequency only
# ============================================================

final_models <- lapply(seq_along(all_imputed), function(m_idx) {
  
  df <- all_imputed[[m_idx]]
  
  X_full <- model.matrix(
    ~ Rotterdam + Severity + Pupils + Age + Epistaxis,
    data = df
  )[, -1]
  
  y_full <- ifelse(df$Outcome == "Unfavorable", 1, 0)
  
  set.seed(2000 + m_idx)
  folds_full <- caret::createFolds(
    as.factor(y_full),
    k = 10,
    returnTrain = FALSE
  )
  
  foldid_full <- rep(NA_integer_, length(y_full))
  for (j in seq_along(folds_full)) {
    foldid_full[folds_full[[j]]] <- j
  }
  
  cvfit_full <- cv.glmnet(
    x = X_full,
    y = y_full,
    family = "binomial",
    alpha = 1,
    foldid = foldid_full,
    type.measure = "auc"
  )
  
  coef(cvfit_full, s = "lambda.min")
})

selected_variables <- lapply(final_models, function(coef_mat) {
  coef_df <- as.matrix(coef_mat)
  rownames(coef_df)[coef_df[, 1] != 0]
})

selection_frequency <- table(unlist(selected_variables))

selection_frequency_df <- data.frame(
  Predictor = names(selection_frequency),
  Selected_Count = as.numeric(selection_frequency),
  Selected_Percentage =
    as.numeric(selection_frequency) / length(final_models) * 100
) %>%
  filter(Predictor != "(Intercept)")

print(selection_frequency_df)

write.csv(
  selection_frequency_df,
  "lasso_selection_frequency_weighted_full_data.csv",
  row.names = FALSE
)

# ============================================================
# STEP 14: Save combined final table for manuscript Table 3
# ============================================================

table3_lasso_performance <- data.frame(
  Metric = c(
    "Calibration intercept",
    "Calibration slope",
    "AUC",
    "Brier score",
    "Brier Skill Score",
    "Sensitivity",
    "Specificity",
    "PPV",
    "NPV",
    "Accuracy",
    "Hosmer-Lemeshow chi-square",
    "Hosmer-Lemeshow p-value",
    "Observed unfavorable outcome (%)",
    "Mean predicted risk of unfavorable outcome (%)",
    paste0("Classified unfavorable using ", classification_threshold, " threshold (%)")
  ),
  Mean = c(
    calibration_summary$Calibration_Intercept_mean,
    calibration_summary$Calibration_Slope_mean,
    performance_summary$AUC_mean,
    performance_summary$Brier_mean,
    performance_summary$BrierSkill_mean,
    performance_summary$Sensitivity_mean,
    performance_summary$Specificity_mean,
    performance_summary$PPV_mean,
    performance_summary$NPV_mean,
    performance_summary$Accuracy_mean,
    hl_summary$HL_chi2_mean,
    hl_summary$HL_p_mean,
    prediction_percentages_summary$Observed_unfavorable_percent_mean,
    prediction_percentages_summary$Mean_predicted_risk_percent_mean,
    prediction_percentages_summary$Classified_unfavorable_percent_mean
  ),
  SD = c(
    calibration_summary$Calibration_Intercept_sd,
    calibration_summary$Calibration_Slope_sd,
    performance_summary$AUC_sd,
    performance_summary$Brier_sd,
    performance_summary$BrierSkill_sd,
    performance_summary$Sensitivity_sd,
    performance_summary$Specificity_sd,
    performance_summary$PPV_sd,
    performance_summary$NPV_sd,
    performance_summary$Accuracy_sd,
    hl_summary$HL_chi2_sd,
    hl_summary$HL_p_sd,
    prediction_percentages_summary$Observed_unfavorable_percent_sd,
    prediction_percentages_summary$Mean_predicted_risk_percent_sd,
    prediction_percentages_summary$Classified_unfavorable_percent_sd
  )
)

print(table3_lasso_performance)

write.csv(
  table3_lasso_performance,
  "table3_lasso_cross_validated_performance.csv",
  row.names = FALSE
)

cat("\nAll analyses completed successfully.\n")