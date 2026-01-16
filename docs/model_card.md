```markdown
# Model Card: Transaction Risk & Fraud Detection Model

## Model Details

### Basic Information
- **Model Name:** Transaction Risk & Fraud Detection Model v1.0
- **Version:** 1.0.0
- **Release Date:** January 15, 2024
- **Model Type:** Ensemble of Gradient Boosting Models (XGBoost + LightGBM)
- **Framework:** XGBoost 1.7.0, LightGBM 3.3.0
- **License:** Proprietary (For internal use only)

### Developers
- **Organization:** FinTech Analytics Division
- **Team:** Risk & Fraud Detection Team
- **Contact:** fraud-detection-team@yourcompany.com

### References
- **Paper:** "Gradient Boosting for Fraud Detection in Financial Transactions"
- **Repository:** https://github.com/yourcompany/fraud-detection
- **Documentation:** https://docs.yourcompany.com/fraud-detection

## Intended Use

### Primary Use Cases
1. **Real-time Transaction Risk Scoring:** Evaluate fraud risk for financial transactions in real-time
2. **Payment Fraud Prevention:** Detect and prevent fraudulent payment transactions
3. **Account Takeover Detection:** Identify unauthorized account access
4. **Merchant Risk Assessment:** Evaluate merchant transaction patterns for risk

### Out-of-Scope Use Cases
1. **Credit Risk Assessment:** Not designed for credit scoring or loan approvals
2. **Money Laundering Detection:** Requires different patterns and regulations
3. **Insurance Fraud:** Different domain with different fraud patterns
4. **Tax Evasion Detection:** Requires financial statement analysis

### Intended Users
- **Financial Institutions:** Banks, credit unions, payment processors
- **E-commerce Platforms:** Online retailers and marketplaces
- **Payment Gateways:** Payment service providers
- **Risk Analysts:** Fraud investigation teams
- **Compliance Officers:** Regulatory compliance monitoring

### Limitations
- Requires historical transaction data for customer behavior patterns
- Performance depends on feature quality and completeness
- May have higher false positives for new customers
- Limited effectiveness against sophisticated, never-seen-before fraud patterns

## Factors

### Relevant Factors
The model considers the following factors in risk assessment:

1. **Transaction Characteristics:**
   - Amount and amount-related transformations
   - Transaction type (online, in-store, ATM)
   - Currency and currency conversion patterns
   - Time of day and day of week

2. **Customer Behavior:**
   - Historical transaction patterns
   - Average transaction amounts
   - Location consistency
   - Device usage patterns
   - Transaction frequency and velocity

3. **Merchant Information:**
   - Merchant category and risk level
   - Historical fraud rate for merchant
   - Transaction volume patterns

4. **Contextual Factors:**
   - Time since last transaction
   - Geographic distance from usual locations
   - Device fingerprint changes
   - IP address reputation

### Evaluation Factors
Model performance was evaluated across:
- Customer segments (new vs. established)
- Transaction amounts (micro, small, medium, large)
- Geographic regions (domestic vs. international)
- Time periods (peak vs. non-peak hours)
- Merchant categories (high-risk vs. low-risk)

## Metrics

### Performance Metrics
| Metric | Value | Description |
|--------|-------|-------------|
| AUC-ROC | 0.953 | Area under ROC curve |
| Precision | 0.921 | Positive predictive value |
| Recall | 0.879 | True positive rate |
| F1-Score | 0.899 | Harmonic mean of precision and recall |
| Accuracy | 0.991 | Overall correctness |
| False Positive Rate | 0.009 | Type I error rate |
| False Negative Rate | 0.121 | Type II error rate |

### Business Metrics
| Metric | Value | Target |
|--------|-------|--------|
| Fraud Detection Rate | 87.9% | >85% |
| False Positive Rate | 0.9% | <1% |
| Average Response Time | 50ms | <100ms |
| Cost per Detection | $0.12 | <$0.15 |
| ROI | 8.5x | >5x |

### Threshold Analysis
| Threshold | Precision | Recall | F1-Score | Business Impact |
|-----------|-----------|--------|----------|-----------------|
| 0.3 | 0.85 | 0.95 | 0.90 | High recall, more manual reviews |
| 0.5 | 0.92 | 0.88 | 0.90 | Balanced approach |
| 0.7 | 0.96 | 0.80 | 0.87 | High precision, fewer false positives |
| 0.9 | 0.98 | 0.65 | 0.78 | Very strict, minimal false positives |

## Evaluation Data

### Training Data
- **Source:** Internal transaction database
- **Time Period:** January 2022 - December 2023
- **Total Transactions:** 10,000,000
- **Fraudulent Transactions:** 100,000 (1.0%)
- **Geographic Coverage:** Global (50+ countries)
- **Currency Coverage:** 15 major currencies

### Test Data
- **Source:** Hold-out dataset from same distribution
- **Time Period:** January 2024 (latest month)
- **Total Transactions:** 500,000
- **Fraudulent Transactions:** 5,000 (1.0%)
- **Data Split:** 80% training, 20% testing

### Data Statistics
| Feature | Mean | Std Dev | Min | Max | Missing % |
|---------|------|---------|-----|-----|-----------|
| Amount | $250.45 | $1,250.75 | $0.01 | $50,000 | 0.0% |
| Transaction Hour | 12.3 | 6.8 | 0 | 23 | 0.0% |
| Customer Age (days) | 450 | 320 | 1 | 3650 | 0.5% |
| Time Since Last Tx | 8.2h | 12.5h | 0s | 720h | 2.1% |

## Training Data

### Data Collection
- **Sources:**
  - Payment processing systems
  - Banking transaction logs
  - E-commerce platforms
  - Mobile payment applications
- **Collection Period:** 24 months
- **Update Frequency:** Daily incremental updates
- **Data Freshness:** Maximum 24-hour latency

### Preprocessing
1. **Data Cleaning:**
   - Removal of duplicate transactions
   - Handling missing values (imputation)
   - Outlier detection and capping
   - Currency normalization

2. **Feature Engineering:**
   - 56 engineered features from raw data
   - Time-based feature extraction
   - Customer behavior aggregation
   - Risk indicator creation

3. **Data Splitting:**
   - Time-based split to prevent data leakage
   - Stratified sampling to maintain fraud ratio
   - Cross-validation folds: 5-fold stratified

### Sampling Strategy
- **Class Imbalance:** 99:1 (legitimate:fraud)
- **Techniques Used:**
  - SMOTE for training data augmentation
  - Class weighting in loss function
  - Cost-sensitive learning

## Quantitative Analysis

### Performance Across Segments
| Segment | AUC-ROC | Precision | Recall | F1-Score | Sample Size |
|---------|---------|-----------|--------|----------|-------------|
| All Data | 0.953 | 0.921 | 0.879 | 0.899 | 500,000 |
| New Customers | 0.912 | 0.865 | 0.812 | 0.838 | 50,000 |
| High Amount (>$1,000) | 0.968 | 0.945 | 0.905 | 0.925 | 25,000 |
| International | 0.941 | 0.908 | 0.861 | 0.884 | 75,000 |
| Online Transactions | 0.958 | 0.928 | 0.891 | 0.909 | 300,000 |

### Confidence Calibration
- **Expected Calibration Error:** 0.012 (well-calibrated)
- **Brier Score:** 0.018 (excellent)
- **Reliability Diagram:** Shows good alignment between predicted probabilities and actual outcomes

### Uncertainty Quantification
- **Prediction Intervals:** Generated via ensemble variance
- **Confidence Scores:** Provided with each prediction
- **Out-of-Distribution Detection:** Isolation Forest for anomaly detection

## Ethical Considerations

### Bias Analysis
The model was evaluated for potential biases:

1. **Demographic Bias:**
   - No direct demographic features used
   - Indirect bias testing across geographic regions
   - Fairness metrics: Demographic parity difference < 0.05

2. **Geographic Bias:**
   - Performance consistent across regions (max delta AUC: 0.03)
   - No systematic discrimination detected

3. **Customer Segment Bias:**
   - Slightly lower performance for new customers (expected)
   - No unfair treatment of any customer group

### Fairness Metrics
| Metric | Value | Target | Interpretation |
|--------|-------|--------|----------------|
| Demographic Parity | 0.042 | <0.05 | Acceptable |
| Equal Opportunity | 0.038 | <0.05 | Acceptable |
| Predictive Parity | 0.031 | <0.05 | Acceptable |
| Treatment Equality | 0.045 | <0.05 | Acceptable |

### Mitigation Strategies
1. **Regular Bias Audits:** Quarterly fairness assessments
2. **Transparent Decision Making:** SHAP explanations for all high-risk predictions
3. **Human Oversight:** Manual review for borderline cases
4. **Appeal Process:** Clear path for customers to contest decisions

## Caveats and Recommendations

### Known Limitations
1. **Cold Start Problem:** Limited effectiveness for new customers with no history
2. **Concept Drift:** Fraud patterns evolve over time, requiring regular retraining
3. **Adversarial Attacks:** Sophisticated fraudsters may attempt to game the system
4. **Data Quality Dependence:** Performance degrades with poor data quality

### Usage Recommendations
1. **Threshold Selection:** Use 0.5 threshold for balanced approach, adjust based on risk appetite
2. **Monitoring:** Implement continuous performance monitoring and alerting
3. **Human-in-the-Loop:** Maintain human review for high-stakes decisions
4. **Regular Updates:** Retrain model at least quarterly with new data

### Risk Mitigation
1. **False Positives:**
   - Implement graduated response system
   - Provide clear explanations to affected customers
   - Establish appeal process

2. **False Negatives:**
   - Maintain insurance coverage for undetected fraud
   - Implement secondary detection mechanisms
   - Regular manual review of high-value transactions

3. **Model Decay:**
   - Monitor performance metrics daily
   - Automatic retraining triggers
   - A/B testing for new model versions

## Model Architecture

### Technical Details
- **Algorithm:** Gradient Boosting Decision Trees
- **Number of Trees:** 1000 (XGBoost), 1000 (LightGBM)
- **Max Depth:** 6
- **Learning Rate:** 0.01
- **Objective:** binary:logistic
- **Evaluation Metric:** AUC

### Ensemble Strategy
- **Method:** Weighted average of predictions
- **Weights:** XGBoost: 0.6, LightGBM: 0.4
- **Calibration:** Platt scaling for probability calibration

### Feature Importance
Top 10 Most Important Features:
1. **transaction_amount_log** (18.2%) - Log-transformed transaction amount
2. **time_since_last_transaction** (12.5%) - Time since customer's last transaction
3. **customer_avg_amount** (9.8%) - Customer's historical average transaction amount
4. **is_unusual_location** (8.3%) - Transaction from unusual location for customer
5. **transaction_hour** (7.6%) - Hour of day when transaction occurred
6. **merchant_historical_fraud_rate** (6.9%) - Merchant's historical fraud rate
7. **device_type_mobile** (5.4%) - Transaction from mobile device
8. **is_weekend** (4.8%) - Transaction occurred on weekend
9. **currency_USD** (4.2%) - Transaction in USD currency
10. **customer_tx_count_24h** (3.9%) - Customer's transaction count in last 24 hours

## Maintenance

### Monitoring Requirements
- **Performance Monitoring:** Daily AUC, precision, recall tracking
- **Data Drift:** Weekly PSI (Population Stability Index) calculation
- **Concept Drift:** Monthly retraining evaluation
- **Infrastructure:** CPU, memory, latency monitoring

### Update Schedule
- **Minor Updates:** Monthly retraining with new data
- **Major Updates:** Quarterly architecture reviews
- **Emergency Updates:** As needed for significant performance degradation

### Version Control
- **Model Registry:** MLflow for model versioning
- **Artifact Storage:** S3 with version tags
- **Experiment Tracking:** All training runs logged with hyperparameters and metrics

## Feedback and Reporting

### Issue Reporting
- **Email:** model-feedback@yourcompany.com
- **Issue Tracker:** https://github.com/yourcompany/fraud-detection/issues
- **Priority Levels:** P0 (Critical) to P3 (Minor)

### Performance Reporting
- **Frequency:** Monthly performance reports
- **Metrics:** All metrics from this model card
- **Distribution:** Internal stakeholders only

### Regulatory Compliance
- **GDPR:** Right to explanation implemented via SHAP
- **CCPA:** Data deletion and opt-out mechanisms
- **PCI DSS:** Secure handling of payment data
- **SOC 2:** Security and privacy controls

## Appendices

### A. Training Hyperparameters
```yaml
xgboost:
  objective: "binary:logistic"
  eval_metric: "auc"
  learning_rate: 0.01
  max_depth: 6
  min_child_weight: 1
  subsample: 0.8
  colsample_bytree: 0.8
  n_estimators: 1000
  scale_pos_weight: 10
  random_state: 42

lightgbm:
  objective: "binary"
  metric: "auc"
  learning_rate: 0.01
  num_leaves: 31
  max_depth: -1
  min_child_samples: 20
  subsample: 0.8
  colsample_bytree: 0.8
  n_estimators: 1000
  scale_pos_weight: 10
  random_state: 42