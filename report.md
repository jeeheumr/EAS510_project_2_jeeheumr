# Forecasting Vehicle Fuel Economy Through ML

**Jake Rah · EAS 510 · Fall 2026**

## Abstract
For this project, I trained several machine learning models to predict fuel efficiency. The goal was to predict the Environmental Protection Agency’s (EPA) combined fuel economy of conventional gasoline-powered vehicles. I used a dataset with 43,567 records gathered from FuelEconomy.gov. For feature sets, I experimented with using just engine displacement and the number of cylinders as well as adding year, vehicle type, transmission type, drivetrain, fuel type, and three different features about car technologies to the previous set of features. For the actual regression tasks, I tried a baseline model that always predicts the mean of the training data, linear regression, decision trees, and two different multilayer perceptrons (MLPs). For the regression tasks, feature set with additional features led to an improvement in the metric of mean absolute error (MAE) by anywhere from 0.82 to 1.03 miles per gallon (MPG). The winner was a two-layer MLP with an MAE of 0.9886 MPG and root mean squared error (RMSE) of 1.3397 MPG. The second-best tree model resulted in an MAE of 1.0410 MPG. The worst performer was the baseline model (just predicting the mean of the training data) with an MAE of 3.8085 MPG. As an interesting note, there are two different 1995 Honda Civics in the dataset with identical feature values that are rated differently by five MPG. More research would need to be done to determine whether more features would predict future model years well.

## Introduction 

A 1995 Honda Civic and a 1995 Civic HB VX in the EPA catalog both have 1.5-liter, four-cylinder engines. Their combined fuel economy ratings are 38 and 43 MPG. This difference raises a practical question. How much can engine specifications tell us about fuel economy, and how much do other vehicle characteristics add? I addressed this question through two comparisons. First, I kept the regression method fixed and compared engine-only inputs with an expanded feature set. Second, I kept the feature set fixed and compared regression methods. This design helped separate the benefit of additional vehicle information from the benefit of a more flexible model. The target was the published EPA combined MPG rating. Actual fuel economy experienced by a driver can also depend on driving conditions and behavior, which were outside this dataset. The results showed that adding vehicle characteristics reduced average prediction error for every regression method tested. However, the two Civic records also illustrate a limit of the selected features. Their recorded inputs were identical even though their ratings differed.

## Background and related work 

Predicting fuel economy from vehicle attributes is an established regression problem. The UCI Auto MPG dataset contains 398 observations with a city-cycle MPG target. Its predictors include displacement, cylinder count, horsepower, weight, and model year [1]. Quinlan also investigated combining model-based predictions with information from similar observations [2]. This project used the larger DOE/EPA dataset, a combined MPG target, and a filtered gasoline-vehicle cohort. These differences limit direct comparisons with results from UCI Auto MPG. My contribution was to compare two feature sets and several regression methods using the same vehicle partitions and evaluation metrics. The methods represent different relationships between inputs and predictions. Linear regression adds the estimated effects of numerical and encoded categorical features. A decision tree divides vehicles into groups using rules such as engine-displacement thresholds. A neural network can learn more complex combinations of inputs. I used scikit-learn implementations for these methods and the training-mean baseline [3].

## Data and feature construction

The data was downloaded from FuelEconomy.gov [4]. The FuelEconomy.gov data is sourced from vehicle testing performed by manufacturers and overseen by the EPA. Each row represents a vehicle configuration in the catalog. I gave each eligible record equal weight when calculating model errors, so the results describe performance across the records included in this study. The number of rows is 50,647 and there are 84 columns. Each model name may appear in different years for different trim levels. This data set is un-weighted with respect to sales and miles driven. This means the generated statistics will not tell us the error rate per mile driven in the United States. The full CSV is retained locally and excluded from Git. The repository includes a 2,000-record sample and records the full snapshot's SHA-256 checksum and inspection date in the data audit. The exact download date was not recorded. The board at the California Air Resources Board catalogs this data as being from FuelEconomy.gov and as being in the public domain available for any use without restriction [5]. The bundled sample contains 1,600 training records and 400 test records. The README explains how to run the sample and obtain the full dataset. [Approved proposal](docs/project_proposal.pdf) · [Acquisition and setup](README.md)

**Table 1. Records retained after each fuel eligibility check in the full dataset.**

| Processing stage, applied in order | Records retained |
|---|---:|
| Original vehicle CSV | 50,647 |
| Primary fuel is regular, midgrade, or premium gasoline | 47,532 |
| Secondary fuel field is empty | 45,502 |
| Alternative-technology field is empty | 43,567 |

[Source for Table 1: full-data audit](results/full/data_audit.json)

The restrictions keep the target and predictors comparable across the study population. Gasoline can be the primary fuel in a vehicle with another fuel option, which explains the separate secondary-fuel check. The last filter removes records explicitly designated as alternative technology, including hybrids that otherwise satisfy the fuel checks. Across the three filters, 7,080 records were excluded. I used trimmed field values to apply these rules. Conclusions are limited to records that met these operational definitions. The target was `comb08`, the combined MPG rating for the primary fuel [6]. Feature Set A contained engine displacement in liters and cylinder count. Set B retained both and added model year, EPA vehicle class, drivetrain, transmission, primary fuel grade, turbocharger indicator, supercharger indicator, and stop-start indicator. The vehicle-class field distinguishes categories such as subcompact cars. Vehicles in the same class can still differ in weight. I excluded vehicle ID, make, and model from the predictor matrix, along with other MPG ratings and variables computed from fuel economy. ID was useful for verifying the split, and make and model were useful later for identifying large errors. Missingness required two separate checks. The initial audit counted empty strings and found no invalid targets or duplicate or missing IDs in the filtered cohort. Numerical parsing subsequently exposed two displacement values and three cylinder values encoded as the literal string `NA`. Treating those markers as missing preserved the affected records. For the expanded inputs, the audit found 33,623 blank turbocharger entries, 42,625 blank supercharger entries, and 29,838 blank stop-start entries. Missing technology fields were encoded as `Not reported`. A blank field alone provides insufficient evidence that the vehicle lacked the equipment. The large counts also mean that any predictive association with this category may reflect documentation practices.

## Methodology ### 

Data splitting and validation After filtering, the dataset contained 43,567 records. I reserved 20%, or 8,714 records, for the final test and used the remaining 34,853 for model development. Within the training partition, I used shuffled five-fold cross-validation. Each model learned from four folds and predicted MPG for the fifth. I repeated this process until each fold had been used for validation. All candidates used the same saved assignments. Both the train/test split and the validation folds used seed 42. [Saved split and fold assignments](results/full/split_assignments.csv) 

### Preprocessing 

For each fold, I fitted numerical median imputation and standardization using only the fitting records. I then applied those transformations to the validation records. This prevented validation data from affecting the preprocessing statistics. Categorical features were one-hot encoded. Missing categorical values were represented as `Not reported`, and the encoder accepted previously unseen categories at prediction time. After model selection, I refitted the pipelines on the training partition and evaluated them on the held-out test records. 

### Models and settings 

The baseline predicted the mean MPG of the fitting records for every vehicle. It provided a reference for measuring the value of vehicle-specific information. Linear regression provided an additive model and numerical coefficients that could be interpreted in the original feature units. For each feature set, I tested decision trees with maximum depths of 3, 5, 8, and 12 and minimum leaf sizes of 10, 25, and 50. This produced 24 configurations across both feature sets and 120 cross-validation fits. The MLP comparison used one hidden layer of 32 units and two hidden layers of 32 and 16 units. Both used ReLU activation, Adam optimization, an initial learning rate of 0.001, seed 42, and a maximum of 300 epochs. Early stopping used an internal validation subset containing 10% of the records supplied to each fit and a patience setting of 15 epochs [7]. The internal R² score helped determine when training should stop. The separate outer-fold MAE helped determine which completed architecture predicted MPG most accurately. [Tree configurations](src/tree_cv.py) · [MLP configurations](src/mlp.py) 

### Evaluation metrics 

I selected model settings using mean validation MAE across the five folds. MAE measures the average absolute difference between predicted and published MPG. For example, predicting 28 MPG for a vehicle rated at 30 MPG gives an absolute error of 2 MPG. I also reported RMSE, which gives larger errors more weight. Both metrics are expressed in MPG, and lower values indicate better predictions. The reported standard deviations describe variation across the five fold scores using `ddof=0`. Because the training subsets overlap, these values should be interpreted as descriptive measures of fold-to-fold variation. I fixed the model configurations before evaluating the held-out test partition. The model selected by cross-validation remained the selected model for the final analysis. [Split configuration](config.py) · [Final evaluation](src/final.py)

## Results
### Cross-validation and model selection

Table 2 reports training-partition cross-validation for the baseline, both linear models, the best tree for each feature set, and both neural-network architectures. Adding the expanded features to linear regression reduced validation MAE by 0.8197 MPG, about 35%. The broader specifications therefore helped even under an additive model. The engine-only tree also improved on the engine-only linear model, showing that the two engine variables contained some structure the additive fit did not capture.

**Table 2. Five-fold cross-validation on the full training partition. Each cell gives the mean ± SD across folds in MPG. Lower is better.**

| Model | Set | MAE | RMSE |
|---|---|---:|---:|
| Mean baseline | — | 3.8156 ± 0.0247 | 4.8706 ± 0.0357 |
| Linear | A | 2.3479 ± 0.0039 | 3.0617 ± 0.0187 |
| Linear | B | 1.5283 ± 0.0107 | 2.0878 ± 0.0210 |
| Tree | A | 1.8951 ± 0.0127 | 2.4921 ± 0.0062 |
| Tree | B | 1.0808 ± 0.0147 | 1.4661 ± 0.0250 |
| MLP (32) | A | 2.0507 ± 0.0117 | 2.6440 ± 0.0054 |
| MLP (32, 16) | A | 2.0438 ± 0.0117 | 2.6601 ± 0.0319 |
| MLP (32) | B | 1.1090 ± 0.0110 | 1.5051 ± 0.0078 |
| MLP (32, 16) | B | **1.0229 ± 0.0129** | **1.3985 ± 0.0111** |
[Baseline results](results/full/baseline_cv_summary.csv) · [Linear results](results/full/linear_cv_summary.csv) · [Selected tree settings](results/full/tree_cv_best.csv) · [MLP comparison](results/full/mlp_cv_summary.csv)

For both feature sets, mean validation MAE favored a maximum depth of 12 and a minimum of 10 records per leaf. Holding leaf size at 10 clarifies the tradeoff. For Set B, increasing depth from 3 to 5, 8, and 12 reduced validation MAE from 1.9562 to 1.6473, 1.3505, and 1.0808 MPG. Training MAE over the same sequence fell from 1.9518 to 1.6344, 1.3132, and 1.0009. The widening training advantage indicates greater flexibility, but validation error continued to improve across the tested depths. Set A gained much less from the final depth increase. Its validation MAE moved from 1.9058 at depth 8 to 1.8951 at depth 12. [All tree settings and training errors](results/full/tree_cv_summary.csv) Adding a second neural-network layer had a different effect depending on the inputs. On Set B, mean validation MAE fell from 1.1090 to 1.0229 MPG. On Set A it moved only from 2.0507 to 2.0438, and RMSE actually increased from 2.6440 to 2.6601. The single-layer Set A fit also reached the 300-epoch limit on folds 3 and 5. I kept those scores in the comparison. The extra layer offered little benefit with engine-only information, and the engine-only tree remained the better choice on those inputs. The expanded two-layer MLP had the lowest validation MAE overall. [Fold scores and epochs](results/full/mlp_cv_folds.csv)

### Final evaluation on 8,714 held-out records

**Table 3. Fixed configurations evaluated on the full test partition of 8,714 records. Errors are in MPG. Lower is better.**

| Model | Set | Test MAE | Test RMSE |
|---|---|---:|---:|
| Mean baseline | — | 3.8085 | 4.8565 |
| Linear | A | 2.3306 | 3.0331 |
| Linear | B | 1.5039 | 2.0404 |
| Tree | A | 1.8603 | 2.4472 |
| Tree | B | 1.0410 | 1.4175 |
| MLP (32, 16) | A | 2.0173 | 2.6226 |
| MLP (32, 16) | B | **0.9886** | **1.3397** |

The selected MLP reduced MAE by 2.82 MPG, or 74.0%, relative to the mean baseline. Moving from A to B reduced MAE by 0.8267 MPG for linear regression, 0.8193 MPG for the tree, and 1.0288 MPG for the MLP. These differences use the saved metrics before rounding. By comparison, switching from the expanded tree to the expanded MLP reduced test MAE by 0.0525 MPG. Even the smallest gain from expanding the features was more than fifteen times the observed gain from switching between those two models on Set B. [Held-out metrics](results/full/heldout_metrics.csv)

### Interpreting the expanded linear model and tree

**Table 4. Numerical coefficients for Linear B, fitted to the full training partition.**

The last column gives the predicted MPG change for a one-unit increase with the other inputs fixed.

| Feature | Training SD | MPG per training SD | MPG per original unit |
|---|---:|---:|---:|
| Engine displacement (liters) | 1.3225 | −1.9753 | −1.4937 |
| Cylinder count | 1.7745 | −1.0729 | −0.6046 |
| Model year | 12.7235 | +0.9297 | +0.0731 |

Of these three numerical features, displacement had the largest absolute coefficient when each was expressed in training standard deviations. Holding the other encoded inputs fixed, one additional liter of displacement corresponded to a 1.4937 MPG decrease in predicted fuel economy. One additional cylinder corresponded to a 0.6046 MPG decrease, and a one-year increase in model year corresponded to a 0.0731 MPG increase. These are conditional changes in the fitted prediction. Because engines with greater displacement often also have more cylinders, a one-liter contrast at fixed cylinder count answers a narrower question than comparing all small and large engines. The proposal anticipated named reference categories. The implemented encoder retained all category levels alongside an intercept, so an individual categorical coefficient has no single omitted reference level. I restricted this interpretation to the three numerical slopes. [Numerical coefficients](results/full/linear_b_numeric_coefficients.csv) The fitted Tree B split its 34,853 training records first at approximately 2.55 liters of displacement. On the smaller-engine side, comprising 14,819 records, the next split was at 1.75 liters. On the larger-engine side, comprising 20,034 records, the next split was at 3.85 liters. Displacement thus organized the upper part of the tree even though the expanded model also had access to drivetrain, transmission, and year. These thresholds describe decisions in this particular fit. They do not establish physical cutoffs at which changing engine size produces a sudden change in fuel economy. [Top tree splits](results/full/tree_b_top_splits.csv)

### Held-out prediction errors

![Held-out actual MPG on the horizontal axis and predicted MPG on the vertical axis, with the five largest errors circled below the equality line.](results/full/mlp_b_actual_vs_predicted.png)

**Figure 1.** Published versus predicted combined MPG for MLP B on all 8,714 held-out records. The dashed diagonal indicates exact predictions. The five largest absolute errors are circled, with some points nearly overlapping. The average error summarizes performance across the test set. I also examined individual predictions to identify cases where the model missed by much more than that average. Of the 8,714 test predictions, 5,374 (61.7%) were within one MPG of the published rating. The largest error occurred for the 1992 Honda Civic HB VX, rated at 43 MPG but predicted at 29.54 MPG. Its absolute error was 13.46 MPG. The other four largest errors were underpredictions for the 1995 Civic HB VX (13.14 MPG), 1989 Civic CRX HF (11.28 MPG), 1994 Civic (8.25 MPG), and 1995 Civic (8.14 MPG). These examples describe the largest observed misses. Establishing a broader pattern for Honda vehicles or high-MPG vehicles would require examining those groups systematically. [Five largest absolute errors](results/full/heldout_mlp_b_top5.csv)

The 1995 Civic HB VX (ID 11703) and the 1995 Civic (ID 11698) both have a 1.5-liter four-cylinder engine, front-wheel drive, a five-speed manual transmission, the same vehicle class and fuel grade, and the same recorded technology indicators. Their Set B input vectors are identical, but their published MPG ratings differ by five, 43 vs. 38. The model’s predictions, 29.86 MPG for both cars, do not capture this difference, because there is nothing in the car’s specifications that are actually different (i.e., not omitted) and fed into the model. Any deterministic model given exactly the same inputs will predict the same thing for both cars, so additional training epochs will not be able to identify a difference. We can’t tell from the data which unrecorded difference(s) affect MPG.

![Held-out residuals against predicted MPG. The five highlighted records have positive residuals above the dashed zero line.](results/full/mlp_b_residuals.png)

**Figure 2.**
Residual versus predicted MPG for MLP B on the same test records. Residual equals actual minus predicted MPG. The highlighted underpredictions lie above zero. The diagonal bands follow from the integer-valued target. For a given published MPG, each additional predicted MPG lowers the residual by one.

The mean signed residual was −0.067 MPG. Predictions were slightly high on average even though the five largest misses were all underpredictions. Those errors can coexist because positive and negative residuals cancel in a signed average. MAE and RMSE count the large misses regardless of direction. Figure 2 shows which side of zero they occupy, and the underlying records identify the vehicles responsible. [Held-out predictions and residuals](results/full/heldout_mlp_b_predictions.csv)

## Discussion 

The best-performing method depended on the available features. With engine displacement and cylinder count alone, the decision tree had the lowest MAE among the tested methods. With the expanded feature set, the two-layer MLP had the lowest MAE, while the expanded tree was close. The expanded tree provides rules that can be inspected, including its early splits on engine displacement. The expanded MLP achieved a slightly smaller average absolute error. The practical importance of that difference depends on how much a user values predictive accuracy and model interpretability. Across all three regression methods, adding vehicle specifications produced a larger improvement than switching from the expanded tree to the expanded MLP. However, the Civic pair shows that the expanded feature set still leaves some meaningful vehicle differences unrepresented.

### Limits and next steps 
The random split evaluates predictions for records drawn from the same catalog population. Related models, trims, and adjacent model years may appear in both training and test data. Performance on future model years would require a time-based evaluation, while performance on unfamiliar vehicle families would require keeping related records together when forming the partitions. I tested the expanded features as a group. To examine the contribution of the technology indicators, a future experiment could compare all ten inputs with a version that removes only those three indicators. Both versions would use the same development folds. Only two MLP architectures and one random seed were evaluated. The observed scores therefore describe the tested configurations. Further architecture or seed comparisons could show how sensitive the results are to those choices. Because the current test results have already been examined, further model development would require a new evaluation plan.

### Reproducing the full experiment and the sample

The bundled sample contains 1,600 training records and 400 test records selected separately from the original partitions using seed 42. Running `python main.py` fits the seven fixed configurations on this smaller dataset. Sample MAE was 3.7142 MPG for the baseline and 1.3704 MPG for MLP B. The default run demonstrates loading, preprocessing, fitting, and evaluation without a separate download. The sample trains on fewer examples and evaluates a different mix of test vehicles. The figures and conclusions in this report use the full experiment, available through `python main.py --full` with the matching source snapshot. The coefficient and tree summaries can be regenerated with `python -m src.model_describe`. [Sample results](results/sample/metrics.csv) · [Run instructions](README.md) 

## Conclusion 

Broader vehicle specifications improved held-out MPG predictions for every regression method tested. The expanded MLP achieved the lowest MAE, while the expanded tree came within about five hundredths of an MPG and supplied interpretable engine-size splits. Across the three fitted methods, expanding the inputs reduced average absolute error by roughly 0.8 to 1.0 MPG. The two 1995 Civics illustrate the limit of those gains. Distinguishing their different ratings would require a feature that distinguishes the vehicles themselves.

## References
1. Quinlan, R. (1993). *Auto MPG* [Dataset]. UCI Machine Learning Repository. DOI 10.24432/C5859H. [Dataset record](https://archive.ics.uci.edu/dataset/9/auto%2Bmpg)
2. Quinlan, J. R. (1993). Combining instance-based and model-based learning. *Proceedings of the Tenth International Conference on Machine Learning*, 236–243. DOI 10.1016/B978-1-55860-307-3.50037-X. [Proceedings record](https://mlanthology.org/icml/1993/quinlan1993icml-combining/)
3. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830. [Article](https://www.jmlr.org/papers/v12/pedregosa11a.html)
4. U.S. Department of Energy and U.S. Environmental Protection Agency. (n.d.). *Download fuel economy data*. FuelEconomy.gov. [Vehicle data](https://www.fueleconomy.gov/feg/download.shtml)
5. California Air Resources Board. (n.d.). *Vehicle fuel economy*. California Open Data. [Dataset and rights metadata](https://data.ca.gov/@california-air-resources-board/vehicle-fuel-economy)
6. U.S. Department of Energy and U.S. Environmental Protection Agency. (n.d.). *Fuel economy web services*. FuelEconomy.gov. [Vehicle field definitions](https://www.fueleconomy.gov/feg/ws/index.shtml)
7. Scikit-learn developers. (n.d.). *MLPRegressor* (version 1.6.1). [Estimator documentation](https://scikit-learn.org/1.6/modules/generated/sklearn.neural_network.MLPRegressor.html)

## Contributions and AI Assistance
I performed the experimentation described in my proposal (feature-set comparison) and added an experiment with neural-network after getting feedback from my instructor. For each of the models I executed the script to interpret the results and obtained the coefficients and splits of the model (by executing the interpretation script on the objects resulting from predict). I checked if I have correct numbers of audit and splits and made sure that reglining got correct fold and summary objects after I reorganized the code (and it saved them). I created some diagnostic figures from the predictions on the hold-out data. Lastly, besides actually executing and running the code that performs the functions listed in the preprocessing, evaluation, plotting, and sample-run sections, I used ChatGPT to make sure I’m doing the right things, debugging my code, writing README and report (with revisions), looking up references, and ChatGPT’s interpretations of model outputs.
