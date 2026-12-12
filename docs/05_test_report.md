# 测试报告（自动生成）

- 生成时间：2026-12-12T15:17:34+08:00
- 运行模式：全量（含 MLP 5 折重训）
- 结论：**全部通过**
- unittest：89 个测试，失败/错误 0 个

## 数据完整性

| 检查项 | 结果 | 明细 |
| --- | :---: | --- |
| 训练集形状 | PASS | 2699 行 x 116 列 |
| 测试集形状 | PASS | 1078 行 x 116 列 |
| 目标列 | PASS | target = tested_positive.4 |
| 无缺失值 | PASS | 训练/测试均无 NaN 或 inf |
| id 唯一 | PASS | 训练集与测试集 id 均唯一 |
| 目标为正值 | PASS | min=0.3448 max=30.3046 |

## 基线与线性模型

| 检查项 | 结果 | 明细 |
| --- | :---: | --- |
| 常数基线（预测均值）RMSE | PASS | 6.4305 |
| 复制昨日基线 RMSE | PASS | 1.1003 |
| 线性回归（α=1, top-20 特征）5 折 RMSE | PASS | 1.0534 +/- 0.0383 |

## 提交文件

| 检查项 | 结果 | 明细 |
| --- | :---: | --- |
| submission 行数 | PASS | 1078 行（期望 1078） |
| submission 列名 | PASS | ['id', 'value'] |
| submission id 对齐 | PASS | 与 test.csv 顺序一致 |
| submission 数值有效 | PASS | 范围 [3.7341, 42.2493]，均值 14.7424 |

## MLP 模型（全量）

| 检查项 | 结果 | 明细 |
| --- | :---: | --- |
| MLP 5 折 RMSE | PASS | 1.0249 +/- 0.0364 |
| MLP 优于线性模型 | PASS | 1.0249 < 1.0534 |
| MLP 折外预测 R^2 | PASS | 0.9746 |
| 各折 RMSE | PASS | 1.0772, 1.0251, 1.0518, 0.9827, 0.9878 |

## unittest 原始输出

```text
test_expected_feature_names_order (test_data.DatasetValidationTests.test_expected_feature_names_order) ... ok
test_rejects_duplicate_ids (test_data.DatasetValidationTests.test_rejects_duplicate_ids) ... ok
test_rejects_nan_features (test_data.DatasetValidationTests.test_rejects_nan_features) ... ok
test_rejects_negative_target (test_data.DatasetValidationTests.test_rejects_negative_target) ... ok
test_rejects_one_dimensional_features (test_data.DatasetValidationTests.test_rejects_one_dimensional_features) ... ok
test_rejects_target_of_wrong_length (test_data.DatasetValidationTests.test_rejects_target_of_wrong_length) ... ok
test_dataframe_roundtrip_matches_layout (test_data.LoaderErrorTests.test_dataframe_roundtrip_matches_layout) ... ok
test_missing_file_raises (test_data.LoaderErrorTests.test_missing_file_raises) ... ok
test_non_numeric_column_raises (test_data.LoaderErrorTests.test_non_numeric_column_raises) ... ok
test_test_file_with_target_raises (test_data.LoaderErrorTests.test_test_file_with_target_raises) ... ok
test_wrong_column_count_raises (test_data.LoaderErrorTests.test_wrong_column_count_raises) ... ok
test_wrong_target_column_raises (test_data.LoaderErrorTests.test_wrong_target_column_raises) ... ok
test_feature_names_are_unique (test_data.RealDataTests.test_feature_names_are_unique) ... ok
test_ids_are_unique_and_ordered (test_data.RealDataTests.test_ids_are_unique_and_ordered) ... ok
test_no_missing_values (test_data.RealDataTests.test_no_missing_values) ... ok
test_state_one_hots_sum_to_one (test_data.RealDataTests.test_state_one_hots_sum_to_one) ... ok
test_target_is_the_last_training_column (test_data.RealDataTests.test_target_is_the_last_training_column) ... ok
test_target_values_are_positive_rates (test_data.RealDataTests.test_target_values_are_positive_rates) ... ok
test_test_shape (test_data.RealDataTests.test_test_shape) ... ok
test_train_shape (test_data.RealDataTests.test_train_shape) ... ok
test_train_writes_submission_and_model_card (test_end_to_end.CliTests.test_train_writes_submission_and_model_card) ... ok
test_verify_accepts_a_valid_submission (test_end_to_end.CliTests.test_verify_accepts_a_valid_submission) ... ok
test_verify_rejects_negative_values (test_end_to_end.CliTests.test_verify_rejects_negative_values) ... ok
test_verify_rejects_wrong_row_count (test_end_to_end.CliTests.test_verify_rejects_wrong_row_count) ... ok
test_committed_submission_if_present_is_valid (test_end_to_end.RealDataSkillTests.test_committed_submission_if_present_is_valid) ... ok
test_holdout_rmse_beats_the_constant_baseline (test_end_to_end.RealDataSkillTests.test_holdout_rmse_beats_the_constant_baseline) ... ok
test_predictions_on_the_test_file_are_finite (test_end_to_end.RealDataSkillTests.test_predictions_on_the_test_file_are_finite) ... ok
test_constant_feature_gets_zero_score (test_features.CorrelationSelectorTests.test_constant_feature_gets_zero_score) ... ok
test_constant_target_raises (test_features.CorrelationSelectorTests.test_constant_target_raises) ... ok
test_invalid_k_raises (test_features.CorrelationSelectorTests.test_invalid_k_raises) ... ok
test_k_is_capped_at_number_of_features (test_features.CorrelationSelectorTests.test_k_is_capped_at_number_of_features) ... ok
test_keeps_the_most_correlated_feature (test_features.CorrelationSelectorTests.test_keeps_the_most_correlated_feature) ... ok
test_selected_names_match_indices (test_features.CorrelationSelectorTests.test_selected_names_match_indices) ... ok
test_support_mask (test_features.CorrelationSelectorTests.test_support_mask) ... ok
test_transform_before_fit_raises (test_features.CorrelationSelectorTests.test_transform_before_fit_raises) ... ok
test_constant_column_is_not_divided_by_zero (test_features.StandardScalerTests.test_constant_column_is_not_divided_by_zero) ... ok
test_fit_uses_only_the_given_data (test_features.StandardScalerTests.test_fit_uses_only_the_given_data) ... ok
test_inverse_transform_roundtrip (test_features.StandardScalerTests.test_inverse_transform_roundtrip) ... ok
test_nan_input_raises (test_features.StandardScalerTests.test_nan_input_raises) ... ok
test_transform_before_fit_raises (test_features.StandardScalerTests.test_transform_before_fit_raises) ... ok
test_transform_has_zero_mean_and_unit_variance (test_features.StandardScalerTests.test_transform_has_zero_mean_and_unit_variance) ... ok
test_wrong_number_of_columns_raises (test_features.StandardScalerTests.test_wrong_number_of_columns_raises) ... ok
test_feature_selection_runs (test_metrics.CrossValidationTests.test_feature_selection_runs) ... ok
test_is_deterministic (test_metrics.CrossValidationTests.test_is_deterministic) ... ok
test_linear_problem_is_solved_almost_perfectly (test_metrics.CrossValidationTests.test_linear_problem_is_solved_almost_perfectly) ... ok
test_mismatched_shapes_raise (test_metrics.CrossValidationTests.test_mismatched_shapes_raise) ... ok
test_returns_one_score_per_fold (test_metrics.CrossValidationTests.test_returns_one_score_per_fold) ... ok
test_constant_target_r2_raises (test_metrics.MetricTests.test_constant_target_r2_raises) ... ok
test_empty_input_raises (test_metrics.MetricTests.test_empty_input_raises) ... ok
test_mae_known_value (test_metrics.MetricTests.test_mae_known_value) ... ok
test_nan_raises (test_metrics.MetricTests.test_nan_raises) ... ok
test_r2_of_mean_prediction_is_zero (test_metrics.MetricTests.test_r2_of_mean_prediction_is_zero) ... ok
test_r2_perfect_is_one (test_metrics.MetricTests.test_r2_perfect_is_one) ... ok
test_rmse_known_value (test_metrics.MetricTests.test_rmse_known_value) ... ok
test_rmse_of_perfect_prediction_is_zero (test_metrics.MetricTests.test_rmse_of_perfect_prediction_is_zero) ... ok
test_shape_mismatch_raises (test_metrics.MetricTests.test_shape_mismatch_raises) ... ok
test_different_seeds_give_different_splits (test_metrics.SplitTests.test_different_seeds_give_different_splits) ... ok
test_invalid_ratio_raises (test_metrics.SplitTests.test_invalid_ratio_raises) ... ok
test_kfold_covers_every_row_once (test_metrics.SplitTests.test_kfold_covers_every_row_once) ... ok
test_kfold_invalid_k_raises (test_metrics.SplitTests.test_kfold_invalid_k_raises) ... ok
test_split_is_deterministic_for_a_seed (test_metrics.SplitTests.test_split_is_deterministic_for_a_seed) ... ok
test_split_is_disjoint_and_complete (test_metrics.SplitTests.test_split_is_disjoint_and_complete) ... ok
test_converges_to_the_closed_form_solution (test_model.GradientDescentTests.test_converges_to_the_closed_form_solution) ... ok
test_invalid_hyperparameters_raise (test_model.GradientDescentTests.test_invalid_hyperparameters_raise) ... ok
test_loss_history_decreases (test_model.GradientDescentTests.test_loss_history_decreases) ... ok
test_predict_before_fit_raises (test_model.GradientDescentTests.test_predict_before_fit_raises) ... ok
test_ridge_penalty_changes_the_solution (test_model.GradientDescentTests.test_ridge_penalty_changes_the_solution) ... ok
test_extreme_ridge_pushes_coefficients_towards_zero (test_model.LinearRegressionTests.test_extreme_ridge_pushes_coefficients_towards_zero) ... ok
test_nan_input_raises (test_model.LinearRegressionTests.test_nan_input_raises) ... ok
test_negative_l2_raises (test_model.LinearRegressionTests.test_negative_l2_raises) ... ok
test_no_intercept_model_has_zero_intercept (test_model.LinearRegressionTests.test_no_intercept_model_has_zero_intercept) ... ok
test_predict_before_fit_raises (test_model.LinearRegressionTests.test_predict_before_fit_raises) ... ok
test_predict_with_wrong_feature_count_raises (test_model.LinearRegressionTests.test_predict_with_wrong_feature_count_raises) ... ok
test_predictions_are_exact_on_training_rows (test_model.LinearRegressionTests.test_predictions_are_exact_on_training_rows) ... ok
test_recovers_exact_coefficients_on_noise_free_data (test_model.LinearRegressionTests.test_recovers_exact_coefficients_on_noise_free_data) ... ok
test_ridge_shrinks_the_norm_of_the_coefficients (test_model.LinearRegressionTests.test_ridge_shrinks_the_norm_of_the_coefficients) ... ok
test_single_sample_raises (test_model.LinearRegressionTests.test_single_sample_raises) ... ok
test_invalid_hyperparameters_raise (test_nn.ErrorTests.test_invalid_hyperparameters_raise) ... ok
test_nan_input_raises (test_nn.ErrorTests.test_nan_input_raises) ... ok
test_predict_before_fit_raises (test_nn.ErrorTests.test_predict_before_fit_raises) ... ok
test_too_few_samples_raises (test_nn.ErrorTests.test_too_few_samples_raises) ... ok
test_wrong_prediction_shape_raises (test_nn.ErrorTests.test_wrong_prediction_shape_raises) ... ok
test_different_seeds_differ (test_nn.FittingTests.test_different_seeds_differ) ... ok
test_explicit_validation_set_is_used (test_nn.FittingTests.test_explicit_validation_set_is_used) ... ok
test_history_is_recorded_and_decreasing (test_nn.FittingTests.test_history_is_recorded_and_decreasing) ... ok
test_learns_a_simple_linear_function (test_nn.FittingTests.test_learns_a_simple_linear_function) ... ok
test_same_seed_is_reproducible (test_nn.FittingTests.test_same_seed_is_reproducible) ... ok
test_analytic_bias_gradients_match_finite_differences (test_nn.GradientCheckTests.test_analytic_bias_gradients_match_finite_differences) ... ok
test_analytic_weight_gradients_match_finite_differences (test_nn.GradientCheckTests.test_analytic_weight_gradients_match_finite_differences) ... ok

----------------------------------------------------------------------
Ran 89 tests in 0.541s

OK
```
