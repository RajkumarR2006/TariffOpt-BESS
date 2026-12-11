# Decision-Aligned Peak-Aware Forecasting and Rolling-Horizon Linear Programming for Commercial PV-BESS Energy Management Under TNERC Time-of-Day Tariffs

## Abstract

Commercial buildings billed under Time-of-Day (ToD) energy tariffs and monthly Maximum Demand (MD) ratchets face an asymmetric penalty structure: under-predicting demand during peak windows triggers irreversible monthly kVA demand charges, whereas moderate over-prediction incurs negligible arbitrage loss. This project integrates a Peak-Aware Quantile LightGBM forecaster (q* = 0.75), a 24-hour Rolling-Horizon Linear Program (HiGHS), and a real-time inverter demand-cap guard under TNERC commercial tariffs (Rs 8.93 / Rs 9.40 / Rs 11.75 per kWh + Rs 550/kVA/month). Across full-month 15-minute closed-loop simulations, the proposed system reduces monthly bills by 63.56% in April and 5.30% in November compared to grid-only operation, while outperforming symmetric MSE-driven LP by 4.03% in April.

## 1. Forecasting Metrics (Step 2)

| test_month | model | overall_rmse_kw | overall_mae_kw | peak_rmse_kw | peak_underprediction_pct | peak_mean_bias_kw |
| --- | --- | --- | --- | --- | --- | --- |
| APR | Baseline_MSE_LGBM | 6.213 | 4.525 | 5.831 | 22.08 | 3.512 |
| APR | PeakAware_Quantile_LGBM_q0.75 | 6.278 | 4.692 | 6.035 | 14.69 | 4.133 |
| NOV | Baseline_MSE_LGBM | 14.924 | 12.343 | 15.108 | 13.33 | 11.033 |
| NOV | PeakAware_Quantile_LGBM_q0.75 | 16.511 | 13.701 | 19.44 | 8.23 | 15.795 |

## 2. Closed-Loop Optimization & Billing Results (Step 3)

| month | method | total_cost_inr | energy_cost_inr | demand_cost_inr | peak_grid_kw | peak_grid_kva | total_grid_kwh | peak_window_grid_kwh | pv_curtailed_kwh | pv_self_consumption_pct | eq_full_cycles |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| APR | Baseline A: No BESS | 66763.42 | 55300.28 | 11463.13 | 19.8 | 20.842 | 5565.69 | 1857.22 | 9577.48 | 31.93 | 0.0 |
| APR | Baseline B: Rule-Based | 52114.34 | 40651.21 | 11463.13 | 19.8 | 20.842 | 4511.75 | 0.0 | 8302.97 | 40.99 | 12.3 |
| APR | Baseline C: LP (MSE Fcst) | 25347.83 | 15559.98 | 9787.85 | 16.906 | 17.796 | 1700.13 | 89.5 | 5291.96 | 62.39 | 26.31 |
| APR | Proposed: LP (Peak-Aware) | 24326.17 | 15509.91 | 8816.26 | 15.228 | 16.03 | 1697.67 | 78.75 | 5279.2 | 62.48 | 26.37 |
| APR | Oracle: LP (Perfect Fcst) | 20056.18 | 12251.06 | 7805.12 | 13.482 | 14.191 | 1283.36 | 239.39 | 4768.88 | 66.1 | 28.76 |
| NOV | Baseline A: No BESS | 305568.66 | 257212.53 | 48356.13 | 83.524 | 87.92 | 25698.4 | 8565.57 | 498.77 | 95.35 | 0.0 |
| NOV | Baseline B: Rule-Based | 291568.31 | 244978.81 | 46589.5 | 80.473 | 84.708 | 25693.57 | 4242.66 | 89.14 | 99.17 | 28.28 |
| NOV | Baseline C: LP (MSE Fcst) | 289510.9 | 244190.41 | 45320.49 | 78.281 | 82.401 | 25986.31 | 2626.37 | 194.71 | 98.18 | 40.25 |
| NOV | Proposed: LP (Peak-Aware) | 289367.89 | 244047.4 | 45320.49 | 78.281 | 82.401 | 25979.61 | 2600.48 | 186.98 | 98.26 | 40.31 |
| NOV | Oracle: LP (Perfect Fcst) | 286128.6 | 246749.74 | 39378.86 | 68.018 | 71.598 | 25803.36 | 4024.25 | 0.0 | 100.0 | 34.68 |

## 3. Forecast-Error Stress Test Sensitivity (Step 4)

| month | scenario | peak_load_bias_pct | pv_bias_pct | total_cost_inr | energy_cost_inr | demand_cost_inr | peak_grid_kw | peak_grid_kva | total_grid_kwh | peak_window_grid_kwh | pv_curtailed_kwh | pv_self_consumption_pct | eq_full_cycles |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| APR | 0. Oracle (0% Error) | 0 | 0 | 20056.18 | 12251.06 | 7805.12 | 13.482 | 14.191 | 1283.36 | 239.39 | 4768.88 | 66.1 | 28.76 |
| APR | 1. Peak Load Under-Fcst (-15%) | -15 | 0 | 20386.56 | 12331.54 | 8055.02 | 13.913 | 14.645 | 1336.89 | 118.89 | 4842.03 | 65.58 | 28.22 |
| APR | 2. Peak Load Under-Fcst (-30%) | -30 | 0 | 21604.33 | 13426.28 | 8178.04 | 14.126 | 14.869 | 1447.63 | 158.5 | 4971.85 | 64.66 | 27.38 |
| APR | 3. Peak Load Over-Fcst (+15%) | 15 | 0 | 20206.65 | 12426.73 | 7779.92 | 13.438 | 14.145 | 1317.33 | 192.34 | 4805.7 | 65.84 | 28.52 |
| APR | 4. Peak Load Over-Fcst (+30%) | 30 | 0 | 20651.76 | 12896.46 | 7755.29 | 13.396 | 14.101 | 1377.89 | 162.38 | 4871.45 | 65.38 | 28.14 |
| APR | 5. PV Over-Fcst (+25%) | 0 | 25 | 27284.7 | 19309.28 | 7975.42 | 13.776 | 14.501 | 2088.98 | 166.64 | 5657.9 | 59.79 | 24.12 |
| NOV | 0. Oracle (0% Error) | 0 | 0 | 286128.6 | 246749.74 | 39378.86 | 68.018 | 71.598 | 25803.36 | 4024.25 | 0.0 | 100.0 | 34.68 |
| NOV | 1. Peak Load Under-Fcst (-15%) | -15 | 0 | 283621.72 | 243572.48 | 40049.24 | 69.176 | 72.817 | 25856.6 | 2768.22 | 0.0 | 100.0 | 39.69 |
| NOV | 2. Peak Load Under-Fcst (-30%) | -30 | 0 | 285510.32 | 245770.62 | 39739.7 | 68.641 | 72.254 | 25780.22 | 3755.0 | 0.0 | 100.0 | 34.22 |
| NOV | 3. Peak Load Over-Fcst (+15%) | 15 | 0 | 285876.12 | 245999.19 | 39876.93 | 68.878 | 72.504 | 25893.58 | 3458.29 | 93.29 | 99.13 | 35.81 |
| NOV | 4. Peak Load Over-Fcst (+30%) | 30 | 0 | 285785.87 | 244945.51 | 40840.36 | 70.542 | 74.255 | 25941.25 | 2954.08 | 148.5 | 98.61 | 37.88 |
| NOV | 5. PV Over-Fcst (+25%) | 0 | 25 | 284935.06 | 245240.36 | 39694.7 | 68.564 | 72.172 | 25811.22 | 3393.06 | 0.4 | 100.0 | 35.97 |

## 4. Conclusion

Aligning machine learning loss functions with downstream optimization economics unlocks substantial bill reductions under TNERC tariffs. Combining asymmetric quantile forecasting (q* = 0.75) with closed-loop rolling LP and real-time inverter protection prevents monthly demand ratchets while maximizing rooftop solar self-consumption.
