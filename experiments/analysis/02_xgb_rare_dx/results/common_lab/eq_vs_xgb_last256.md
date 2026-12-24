# Common lab codes at 1 day: XGBoost (_last256) vs EQ

XGBoost on 150,000 held-out panel rows; EQ = its held-out panel metrics on all rows at this horizon (same panel and labels, not the same row subset; unpaired). `weak` = lowest EQ-AUROC third on tuning.

| group | codes | AUROC EQ / XGB | ΔAUROC (XGB − EQ) | codes XGB better by > 2 SE | AUPRC EQ / XGB |
|---|---|---|---|---|---|
| weak | 20 | 0.818 / 0.816 | -0.003 | 7 better / 8 worse | 0.144 / 0.183 |
| rest | 10 | 0.961 / 0.953 | -0.008 | 1 better / 6 worse | 0.677 / 0.673 |
| all | 30 | 0.866 / 0.861 | -0.005 | 8 better / 14 worse | 0.322 / 0.346 |

| code | group | prevalence | n+ (XGB rows) | AUROC EQ / XGB | AUPRC EQ / XGB |
|---|---|---|---|---|---|
| RESULT//50983//mEq/L//value_[138.0,139.0) | weak | 7.2% | 10,854 | 0.734 / 0.739 | 0.152 / 0.196 |
| RESULT//50983//mEq/L//value_[142.0,143.0) | weak | 4.9% | 7,396 | 0.750 / 0.761 | 0.109 / 0.140 |
| RESULT//51248//pg//value_[27.9,28.8) | weak | 5.8% | 8,705 | 0.761 / 0.886 | 0.129 / 0.343 |
| RESULT//51006//mg/dL//value_[13.0,16.0) | weak | 9.4% | 14,041 | 0.763 / 0.799 | 0.210 / 0.302 |
| RESULT//51221//%//value_[33.2,35.3) | weak | 7.2% | 10,859 | 0.763 / 0.806 | 0.168 / 0.220 |
| RESULT//50893//mg/dL//value_[9.4,9.7) | weak | 4.2% | 6,344 | 0.786 / 0.820 | 0.131 / 0.192 |
| RESULT//50882//mEq/L//value_[20.0,22.0) | weak | 6.5% | 9,728 | 0.826 / 0.861 | 0.224 / 0.344 |
| RESULT//50878//IU/L//value_[31.0,39.0) | weak | 2.1% | 3,202 | 0.829 / 0.832 | 0.078 / 0.158 |
| RESULT//50885//mg/dL//value_[0.5,0.6) | weak | 1.9% | 2,825 | 0.834 / 0.837 | 0.082 / 0.126 |
| RESULT//51244//%//value_[10.5,14.0) | weak | 1.2% | 1,792 | 0.837 / 0.790 | 0.065 / 0.061 |
| RESULT//50861//IU/L//value_[29.0,37.0) | weak | 1.8% | 2,718 | 0.839 / 0.855 | 0.077 / 0.171 |
| RESULT//50885//mg/dL//value_[0.3,0.4) | weak | 2.4% | 3,611 | 0.841 / 0.849 | 0.122 / 0.189 |
| RESULT//50862//g/dL//value_[3.4,3.6) | weak | 0.9% | 1,369 | 0.843 / 0.833 | 0.045 / 0.076 |
| RESULT//51200//%//value_[0.3,0.7) | weak | 1.1% | 1,660 | 0.845 / 0.791 | 0.072 / 0.093 |
| RESULT//51146//%//value_[0.5,0.6) | weak | 1.0% | 1,432 | 0.847 / 0.779 | 0.081 / 0.049 |
| RESULT//51478//mg/dL | weak | 8.3% | 12,437 | 0.849 / 0.798 | 0.522 / 0.379 |
| RESULT//51254//%//value_[7.5,8.5) | weak | 1.0% | 1,511 | 0.851 / 0.781 | 0.071 / 0.056 |
| SPECIMEN_COLLECTED//51244//ROUTINE | weak | 3.4% | 5,086 | 0.855 / 0.825 | 0.236 / 0.241 |
| SPECIMEN_COLLECTED//51146//ROUTINE | weak | 3.4% | 5,086 | 0.855 / 0.825 | 0.237 / 0.241 |
| RESULT//50862//g/dL//value_[3.9,4.1) | weak | 0.8% | 1,208 | 0.863 / 0.844 | 0.066 / 0.077 |
| SPECIMEN_COLLECTED//50893//STAT | rest | 22.2% | 33,273 | 0.868 / 0.866 | 0.625 / 0.628 |
| SPECIMEN_COLLECTED//50879//STAT | rest | 0.2% | 251 | 0.943 / 0.888 | 0.207 / 0.101 |
| 220045//bpm//value_[80.0,85.0) | rest | 13.1% | 19,689 | 0.955 / 0.967 | 0.677 / 0.778 |
| 220047//bpm//value_[60.0,inf) | rest | 7.3% | 10,932 | 0.957 / 0.959 | 0.601 / 0.634 |
| 227346//UNK//value_[0.0,15.0) | rest | 11.0% | 16,518 | 0.969 / 0.966 | 0.743 / 0.735 |
| RESULT//50879//UNK | rest | 0.5% | 712 | 0.976 / 0.953 | 0.524 / 0.522 |
| 220210//insp/min//value_[19.0,21.0) | rest | 17.4% | 26,149 | 0.977 / 0.976 | 0.853 / 0.862 |
| 225210//UNK//value_[1.0,inf) | rest | 5.4% | 8,115 | 0.983 / 0.977 | 0.725 / 0.686 |
| 227951//UNK | rest | 5.7% | 8,612 | 0.989 / 0.985 | 0.895 / 0.886 |
| 224865//UNK | rest | 6.1% | 9,185 | 0.992 / 0.989 | 0.919 / 0.901 |
