# Statistical Test Module - Quick Reference

## 🎯 When to Use Each Test

### Categorical Association
```python
from statistical_test import StatisticalTestContext, ChiSquareTest
context = StatisticalTestContext(ChiSquareTest())
chi2, p = context.execute_test(df, 'col1', 'col2')
```

### Compare 2 Groups (Normally Distributed)
```python
from statistical_test import TTest
context.set_strategy(TTest())
t, p = context.execute_test(df, 'group1', 'group2')
```

### Compare 2 Groups (NOT Normally Distributed)
```python
from statistical_test import MannWhitneyUTest
context.set_strategy(MannWhitneyUTest())
u, p = context.execute_test(df, 'group1', 'group2')
```

### Compare 3+ Groups (Normally Distributed)
```python
from statistical_test import ANOVATest
context.set_strategy(ANOVATest())
f, p = context.execute_test(df, 'col1', 'col2', 'col3')
```

### Compare 3+ Groups (NOT Normally Distributed)
```python
from statistical_test import KruskalTest
context.set_strategy(KruskalTest())
h, p = context.execute_test(df, 'col1', 'col2', 'col3')
```

### Paired/Repeated Measures (Before-After)
```python
from statistical_test import PairedTTest
context.set_strategy(PairedTTest())
t, p = context.execute_test(df, 'before', 'after')
```

### Correlation (Normally Distributed)
```python
from statistical_test import CorrelationTest
context.set_strategy(CorrelationTest())
r, p = context.execute_test(df, 'col1', 'col2', method='pearson')
```

### Correlation (NOT Normally Distributed)
```python
corr, p = context.execute_test(df, 'col1', 'col2', method='spearman')
```

### Test Normality
```python
from statistical_test import AndersonDarlingTest
context.set_strategy(AndersonDarlingTest())
stat, critical = context.execute_test(df, 'column')
```

### Test Equal Variances (2 Groups)
```python
from statistical_test import FTest
context.set_strategy(FTest())
f, p = context.execute_test(df, 'col1', 'col2')
```

### Test Equal Variances (3+ Groups)
```python
from statistical_test import LeveneTest
context.set_strategy(LeveneTest())
stat, p = context.execute_test(df, 'col1', 'col2', 'col3')
```

### Goodness of Fit
```python
from statistical_test import GoodnessOfFitTest
context.set_strategy(GoodnessOfFitTest())
chi2, p = context.execute_test(df, 'col', expected_probs=[0.25, 0.25, 0.5])
```

---

## 📊 Interpretation Guide

### p-value < 0.05
**Reject null hypothesis** → Statistically significant difference/relationship exists

### p-value ≥ 0.05
**Fail to reject null hypothesis** → No significant difference/relationship detected

---

## ✅ Complete Test List

| # | Test | Purpose | Use Case |
|----|------|---------|----------|
| 1 | ChiSquareTest | Categorical association | Gender vs Survived |
| 2 | TTest | 2 group means | Height: M vs F |
| 3 | PairedTTest | 2 paired means | Before/After treatment |
| 4 | TwoTailedTTest | 2-tailed comparison | Detect any difference |
| 5 | ANOVATest | 3+ group means | Salary across regions |
| 6 | MannWhitneyUTest | 2 groups (ranks) | Non-normal data |
| 7 | KruskalTest | 3+ groups (ranks) | Non-normal, 3+ groups |
| 8 | CorrelationTest | Pearson/Spearman | Height vs Weight |
| 9 | FTest | 2 variances | Variance comparison |
| 10 | LeveneTest | 3+ variances | Multiple variance test |
| 11 | AndersonDarlingTest | Normality | Check normal distribution |
| 12 | GoodnessOfFitTest | Distribution fit | Compare observed vs expected |

---

## 🔄 Typical Analysis Workflow

1. **Check Normality**
   ```python
   AndersonDarlingTest.run_test(df, 'column')
   ```

2. **Check Equal Variances**
   ```python
   LeveneTest.run_test(df, 'col1', 'col2')
   ```

3. **Compare Groups**
   - Normal + Equal Vars → `TTest` or `ANOVATest`
   - Non-normal → `MannWhitneyUTest` or `KruskalTest`

4. **Test Correlation**
   - Normal → `CorrelationTest` (Pearson)
   - Non-normal → `CorrelationTest` (Spearman)

---

## 💾 Example: Full Analysis

```python
from statistical_test import *
import pandas as pd

# Load data
df = pd.read_csv('data.csv')

# Initialize context
context = StatisticalTestContext(AndersonDarlingTest())

# Step 1: Check normality
print("Testing Normality...")
context.execute_test(df, 'value_column')

# Step 2: Check equal variances
print("\nTesting Equal Variances...")
context.set_strategy(LeveneTest())
context.execute_test(df, 'group1_col', 'group2_col')

# Step 3: Compare groups (use appropriate test)
print("\nComparing Groups...")
context.set_strategy(TTest())  # or MannWhitneyUTest based on normality
t_stat, p_val = context.execute_test(df, 'group1_col', 'group2_col')

# Interpret results
if p_val < 0.05:
    print("✓ Significant difference found\!")
else:
    print("✗ No significant difference")
```

---

**Version**: Aug 16, 2026  
**Status**: Production Ready ✅
