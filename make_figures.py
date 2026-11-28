"""Create the figures and numbers used in the INF-604 report.

Run from the project folder:  python make_figures.py
It follows the same steps as Bank_Marketing_INF604.ipynb and saves PNG files
in the report_figures folder and the key numbers in report_figures/numbers.txt.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

OUT = 'report_figures'
os.makedirs(OUT, exist_ok=True)
sns.set_theme(style='whitegrid')
BLUE = 'steelblue'
log = open(os.path.join(OUT, 'numbers.txt'), 'w', encoding='utf-8')


def say(*args):
    print(*args)
    print(*args, file=log)


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, name), dpi=150)
    plt.close()


# ---------------------------------------------------------------- load
data = pd.read_csv('bank-additional-full.csv', sep=';')
say('shape', data.shape)
say('missing', data.isna().sum().sum(), 'duplicates', data.duplicated().sum())
say('dtypes', data.dtypes.value_counts().to_dict())

# ---------------------------------------------------------------- unknown values
unknown_cols = ['job', 'marital', 'education', 'default', 'housing', 'loan']
unk = data[unknown_cols].eq('unknown').sum()
unk_pct = (unk / len(data) * 100).round(2)
plt.figure(figsize=(7, 3.6))
sns.barplot(x=unk_pct.values, y=unk_pct.index, color=BLUE)
for i, v in enumerate(unk_pct.values):
    plt.text(v + 0.3, i, f'{v:.2f}%', va='center')
plt.xlabel('Rows with "unknown" (%)')
plt.title('Share of "unknown" Values by Column')
plt.xlim(0, 25)
save('fig01_unknown.png')

# ---------------------------------------------------------------- target and special codes
data['y'] = data['y'].map({'no': 0, 'yes': 1})
data['previously_contacted'] = (data['pdays'] != 999).astype(int)
say('y counts', data['y'].value_counts().to_dict())
say('pdays 999', (data['pdays'] == 999).sum(), 'previously contacted', data['previously_contacted'].sum())
say('duration 0 rows', (data['duration'] == 0).sum())

# ---------------------------------------------------------------- outliers
fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
for ax, col in zip(axes, ['age', 'campaign', 'previous']):
    sns.boxplot(data=data, y=col, ax=ax, color=BLUE)
    ax.set_title(col)
fig.suptitle('Boxplots of Numerical Variables')
save('fig02_boxplots.png')
for col in ['age', 'campaign', 'previous']:
    q1, q3 = data[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    n = ((data[col] < q1 - 1.5 * iqr) | (data[col] > q3 + 1.5 * iqr)).sum()
    say('IQR outliers', col, n, 'bounds', q1 - 1.5 * iqr, q3 + 1.5 * iqr, 'max', data[col].max(), 'min', data[col].min())

# ---------------------------------------------------------------- univariate
plt.figure(figsize=(5, 3.8))
ax = sns.countplot(data=data, x='y', color=BLUE)
for p in ax.patches:
    ax.annotate(f'{int(p.get_height()):,}', (p.get_x() + p.get_width() / 2, p.get_height()),
                ha='center', va='bottom')
plt.title('Term Deposit Subscription')
plt.xlabel('Subscribed (0 = No, 1 = Yes)')
plt.ylim(0, 41000)
save('fig03_target.png')

plt.figure(figsize=(6, 3.8))
sns.histplot(data=data, x='age', bins=25, kde=True, color=BLUE)
plt.title('Distribution of Customer Age')
save('fig04_age_hist.png')
say('age mean', data['age'].mean(), 'median', data['age'].median(), 'skew', data['age'].skew(),
    'min', data['age'].min(), 'max', data['age'].max(), 'q25/75', data['age'].quantile([.25, .75]).tolist())

plt.figure(figsize=(7, 4))
sns.countplot(data=data, y='job', order=data['job'].value_counts().index, color=BLUE)
plt.title('Clients by Job')
save('fig05_job_count.png')
say('job counts', data['job'].value_counts().to_dict())

for col in ['marital', 'education', 'contact', 'month', 'day_of_week', 'poutcome', 'default', 'housing', 'loan']:
    say(col, data[col].value_counts(normalize=True).round(4).to_dict())
say('campaign describe', data['campaign'].describe().round(2).to_dict(), 'skew', data['campaign'].skew())
say('duration describe', data['duration'].describe().round(2).to_dict())

# ---------------------------------------------------------------- bivariate
plt.figure(figsize=(5, 3.8))
sns.boxplot(data=data, x='y', y='age', color=BLUE)
plt.title('Customer Age by Subscription')
plt.xlabel('Subscribed (0 = No, 1 = Yes)')
save('fig06_age_by_y.png')
say('age by y', data.groupby('y')['age'].agg(['mean', 'median']).round(2).to_dict())

job_rate = data.groupby('job')['y'].mean().sort_values(ascending=False) * 100
plt.figure(figsize=(7, 4))
sns.barplot(x=job_rate.values, y=job_rate.index, color=BLUE)
for i, v in enumerate(job_rate.values):
    plt.text(v + 0.4, i, f'{v:.1f}%', va='center', fontsize=8)
plt.title('Subscription Rate by Job')
plt.xlabel('Subscribed (%)')
plt.xlim(0, 37)
save('fig07_job_rate.png')

pout = data.groupby('poutcome')['y'].agg(['count', 'mean'])
pout['mean'] *= 100
say('poutcome', pout.round(2).to_dict())
plt.figure(figsize=(5, 3.8))
sns.barplot(x=pout.index, y=pout['mean'].values, color=BLUE)
for i, v in enumerate(pout['mean'].values):
    plt.text(i, v + 1, f'{v:.1f}%', ha='center')
plt.title('Subscription Rate by Previous Campaign Outcome')
plt.ylabel('Subscribed (%)')
plt.xlabel('poutcome')
plt.ylim(0, 75)
save('fig08_poutcome_rate.png')

contact_rate = data.groupby('contact')['y'].mean() * 100
say('contact rate', contact_rate.round(2).to_dict())
month_order = ['mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec']
month_rate = (data.groupby('month')['y'].mean() * 100).reindex(month_order)
month_n = data['month'].value_counts().reindex(month_order)
say('month rate', month_rate.round(2).to_dict(), 'month n', month_n.to_dict())
edu_rate = data.groupby('education')['y'].mean().sort_values(ascending=False) * 100
say('education rate', edu_rate.round(2).to_dict())
say('previously contacted rate', (data.groupby('previously_contacted')['y'].mean() * 100).round(2).to_dict())
say('default rate', (data.groupby('default')['y'].mean() * 100).round(2).to_dict())

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
sns.barplot(x=contact_rate.index, y=contact_rate.values, color=BLUE, ax=axes[0])
for i, v in enumerate(contact_rate.values):
    axes[0].text(i, v + 0.3, f'{v:.1f}%', ha='center')
axes[0].set_title('Subscription Rate by Contact Type')
axes[0].set_ylabel('Subscribed (%)')
axes[0].set_ylim(0, 20)
sns.barplot(x=month_rate.index, y=month_rate.values, color=BLUE, ax=axes[1])
axes[1].set_title('Subscription Rate by Month')
axes[1].set_ylabel('Subscribed (%)')
save('fig09_contact_month.png')

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
sns.boxplot(data=data, x='y', y='nr.employed', ax=axes[0], color=BLUE)
axes[0].set_title('Number of Employees by Subscription')
axes[0].set_xlabel('Subscribed (0 = No, 1 = Yes)')
sns.boxplot(data=data, x='y', y='euribor3m', ax=axes[1], color=BLUE)
axes[1].set_title('Euribor 3-Month Rate by Subscription')
axes[1].set_xlabel('Subscribed (0 = No, 1 = Yes)')
save('fig10_economic_by_y.png')
say('nr.employed by y', data.groupby('y')['nr.employed'].median().to_dict(),
    'euribor by y', data.groupby('y')['euribor3m'].median().to_dict())

# ---------------------------------------------------------------- correlation
numeric_data = data.select_dtypes(include='number').drop(columns=['previously_contacted', 'pdays', 'duration'])
corr = numeric_data.corr()
plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0, annot_kws={'size': 8})
plt.title('Correlation Matrix')
save('fig11_corr.png')
say('corr with y', corr['y'].round(3).sort_values().to_dict())
for a, b in [('emp.var.rate', 'euribor3m'), ('emp.var.rate', 'nr.employed'), ('euribor3m', 'nr.employed'),
             ('emp.var.rate', 'cons.price.idx'), ('previous', 'campaign')]:
    say('corr', a, b, round(corr.loc[a, b], 3))



# ---------------------------------------------------------------- models
X = data.drop(columns=['pdays', 'duration', 'campaign', 'month', 'day_of_week', 'y'])
y = data['y']
X = pd.get_dummies(X, drop_first=True, dtype=int)
say('X shape', X.shape)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
say('train', X_train.shape, 'test', X_test.shape, 'train y rate', y_train.mean(), 'test y rate', y_test.mean())

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)
logistic = LogisticRegression(max_iter=1000).fit(X_train_s, y_train)
logistic_bal = LogisticRegression(max_iter=1000, class_weight='balanced').fit(X_train_s, y_train)
preds = {'Logistic Regression': logistic.predict(X_test_s),
         'Logistic Regression (balanced)': logistic_bal.predict(X_test_s)}

rows = []
for name, p in preds.items():
    rows.append([name, accuracy_score(y_test, p), precision_score(y_test, p, zero_division=0),
                 recall_score(y_test, p, zero_division=0), f1_score(y_test, p, zero_division=0)])
results = pd.DataFrame(rows, columns=['Model', 'Accuracy', 'Precision', 'Recall', 'F1-score'])
say(results.round(4).to_string())
say('baseline', (y_test == 0).mean())
results.round(4).to_csv(os.path.join(OUT, 'results.csv'), index=False)

for name, p in preds.items():
    say('confusion', name, confusion_matrix(y_test, p).tolist())

fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
for ax, (name, p) in zip(axes, preds.items()):
    sns.heatmap(confusion_matrix(y_test, p), annot=True, fmt='d', cmap='Blues', ax=ax, cbar=False)
    ax.set_title(name, fontsize=10)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
save('fig12_confusion.png')

metrics = results.melt(id_vars='Model', var_name='Metric', value_name='Score')
plt.figure(figsize=(8, 4))
ax = sns.barplot(data=metrics, x='Metric', y='Score', hue='Model', palette=['steelblue', 'darkorange'])
for c in ax.containers:
    ax.bar_label(c, fmt='%.2f', fontsize=8)
plt.ylim(0, 1.05)
plt.title('Comparison of Model Performance on the Test Set')
save('fig13_metrics.png')

coef = pd.Series(logistic.coef_[0], index=X.columns)
topc = coef.reindex(coef.abs().sort_values(ascending=False).index).head(10)[::-1]
say('logistic coef', topc.round(4).to_dict())
plt.figure(figsize=(7, 4))
plt.barh(topc.index, topc.values, color=['firebrick' if v < 0 else BLUE for v in topc.values])
plt.axvline(0, color='black', linewidth=0.8)
plt.title('Top 10 Logistic Regression Coefficients (Standardized Inputs)')
plt.xlabel('Coefficient')
save('fig15_logistic_coef.png')
log.close()

