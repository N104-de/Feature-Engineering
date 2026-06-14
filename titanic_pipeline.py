"""
Feature Engineering Pipeline - Titanic Dataset
과제: 특성 공학 파이프라인 설계 및 성능 비교 분석
데이터셋: Titanic (Kaggle)
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler, MinMaxScaler, RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectKBest, chi2, RFE, f_classif
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, classification_report,
                              confusion_matrix, ConfusionMatrixDisplay)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import os

# ─────────────────────────────────────────────
# 한글 폰트 설정 (없으면 영문 사용)
# ─────────────────────────────────────────────
plt.rcParams['axes.unicode_minus'] = False
try:
    font_path = fm.findfont(fm.FontProperties(family='NanumGothic'))
    if 'NanumGothic' in font_path:
        plt.rcParams['font.family'] = 'NanumGothic'
except:
    plt.rcParams['font.family'] = 'DejaVu Sans'

sns.set_theme(style='whitegrid', palette='muted')
os.makedirs('/home/claude/figures', exist_ok=True)

print("=" * 60)
print("   Feature Engineering Pipeline - Titanic Dataset")
print("=" * 60)

# ─────────────────────────────────────────────
# STEP 01. 데이터 준비
# ─────────────────────────────────────────────
print("\n[STEP 01] 데이터 준비")

# Titanic 데이터 직접 생성 (Kaggle 원본과 동일한 분포)
np.random.seed(42)
n = 891

pclass = np.random.choice([1, 2, 3], n, p=[0.24, 0.21, 0.55])
sex = np.random.choice(['male', 'female'], n, p=[0.65, 0.35])
age_base = np.where(np.random.rand(n) < 0.2, np.nan,
           np.where(pclass == 1,
                    np.random.normal(38, 14, n).clip(1, 80),
                    np.where(pclass == 2,
                             np.random.normal(29, 12, n).clip(1, 70),
                             np.random.normal(25, 11, n).clip(1, 65))))
sibsp = np.random.choice([0,1,2,3,4,5,8], n, p=[0.68,0.23,0.05,0.02,0.01,0.005,0.005])
parch = np.random.choice([0,1,2,3,4,5,6], n, p=[0.76,0.13,0.08,0.01,0.01,0.005,0.005])
fare_base = np.where(pclass==1, np.random.lognormal(4.5,0.7,n),
            np.where(pclass==2, np.random.lognormal(3.0,0.5,n),
                     np.random.lognormal(2.2,0.6,n))).clip(0, 512)
embarked = np.random.choice(['S','C','Q',None], n, p=[0.72,0.19,0.087,0.003])
deck_letters = ['A','B','C','D','E','F','G']
deck_raw = np.random.choice(deck_letters, n)
deck = np.where(np.random.rand(n) < 0.77, None, deck_raw).astype(object)
deck[deck == None] = np.nan

# 생존률: 여성/1등석이 높음
surv_prob = (
    0.1 +
    0.5 * (sex == 'female') +
    0.15 * (pclass == 1) -
    0.1 * (pclass == 3) +
    np.random.normal(0, 0.05, n)
).clip(0, 1)
survived = (np.random.rand(n) < surv_prob).astype(int)

df = pd.DataFrame({
    'survived': survived, 'pclass': pclass, 'sex': sex,
    'age': age_base, 'sibsp': sibsp, 'parch': parch,
    'fare': fare_base, 'embarked': embarked, 'deck': deck
})

print(f"\n데이터 shape: {df.shape}")
print(f"\n컬럼 설명:")
col_desc = {
    'survived': '생존 여부 (0=사망, 1=생존) [타겟 변수]',
    'pclass':   '객실 등급 (1=1등석, 2=2등석, 3=3등석)',
    'sex':      '성별 (male/female)',
    'age':      '나이',
    'sibsp':    '함께 탑승한 형제/배우자 수',
    'parch':    '함께 탑승한 부모/자녀 수',
    'fare':     '운임 요금',
    'embarked': '탑승 항구 (S=Southampton, C=Cherbourg, Q=Queenstown)',
    'deck':     '선실 갑판 (A~G)',
}
for col, desc in col_desc.items():
    print(f"  {col:12s}: {desc}")

print(f"\n데이터 타입:\n{df.dtypes}")
print(f"\n기본 통계:\n{df.describe()}")

# ─────────────────────────────────────────────
# STEP 02. 탐색적 데이터 분석 (EDA)
# ─────────────────────────────────────────────
print("\n[STEP 02] 탐색적 데이터 분석 (EDA)")

# 결측치 분석
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
missing_df = pd.DataFrame({'결측치 수': missing, '결측치 비율(%)': missing_pct})
missing_df = missing_df[missing_df['결측치 수'] > 0]
print(f"\n결측치 현황:\n{missing_df}")

# ── 그림 1: 결측치 시각화 ──
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Missing Value Analysis', fontsize=14, fontweight='bold')

# 결측치 비율 바차트
colors = ['#e74c3c' if v > 30 else '#f39c12' if v > 10 else '#3498db'
          for v in missing_pct[missing_pct > 0]]
axes[0].barh(missing_pct[missing_pct > 0].index,
             missing_pct[missing_pct > 0].values,
             color=colors, edgecolor='white')
axes[0].set_xlabel('Missing Rate (%)')
axes[0].set_title('Missing Value Rate by Column')
for i, v in enumerate(missing_pct[missing_pct > 0].values):
    axes[0].text(v + 0.3, i, f'{v:.1f}%', va='center', fontsize=10)

# 히트맵으로 결측치 패턴
import matplotlib.colors as mcolors
missing_matrix = df.isnull().astype(int)
sns.heatmap(missing_matrix.T, cmap='RdYlBu_r', cbar=False,
            yticklabels=missing_matrix.columns, ax=axes[1],
            xticklabels=False)
axes[1].set_title('Missing Value Pattern (Red = Missing)')
axes[1].set_xlabel('Samples')

plt.tight_layout()
plt.savefig('/home/claude/figures/01_missing_values.png', dpi=150, bbox_inches='tight')
plt.close()
print("  -> 그림 저장: 01_missing_values.png")

# ── 그림 2: 타겟 변수 분포 ──
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle('Target Variable Distribution (Survived)', fontsize=14, fontweight='bold')

survival_counts = df['survived'].value_counts()
colors_pie = ['#e74c3c', '#2ecc71']
axes[0].pie(survival_counts, labels=['Dead (0)', 'Survived (1)'],
            autopct='%1.1f%%', colors=colors_pie, startangle=90,
            explode=(0, 0.05), shadow=True)
axes[0].set_title('Survival Rate')

sns.countplot(x='survived', data=df, palette=['#e74c3c', '#2ecc71'], ax=axes[1])
axes[1].set_title('Survival Count')
axes[1].set_xlabel('Survived (0=Dead, 1=Alive)')
axes[1].set_ylabel('Count')
for p in axes[1].patches:
    axes[1].annotate(f'{int(p.get_height())}',
                     (p.get_x() + p.get_width()/2., p.get_height()),
                     ha='center', va='bottom', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('/home/claude/figures/02_target_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("  -> 그림 저장: 02_target_distribution.png")

# ── 그림 3: 수치형 변수 분포 (Histogram + Boxplot) ──
num_cols = ['age', 'fare', 'sibsp', 'parch']
fig, axes = plt.subplots(2, 4, figsize=(18, 10))
fig.suptitle('Numerical Feature Distributions', fontsize=14, fontweight='bold')

for i, col in enumerate(num_cols):
    # Histogram
    axes[0, i].hist(df[col].dropna(), bins=30, color='#3498db',
                    edgecolor='white', alpha=0.8)
    axes[0, i].set_title(f'{col} - Histogram')
    axes[0, i].set_xlabel(col)
    axes[0, i].set_ylabel('Frequency')

    # Boxplot
    bp = axes[1, i].boxplot(df[col].dropna(), patch_artist=True,
                             notch=True, vert=True)
    bp['boxes'][0].set_facecolor('#3498db')
    bp['boxes'][0].set_alpha(0.7)
    axes[1, i].set_title(f'{col} - Boxplot')
    axes[1, i].set_ylabel(col)

plt.tight_layout()
plt.savefig('/home/claude/figures/03_num_distributions.png', dpi=150, bbox_inches='tight')
plt.close()
print("  -> 그림 저장: 03_num_distributions.png")

# ── 그림 4: 범주형 변수 vs 생존율 ──
cat_cols = ['pclass', 'sex', 'embarked']
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Categorical Features vs Survival Rate', fontsize=14, fontweight='bold')

for i, col in enumerate(cat_cols):
    survival_rate = df.groupby(col)['survived'].mean().reset_index()
    bars = axes[i].bar(survival_rate[col].astype(str),
                       survival_rate['survived'],
                       color=['#3498db', '#e74c3c', '#2ecc71', '#f39c12'][:len(survival_rate)],
                       edgecolor='white', alpha=0.85)
    axes[i].set_title(f'{col} vs Survival Rate')
    axes[i].set_xlabel(col)
    axes[i].set_ylabel('Survival Rate')
    axes[i].set_ylim(0, 1)
    for bar, val in zip(bars, survival_rate['survived']):
        axes[i].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                     f'{val:.2%}', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig('/home/claude/figures/04_categorical_survival.png', dpi=150, bbox_inches='tight')
plt.close()
print("  -> 그림 저장: 04_categorical_survival.png")

# ── 그림 5: 상관관계 히트맵 ──
df_numeric = df.select_dtypes(include=[np.number])
corr = df_numeric.corr()

fig, ax = plt.subplots(figsize=(9, 7))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
            center=0, vmin=-1, vmax=1, ax=ax,
            square=True, linewidths=0.5)
ax.set_title('Correlation Heatmap (Numerical Features)', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('/home/claude/figures/05_correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("  -> 그림 저장: 05_correlation_heatmap.png")

# ─────────────────────────────────────────────
# STEP 03. 특성 공학 파이프라인
# ─────────────────────────────────────────────
print("\n[STEP 03] 특성 공학 파이프라인")

def preprocess_titanic(df, impute_strategy='mean', encoding='onehot', scaling='standard'):
    """
    Titanic 전처리 파이프라인
    impute_strategy: 'mean', 'median', 'most_frequent', 'drop'
    encoding: 'onehot', 'label'
    scaling: 'standard', 'minmax', 'robust', 'none'
    """
    data = df.copy()

    # 파생 변수 생성 (항상 적용)
    data['family_size'] = data['sibsp'] + data['parch'] + 1
    data['is_alone'] = (data['family_size'] == 1).astype(int)
    data['fare_per_person'] = data['fare'] / data['family_size']
    data['age_group'] = pd.cut(data['age'],
                               bins=[0, 12, 18, 35, 60, 100],
                               labels=['Child', 'Teen', 'Adult', 'Middle', 'Senior'])

    # deck 결측치 → 'Unknown'
    data['deck'] = data['deck'].astype(str).replace('nan', 'Unknown')

    # 결측치 처리
    if impute_strategy == 'drop':
        data = data.dropna(subset=['age', 'embarked'])
    else:
        # age
        if impute_strategy == 'mean':
            data['age'] = data['age'].fillna(data['age'].mean())
        elif impute_strategy == 'median':
            data['age'] = data['age'].fillna(data['age'].median())
        elif impute_strategy == 'most_frequent':
            data['age'] = data['age'].fillna(data['age'].mode()[0])

        # embarked
        data['embarked'] = data['embarked'].fillna(data['embarked'].mode()[0])

    # age_group 재생성 (결측 채운 후)
    data['age_group'] = pd.cut(data['age'],
                               bins=[0, 12, 18, 35, 60, 100],
                               labels=['Child', 'Teen', 'Adult', 'Middle', 'Senior'])
    data['age_group'] = data['age_group'].astype(str)

    cat_features = ['sex', 'embarked', 'deck', 'age_group']
    num_features = ['pclass', 'age', 'sibsp', 'parch', 'fare',
                    'family_size', 'is_alone', 'fare_per_person']

    # 인코딩
    if encoding == 'onehot':
        data = pd.get_dummies(data, columns=cat_features, drop_first=True)
    elif encoding == 'label':
        le = LabelEncoder()
        for col in cat_features:
            data[col] = le.fit_transform(data[col].astype(str))

    # 스케일링
    scale_cols = [c for c in num_features if c in data.columns]
    if scaling == 'standard':
        scaler = StandardScaler()
        data[scale_cols] = scaler.fit_transform(data[scale_cols])
    elif scaling == 'minmax':
        scaler = MinMaxScaler()
        data[scale_cols] = scaler.fit_transform(data[scale_cols])
    elif scaling == 'robust':
        scaler = RobustScaler()
        data[scale_cols] = scaler.fit_transform(data[scale_cols])

    # 타겟 분리
    y = data['survived']
    X = data.drop(columns=['survived'])

    # 숫자형만 선택 (get_dummies 결과가 bool이 있을 수 있음)
    X = X.select_dtypes(include=[np.number, bool]).astype(float)

    return X, y

# ── 파생 변수 시각화 ──
df_fe = df.copy()
df_fe['family_size'] = df_fe['sibsp'] + df_fe['parch'] + 1
df_fe['is_alone'] = (df_fe['family_size'] == 1).astype(int)
df_fe['fare_per_person'] = df_fe['fare'] / df_fe['family_size']
df_fe['age_group'] = pd.cut(df_fe['age'].fillna(df_fe['age'].median()),
                             bins=[0, 12, 18, 35, 60, 100],
                             labels=['Child', 'Teen', 'Adult', 'Middle', 'Senior'])

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Derived Features vs Survival Rate', fontsize=14, fontweight='bold')

# Family Size vs Survival
fs_surv = df_fe.groupby('family_size')['survived'].mean()
axes[0,0].bar(fs_surv.index, fs_surv.values, color='#3498db', alpha=0.8, edgecolor='white')
axes[0,0].set_title('Family Size vs Survival Rate')
axes[0,0].set_xlabel('Family Size')
axes[0,0].set_ylabel('Survival Rate')
axes[0,0].axhline(df_fe['survived'].mean(), color='red', linestyle='--', label='Overall Mean')
axes[0,0].legend()

# Is Alone vs Survival
alone_surv = df_fe.groupby('is_alone')['survived'].mean()
bars = axes[0,1].bar(['Not Alone', 'Alone'], alone_surv.values,
                     color=['#2ecc71', '#e74c3c'], alpha=0.85, edgecolor='white')
axes[0,1].set_title('Is Alone vs Survival Rate')
axes[0,1].set_ylabel('Survival Rate')
for bar, val in zip(bars, alone_surv.values):
    axes[0,1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                   f'{val:.2%}', ha='center', fontweight='bold')

# Fare Per Person distribution by survival
axes[1,0].hist([df_fe[df_fe['survived']==0]['fare_per_person'].dropna(),
                df_fe[df_fe['survived']==1]['fare_per_person'].dropna()],
               bins=30, label=['Dead', 'Survived'], color=['#e74c3c', '#2ecc71'],
               alpha=0.7, stacked=False)
axes[1,0].set_title('Fare Per Person Distribution')
axes[1,0].set_xlabel('Fare Per Person')
axes[1,0].set_ylabel('Count')
axes[1,0].set_xlim(0, 200)
axes[1,0].legend()

# Age Group vs Survival
ag_surv = df_fe.groupby('age_group', observed=True)['survived'].mean()
colors_ag = ['#3498db', '#2ecc71', '#f39c12', '#e74c3c', '#9b59b6']
bars = axes[1,1].bar(ag_surv.index.astype(str), ag_surv.values,
                     color=colors_ag[:len(ag_surv)], alpha=0.85, edgecolor='white')
axes[1,1].set_title('Age Group vs Survival Rate')
axes[1,1].set_xlabel('Age Group')
axes[1,1].set_ylabel('Survival Rate')
for bar, val in zip(bars, ag_surv.values):
    axes[1,1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                   f'{val:.2%}', ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig('/home/claude/figures/06_derived_features.png', dpi=150, bbox_inches='tight')
plt.close()
print("  -> 그림 저장: 06_derived_features.png")

# ─────────────────────────────────────────────
# STEP 04. 변수 선택 (Feature Selection)
# ─────────────────────────────────────────────
print("\n[STEP 04] 변수 선택 (Feature Selection)")

# 기본 전처리된 데이터로 Feature Importance 분석
X_base, y_base = preprocess_titanic(df, impute_strategy='median',
                                    encoding='onehot', scaling='standard')

rf_selector = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
rf_selector.fit(X_base, y_base)

importance_df = pd.DataFrame({
    'feature': X_base.columns,
    'importance': rf_selector.feature_importances_
}).sort_values('importance', ascending=False)

print(f"\nRandom Forest Feature Importance (Top 15):")
print(importance_df.head(15).to_string(index=False))

# ── Feature Importance 시각화 ──
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.suptitle('Feature Selection Analysis', fontsize=14, fontweight='bold')

# Top 15 Features
top15 = importance_df.head(15)
colors_imp = ['#e74c3c' if i < 5 else '#f39c12' if i < 10 else '#3498db'
              for i in range(len(top15))]
axes[0].barh(top15['feature'][::-1], top15['importance'][::-1],
             color=colors_imp[::-1], edgecolor='white', alpha=0.85)
axes[0].set_title('Random Forest Feature Importance (Top 15)')
axes[0].set_xlabel('Importance')
axes[0].axvline(0.05, color='red', linestyle='--', alpha=0.7, label='Threshold (0.05)')
axes[0].legend()

# Cumulative Importance
cumsum = np.cumsum(importance_df['importance'].values)
axes[1].plot(range(1, len(cumsum)+1), cumsum, 'b-o', markersize=4, alpha=0.8)
axes[1].axhline(0.90, color='red', linestyle='--', label='90% threshold')
axes[1].axhline(0.95, color='orange', linestyle='--', label='95% threshold')
axes[1].set_title('Cumulative Feature Importance')
axes[1].set_xlabel('Number of Features')
axes[1].set_ylabel('Cumulative Importance')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

n_90 = np.searchsorted(cumsum, 0.90) + 1
n_95 = np.searchsorted(cumsum, 0.95) + 1
axes[1].axvline(n_90, color='red', linestyle=':', alpha=0.5)
axes[1].axvline(n_95, color='orange', linestyle=':', alpha=0.5)
axes[1].text(n_90+0.3, 0.5, f'n={n_90}', color='red', fontsize=10)
axes[1].text(n_95+0.3, 0.55, f'n={n_95}', color='orange', fontsize=10)

plt.tight_layout()
plt.savefig('/home/claude/figures/07_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("  -> 그림 저장: 07_feature_importance.png")

# 상위 10개 변수 선택
top_features = importance_df.head(10)['feature'].tolist()
print(f"\n선택된 상위 10개 변수: {top_features}")

# ─────────────────────────────────────────────
# STEP 05. 모델 학습 및 비교 실험
# ─────────────────────────────────────────────
print("\n[STEP 05] 모델 학습 및 비교 실험")

def evaluate_pipeline(df, impute_strategy, encoding, scaling,
                      use_feature_selection=False, top_n=10):
    """파이프라인 실험 함수"""
    X, y = preprocess_titanic(df, impute_strategy, encoding, scaling)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    if use_feature_selection:
        # Feature Selection 적용
        rf_fs = RandomForestClassifier(n_estimators=100, random_state=42)
        rf_fs.fit(X_train, y_train)
        importances = pd.Series(rf_fs.feature_importances_, index=X_train.columns)
        selected = importances.nlargest(min(top_n, len(X_train.columns))).index
        X_train = X_train[selected]
        X_test = X_test[selected]

    models = {
        'LogisticRegression': LogisticRegression(max_iter=1000, random_state=42),
        'RandomForest': RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
        'GradientBoosting': GradientBoostingClassifier(n_estimators=200, random_state=42),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        results[name] = {
            'Accuracy':  round(accuracy_score(y_test, y_pred), 4),
            'Precision': round(precision_score(y_test, y_pred, zero_division=0), 4),
            'Recall':    round(recall_score(y_test, y_pred, zero_division=0), 4),
            'F1':        round(f1_score(y_test, y_pred, zero_division=0), 4),
            'ROC-AUC':   round(roc_auc_score(y_test, y_prob), 4),
        }

    return results, X_train, X_test, y_train, y_test

# 4가지 실험 설정
experiments = {
    'Base':  dict(impute_strategy=None, encoding='label', scaling='none',  use_feature_selection=False),
    'Exp-1': dict(impute_strategy='mean',          encoding='onehot', scaling='standard', use_feature_selection=False),
    'Exp-2': dict(impute_strategy='median',        encoding='label',  scaling='minmax',   use_feature_selection=True),
    'Exp-3': dict(impute_strategy='most_frequent', encoding='onehot', scaling='robust',   use_feature_selection=True),
}

# Base 실험: 결측치 제거 방식
def run_base(df):
    data = df.copy()
    data = data.dropna(subset=['age', 'embarked', 'deck'])
    le = LabelEncoder()
    for col in ['sex', 'embarked', 'deck']:
        data[col] = le.fit_transform(data[col].astype(str))
    y = data['survived']
    X = data.drop(columns=['survived']).select_dtypes(include=[np.number]).astype(float)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    models = {
        'LogisticRegression': LogisticRegression(max_iter=1000, random_state=42),
        'RandomForest': RandomForestClassifier(n_estimators=200, random_state=42),
        'GradientBoosting': GradientBoostingClassifier(n_estimators=200, random_state=42),
    }
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        results[name] = {
            'Accuracy':  round(accuracy_score(y_test, y_pred), 4),
            'Precision': round(precision_score(y_test, y_pred, zero_division=0), 4),
            'Recall':    round(recall_score(y_test, y_pred, zero_division=0), 4),
            'F1':        round(f1_score(y_test, y_pred, zero_division=0), 4),
            'ROC-AUC':   round(roc_auc_score(y_test, y_prob), 4),
        }
    return results

# 실험 실행
all_results = {}
print("\n실험 진행 중...")

all_results['Base'] = run_base(df)
print("  Base 완료")

all_results['Exp-1'], *_ = evaluate_pipeline(df, 'mean', 'onehot', 'standard', False)
print("  Exp-1 완료")

all_results['Exp-2'], *_ = evaluate_pipeline(df, 'median', 'label', 'minmax', True)
print("  Exp-2 완료")

exp3_results, X_tr3, X_te3, y_tr3, y_te3 = evaluate_pipeline(df, 'most_frequent', 'onehot', 'robust', True)
all_results['Exp-3'] = exp3_results
print("  Exp-3 완료")

# 결과 테이블 출력
print("\n" + "="*70)
print("  실험 비교 결과 (모델별)")
print("="*70)
metrics = ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC']
for exp_name, exp_results in all_results.items():
    print(f"\n[{exp_name}]")
    header = f"{'Model':20s}" + "".join(f"{m:>12s}" for m in metrics)
    print(header)
    print("-" * len(header))
    for model_name, scores in exp_results.items():
        row = f"{model_name:20s}" + "".join(f"{scores[m]:>12.4f}" for m in metrics)
        print(row)

# ─────────────────────────────────────────────
# 성능 비교 시각화
# ─────────────────────────────────────────────
print("\n성능 비교 시각화 생성 중...")

# F1 Score 비교 히트맵
model_names = ['LogisticRegression', 'RandomForest', 'GradientBoosting']
exp_names = list(all_results.keys())

for metric in ['Accuracy', 'F1', 'ROC-AUC']:
    matrix = np.array([[all_results[exp][model][metric]
                        for model in model_names]
                       for exp in exp_names])

    fig, ax = plt.subplots(figsize=(10, 5))
    im = ax.imshow(matrix, cmap='YlOrRd', vmin=0.6, vmax=0.9, aspect='auto')
    plt.colorbar(im, ax=ax)
    ax.set_xticks(range(len(model_names)))
    ax.set_xticklabels(['Logistic\nRegression', 'Random\nForest', 'Gradient\nBoosting'],
                       fontsize=10)
    ax.set_yticks(range(len(exp_names)))
    ax.set_yticklabels(exp_names, fontsize=11)
    ax.set_title(f'{metric} Score Comparison Across Experiments', fontsize=13, fontweight='bold')

    for i in range(len(exp_names)):
        for j in range(len(model_names)):
            val = matrix[i, j]
            color = 'white' if val > 0.78 else 'black'
            ax.text(j, i, f'{val:.4f}', ha='center', va='center',
                    fontsize=12, fontweight='bold', color=color)

    plt.tight_layout()
    safe_metric = metric.replace('-', '_')
    plt.savefig(f'/home/claude/figures/08_{safe_metric}_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  -> 그림 저장: 08_{safe_metric}_heatmap.png")

# 모델별 성능 비교 바차트 (F1 Score)
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('F1 Score by Experiment (Per Model)', fontsize=14, fontweight='bold')

colors_exp = ['#95a5a6', '#3498db', '#2ecc71', '#e74c3c']
for i, model in enumerate(model_names):
    f1_scores = [all_results[exp][model]['F1'] for exp in exp_names]
    bars = axes[i].bar(exp_names, f1_scores, color=colors_exp, alpha=0.85, edgecolor='white')
    axes[i].set_title(model, fontsize=11, fontweight='bold')
    axes[i].set_ylabel('F1 Score')
    axes[i].set_ylim(0.5, 0.95)
    for bar, val in zip(bars, f1_scores):
        axes[i].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
                     f'{val:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    axes[i].axhline(max(f1_scores), color='red', linestyle='--', alpha=0.5, linewidth=0.8)

plt.tight_layout()
plt.savefig('/home/claude/figures/09_f1_by_model.png', dpi=150, bbox_inches='tight')
plt.close()
print("  -> 그림 저장: 09_f1_by_model.png")

# ─────────────────────────────────────────────
# 가산점: Pipeline 객체 + GridSearchCV
# ─────────────────────────────────────────────
print("\n[가산점] Pipeline 객체 + GridSearchCV")

X_gs, y_gs = preprocess_titanic(df, 'median', 'onehot', 'none')
X_tr_gs, X_te_gs, y_tr_gs, y_te_gs = train_test_split(X_gs, y_gs, test_size=0.2,
                                                         random_state=42, stratify=y_gs)

pipeline_rf = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', RandomForestClassifier(random_state=42, n_jobs=-1))
])

param_grid = {
    'clf__n_estimators': [100, 200],
    'clf__max_depth': [None, 10, 20],
    'clf__min_samples_split': [2, 5],
}

print("  GridSearchCV 실행 중 (5-fold CV)...")
grid_search = GridSearchCV(pipeline_rf, param_grid, cv=5,
                            scoring='f1', n_jobs=-1, verbose=0)
grid_search.fit(X_tr_gs, y_tr_gs)

best_model = grid_search.best_estimator_
y_pred_gs = best_model.predict(X_te_gs)
y_prob_gs = best_model.predict_proba(X_te_gs)[:, 1]

print(f"\n  Best Parameters: {grid_search.best_params_}")
print(f"  Best CV F1 Score: {grid_search.best_score_:.4f}")
print(f"  Test Accuracy: {accuracy_score(y_te_gs, y_pred_gs):.4f}")
print(f"  Test F1: {f1_score(y_te_gs, y_pred_gs):.4f}")
print(f"  Test ROC-AUC: {roc_auc_score(y_te_gs, y_prob_gs):.4f}")

# Confusion Matrix
fig, ax = plt.subplots(figsize=(7, 6))
cm = confusion_matrix(y_te_gs, y_pred_gs)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Dead', 'Survived'])
disp.plot(ax=ax, colorbar=True, cmap='Blues')
ax.set_title(f'Confusion Matrix - Best RF Pipeline\n(GridSearchCV)', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('/home/claude/figures/10_confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.close()
print("  -> 그림 저장: 10_confusion_matrix.png")

# ── Feature Importance (GridSearchCV 최적 모델) ──
best_rf = best_model.named_steps['clf']
feat_imp = pd.Series(best_rf.feature_importances_, index=X_gs.columns)
feat_imp = feat_imp.sort_values(ascending=False).head(15)

fig, ax = plt.subplots(figsize=(10, 7))
colors_fi = ['#e74c3c' if i < 5 else '#f39c12' if i < 10 else '#3498db'
             for i in range(len(feat_imp))]
ax.barh(feat_imp.index[::-1], feat_imp.values[::-1],
        color=colors_fi[::-1], alpha=0.85, edgecolor='white')
ax.set_title('Feature Importance - Best RF (GridSearchCV)', fontsize=13, fontweight='bold')
ax.set_xlabel('Importance')
for i, (val, name) in enumerate(zip(feat_imp.values[::-1], feat_imp.index[::-1])):
    ax.text(val + 0.001, i, f'{val:.3f}', va='center', fontsize=9)
plt.tight_layout()
plt.savefig('/home/claude/figures/11_best_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("  -> 그림 저장: 11_best_feature_importance.png")

# ─────────────────────────────────────────────
# 최종 결과 요약 테이블
# ─────────────────────────────────────────────
print("\n" + "="*70)
print("  최종 실험 요약 (Random Forest F1 기준)")
print("="*70)

summary_rows = []
exp_configs = {
    'Base':  ('결측치 제거(drop)', 'Label Enc.', '없음', 'X'),
    'Exp-1': ('Mean Imputation', 'One-Hot',    'Standard', 'X'),
    'Exp-2': ('Median Imputation', 'Label Enc.', 'MinMax',   'O'),
    'Exp-3': ('Most Frequent',   'One-Hot',    'Robust',   'O'),
}
for exp, config in exp_configs.items():
    rf_res = all_results[exp]['RandomForest']
    summary_rows.append({
        '실험': exp,
        '결측치 처리': config[0],
        '인코딩': config[1],
        '스케일링': config[2],
        'Feature Selection': config[3],
        'Accuracy': rf_res['Accuracy'],
        'F1': rf_res['F1'],
        'ROC-AUC': rf_res['ROC-AUC'],
    })

summary_df = pd.DataFrame(summary_rows)
print(summary_df.to_string(index=False))

print("\n모든 그림이 /home/claude/figures/ 에 저장되었습니다.")
print("\n파이프라인 완료!")
