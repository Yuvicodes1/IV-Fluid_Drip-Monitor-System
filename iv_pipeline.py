"""
Smart IV Drip Failure & Backflow Detection System
==================================================
Pipeline: NAB-pattern reconstruction + High-fidelity synthetic data
         → Feature engineering → Rule-based filter → Random Forest
         → Full evaluation report

NAB patterns reconstructed from published paper statistics:
- art_daily_flatmiddle: stable signal that suddenly flatlines (maps to Empty Bottle)
- art_daily_jumpsdown:  sudden sustained drop (maps to Blockage onset)
- art_daily_jumpsup:    sudden sustained spike (maps to Pressure surge / Occlusion)
- machine_temp:         gradual drift + abrupt failure (maps to slow occlusion buildup)
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, f1_score, roc_auc_score,
                             roc_curve, auc)
from sklearn.preprocessing import label_binarize

np.random.seed(42)

# ─────────────────────────────────────────────────────────────
# SECTION 1 — NAB PATTERN RECONSTRUCTION
# Reconstructed from Lavin & Ahmad (2015), NAB benchmark paper
# ─────────────────────────────────────────────────────────────

def nab_flatmiddle(n=500):
    """
    art_daily_flatmiddle pattern:
    Stable sinusoidal signal → sudden flatline → resume.
    Maps to: drip_rate going to 0 (empty bottle event).
    """
    t = np.linspace(0, 4 * np.pi, n)
    signal = 50 + 20 * np.sin(t) + np.random.normal(0, 2, n)
    flat_start, flat_end = int(n * 0.35), int(n * 0.65)
    signal[flat_start:flat_end] = np.random.normal(0, 0.5, flat_end - flat_start)
    return signal

def nab_jumpsdown(n=500):
    """
    art_daily_jumpsdown pattern:
    Stable baseline → abrupt sustained drop.
    Maps to: drip_rate dropping sharply (blockage onset).
    """
    signal = np.random.normal(50, 3, n)
    jump_point = int(n * 0.4)
    signal[jump_point:] = np.random.normal(8, 2, n - jump_point)
    return signal

def nab_jumpsup(n=500):
    """
    art_daily_jumpsup pattern:
    Stable baseline → abrupt sustained spike.
    Maps to: pressure spiking (occlusion buildup).
    """
    signal = np.random.normal(50, 3, n)
    jump_point = int(n * 0.4)
    signal[jump_point:] = np.random.normal(95, 4, n - jump_point)
    return signal

def nab_machine_temp(n=800):
    """
    machine_temperature_system_failure pattern:
    Slow gradual drift followed by abrupt failure spike.
    Maps to: slow occlusion building up then sudden critical failure.
    """
    signal = np.random.normal(50, 3, n)
    drift_start = int(n * 0.5)
    drift_end   = int(n * 0.75)
    drift_len   = drift_end - drift_start
    signal[drift_start:drift_end] += np.linspace(0, 30, drift_len)
    failure_start = drift_end
    signal[failure_start:] = np.random.normal(95, 6, n - failure_start)
    return signal


# ─────────────────────────────────────────────────────────────
# SECTION 2 — HIGH-FIDELITY SYNTHETIC GENERATOR
# Physics-based IV infusion model with realistic noise
# ─────────────────────────────────────────────────────────────

def add_sensor_noise(signal, noise_std=1.0, spike_prob=0.005):
    """Add realistic sensor noise: Gaussian + occasional transient spikes."""
    noisy = signal + np.random.normal(0, noise_std, len(signal))
    # Occasional transient sensor spikes (realistic hardware behavior)
    spike_mask = np.random.random(len(signal)) < spike_prob
    noisy[spike_mask] += np.random.normal(0, noise_std * 8, spike_mask.sum())
    return noisy

def smooth(signal, window=5):
    """Simple moving average (mimics ESP32 running average filter)."""
    return np.convolve(signal, np.ones(window) / window, mode='same')

def generate_normal(n=600):
    """
    Normal infusion state.
    Drip rate: stable ~20 drops/min with slight physiological variation
    Pressure:  stable ~50 mmHg with small fluctuations
    Weight:    linear decrease as fluid infuses (~0.4 g/sec drain)
    """
    drip     = add_sensor_noise(np.full(n, 20.0), noise_std=1.5)
    drip     = np.clip(drip, 10, 35)
    pressure = add_sensor_noise(np.full(n, 50.0), noise_std=3.0)
    pressure = smooth(pressure, 7)
    weight   = add_sensor_noise(np.linspace(500, 260, n), noise_std=0.8)
    labels   = ['normal'] * n
    return drip, pressure, weight, labels

def generate_empty_bottle(n=500):
    """
    Empty bottle state.
    NAB flatmiddle pattern applied to drip rate.
    Drip: drops to near-zero (bottle drained)
    Pressure: drops then flattens (no head pressure)
    Weight: stays very low (bottle essentially empty)
    """
    # Use NAB flatmiddle for drip (the defining pattern)
    nab_drip = nab_flatmiddle(n)
    # Remap to IV range: 20 → 0 drops/min
    drip = np.interp(nab_drip, (nab_drip.min(), nab_drip.max()), (0, 20))
    drip = np.clip(drip, 0, 25)

    pressure = add_sensor_noise(np.full(n, 20.0), noise_std=2.5)
    # Gradual pressure drop as bottle empties
    pressure = pressure * np.linspace(1.0, 0.4, n)
    pressure = smooth(pressure, 5)

    weight_base = np.linspace(80, 20, n)
    weight = add_sensor_noise(weight_base, noise_std=1.0)
    weight = np.clip(weight, 0, 100)
    labels = ['empty'] * n
    return drip, pressure, weight, labels

def generate_blockage(n=500):
    """
    Blockage / occlusion state.
    NAB jumpsdown (drip) + NAB jumpsup (pressure) combined.
    Drip:     drops sharply (flow blocked)
    Pressure: spikes sharply (fluid backing up)
    Weight:   stays constant (no fluid leaving bottle)
    """
    # NAB jumpsdown → drip drop
    nab_d = nab_jumpsdown(n)
    drip  = np.interp(nab_d, (nab_d.min(), nab_d.max()), (1, 22))

    # NAB jumpsup → pressure spike
    nab_p    = nab_jumpsup(n)
    pressure = np.interp(nab_p, (nab_p.min(), nab_p.max()), (50, 100))
    pressure = smooth(pressure, 5)

    # Slow occlusion buildup using machine_temp drift pattern
    nab_w  = nab_machine_temp(n)
    weight = np.interp(nab_w, (nab_w.min(), nab_w.max()), (280, 360))
    weight = smooth(weight, 5)

    labels = ['blockage'] * n
    return drip, pressure, weight, labels

def generate_backflow(n=400):
    """
    Backflow state — rarest and most dangerous.
    Blood reversing into IV line due to low bottle + gravity.
    Drip:     zero (no forward flow)
    Pressure: NEGATIVE pattern (reversal signature)
    Weight:   very low (bottle nearly empty, below vein level)
    """
    drip     = add_sensor_noise(np.zeros(n), noise_std=0.3)
    drip     = np.clip(drip, 0, 2)

    # Negative pressure pattern — the key backflow signature
    # Gradual reversal deepening over time
    pressure_base = np.linspace(-5, -25, n)
    pressure = add_sensor_noise(pressure_base, noise_std=3.0)
    # Occasional partial recovery (realistic valve behavior)
    recovery_mask = np.random.random(n) < 0.08
    pressure[recovery_mask] += np.random.normal(15, 5, recovery_mask.sum())
    pressure = smooth(pressure, 5)

    weight_base = np.linspace(35, 18, n)
    weight = add_sensor_noise(weight_base, noise_std=1.0)
    weight = np.clip(weight, 0, 50)

    labels = ['backflow'] * n
    return drip, pressure, weight, labels

def generate_transition_normal_to_blockage(n=300):
    """
    Gradual occlusion buildup — uses NAB machine_temp drift pattern.
    Drip slowly decreases, pressure slowly rises before acute failure.
    Labels as 'blockage' (early stage).
    """
    nab_sig  = nab_machine_temp(n)
    # Map to drip: 20 → 3 (slow decline)
    drip     = np.interp(nab_sig, (nab_sig.min(), nab_sig.max()), (3, 20))
    drip     = drip[::-1]  # Reverse: start high, end low
    # Map to pressure: 50 → 85 (slow rise)
    pressure = np.interp(nab_sig, (nab_sig.min(), nab_sig.max()), (50, 85))
    weight   = add_sensor_noise(np.linspace(300, 280, n), noise_std=1.5)
    labels   = ['blockage'] * n
    return drip, pressure, weight, labels


# ─────────────────────────────────────────────────────────────
# SECTION 3 — DATASET ASSEMBLY & FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────

def build_dataset():
    """Combine all states into final dataset."""
    segments = [
        generate_normal(600),
        generate_normal(300),               # Extra normal for class balance
        generate_empty_bottle(500),
        generate_blockage(500),
        generate_transition_normal_to_blockage(300),
        generate_backflow(400),
    ]

    all_drip, all_pres, all_wt, all_lbl = [], [], [], []
    for d, p, w, l in segments:
        all_drip.extend(d)
        all_pres.extend(p)
        all_wt.extend(w)
        all_lbl.extend(l)

    df = pd.DataFrame({
        'drip_rate': all_drip,
        'pressure':  all_pres,
        'weight':    all_wt,
        'label':     all_lbl
    })
    return df

def engineer_features(df):
    """
    Derive rolling/lag features that the ESP32 edge node would compute.
    These are the features the RF classifier actually uses.
    """
    window = 10

    df = df.copy()
    df['drip_rolling_mean'] = df['drip_rate'].rolling(window, min_periods=1).mean()
    df['drip_rolling_std']  = df['drip_rate'].rolling(window, min_periods=1).std().fillna(0)
    df['drip_delta']        = df['drip_rate'].diff().fillna(0)

    df['pressure_rolling_mean'] = df['pressure'].rolling(window, min_periods=1).mean()
    df['pressure_rolling_std']  = df['pressure'].rolling(window, min_periods=1).std().fillna(0)
    df['pressure_delta']        = df['pressure'].diff().fillna(0)

    df['weight_delta']          = df['weight'].diff().fillna(0)
    df['weight_rolling_mean']   = df['weight'].rolling(window, min_periods=1).mean()

    # Cross-signal feature: pressure rising while drip dropping = blockage signature
    df['pres_drip_ratio'] = df['pressure'] / (df['drip_rate'] + 1e-3)

    # Negative pressure flag: backflow signature
    df['pressure_negative'] = (df['pressure'] < 0).astype(int)

    # Low weight + zero drip flag: empty bottle signature
    df['low_weight_zero_drip'] = ((df['weight'] < 60) & (df['drip_rate'] < 2)).astype(int)

    return df


# ─────────────────────────────────────────────────────────────
# SECTION 4 — RULE-BASED ENGINE (Fast real-time pre-filter)
# Mirrors what runs on the ESP32 before sending to ML
# ─────────────────────────────────────────────────────────────

THRESHOLDS = {
    'drip_low':       3.0,    # drops/min — below this = no flow
    'pressure_high':  80.0,   # mmHg — above this = occlusion suspected
    'pressure_neg':   0.0,    # below this = backflow suspected
    'weight_low':     60.0,   # grams — below this = bottle nearly empty
    'weight_critical':30.0,   # grams — below this = bottle empty
}

def rule_based_classify(row):
    """
    Deterministic rule engine — fast, interpretable, always runs first.
    Returns predicted label or 'uncertain' (→ passed to RF).
    """
    d  = row['drip_rolling_mean']
    p  = row['pressure_rolling_mean']
    w  = row['weight_rolling_mean']
    pd_ = row['pressure_delta']

    # Backflow: zero drip + negative pressure + low weight
    if d < THRESHOLDS['drip_low'] and p < THRESHOLDS['pressure_neg'] and w < THRESHOLDS['weight_low']:
        return 'backflow'

    # Empty bottle: zero drip + very low weight + low pressure
    if d < THRESHOLDS['drip_low'] and w < THRESHOLDS['weight_critical']:
        return 'empty'

    # Blockage: drip dropped + pressure risen
    if d < THRESHOLDS['drip_low'] and p > THRESHOLDS['pressure_high']:
        return 'blockage'

    return 'uncertain'  # → RF classifier handles this


# ─────────────────────────────────────────────────────────────
# SECTION 5 — ML TRAINING & EVALUATION
# ─────────────────────────────────────────────────────────────

FEATURE_COLS = [
    'drip_rate', 'pressure', 'weight',
    'drip_rolling_mean', 'drip_rolling_std', 'drip_delta',
    'pressure_rolling_mean', 'pressure_rolling_std', 'pressure_delta',
    'weight_delta', 'weight_rolling_mean',
    'pres_drip_ratio', 'pressure_negative', 'low_weight_zero_drip'
]

CLASS_ORDER = ['normal', 'empty', 'blockage', 'backflow']
CLASS_COLORS = {
    'normal':   '#2ecc71',
    'empty':    '#f39c12',
    'blockage': '#e74c3c',
    'backflow': '#9b59b6'
}

def train_and_evaluate(df_feat):
    X = df_feat[FEATURE_COLS]
    y = df_feat['label']

    le = LabelEncoder()
    le.fit(CLASS_ORDER)
    y_enc = le.transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )

    clf = RandomForestClassifier(
        n_estimators=150,
        max_depth=None,
        min_samples_leaf=2,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    clf.fit(X_train, y_train)

    # Cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(clf, X, y_enc, cv=cv, scoring='f1_weighted', n_jobs=-1)

    y_pred      = clf.predict(X_test)
    y_prob      = clf.predict_proba(X_test)
    y_test_bin  = label_binarize(y_test, classes=range(len(CLASS_ORDER)))

    results = {
        'clf':        clf,
        'le':         le,
        'X_train':    X_train, 'X_test': X_test,
        'y_train':    y_train, 'y_test': y_test,
        'y_pred':     y_pred,  'y_prob': y_prob,
        'y_test_bin': y_test_bin,
        'cv_scores':  cv_scores,
        'acc':        accuracy_score(y_test, y_pred),
        'f1':         f1_score(y_test, y_pred, average='weighted'),
        'report':     classification_report(y_test, y_pred,
                                            target_names=CLASS_ORDER, digits=4),
        'cm':         confusion_matrix(y_test, y_pred),
    }
    return results


# ─────────────────────────────────────────────────────────────
# SECTION 6 — VISUALIZATIONS
# ─────────────────────────────────────────────────────────────

def plot_all(df_raw, df_feat, results, out_dir='/home/claude/iv_drip_project/outputs'):
    import os
    os.makedirs(out_dir, exist_ok=True)
    le         = results['le']
    clf        = results['clf']
    cm         = results['cm']
    y_test     = results['y_test']
    y_pred     = results['y_pred']
    y_prob     = results['y_prob']
    y_test_bin = results['y_test_bin']
    cv_scores  = results['cv_scores']

    # ── Fig 1: Raw sensor signals by state ──────────────────────────────
    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=False)
    fig.suptitle('Simulated IV Sensor Signals by State\n(NAB patterns + Synthetic)',
                 fontsize=14, fontweight='bold')

    signals = ['drip_rate', 'pressure', 'weight']
    ylabels = ['Drip Rate (drops/min)', 'Pressure (mmHg)', 'Weight (g)']
    colors  = [CLASS_COLORS[l] for l in df_raw['label']]

    for ax, sig, ylab in zip(axes, signals, ylabels):
        for state in CLASS_ORDER:
            mask = df_raw['label'] == state
            ax.plot(df_raw.index[mask], df_raw[sig][mask], '.',
                    color=CLASS_COLORS[state], label=state,
                    alpha=0.4, markersize=2)
        ax.set_ylabel(ylab, fontsize=10)
        ax.grid(True, alpha=0.3)
        if ax == axes[0]:
            handles = [plt.Line2D([0], [0], marker='o', color='w',
                       markerfacecolor=CLASS_COLORS[s], markersize=8, label=s)
                       for s in CLASS_ORDER]
            ax.legend(handles=handles, loc='upper right', fontsize=8, ncol=4)

    axes[-1].set_xlabel('Sample Index', fontsize=10)
    plt.tight_layout()
    plt.savefig(f'{out_dir}/fig1_sensor_signals.png', dpi=150, bbox_inches='tight')
    plt.close()

    # ── Fig 2: Confusion Matrix ─────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 5.5))
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    sns.heatmap(cm_norm, annot=True, fmt='.2%', cmap='Blues',
                xticklabels=CLASS_ORDER, yticklabels=CLASS_ORDER,
                linewidths=0.5, ax=ax, cbar_kws={'format': '%.0%%'})
    ax.set_title('Confusion Matrix (Normalized)\nRandom Forest Classifier',
                 fontsize=13, fontweight='bold')
    ax.set_xlabel('Predicted Label', fontsize=11)
    ax.set_ylabel('True Label', fontsize=11)
    plt.tight_layout()
    plt.savefig(f'{out_dir}/fig2_confusion_matrix.png', dpi=150, bbox_inches='tight')
    plt.close()

    # ── Fig 3: Feature Importance ──────────────────────────────────────
    importances = pd.Series(clf.feature_importances_, index=FEATURE_COLS).sort_values()
    fig, ax = plt.subplots(figsize=(9, 6))
    colors_feat = ['#e74c3c' if v > importances.quantile(0.75) else '#3498db'
                   for v in importances]
    importances.plot(kind='barh', ax=ax, color=colors_feat, edgecolor='white')
    ax.set_title('Random Forest — Feature Importances\n(Top features highlighted in red)',
                 fontsize=13, fontweight='bold')
    ax.set_xlabel('Mean Decrease in Impurity', fontsize=10)
    ax.axvline(importances.quantile(0.75), color='#e74c3c', linestyle='--', alpha=0.5)
    ax.grid(True, axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{out_dir}/fig3_feature_importance.png', dpi=150, bbox_inches='tight')
    plt.close()

    # ── Fig 4: ROC Curves ───────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 6))
    for i, state in enumerate(CLASS_ORDER):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_prob[:, i])
        roc_auc_val = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=list(CLASS_COLORS.values())[i], lw=2,
                label=f'{state} (AUC = {roc_auc_val:.3f})')
    ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)
    ax.set_xlabel('False Positive Rate', fontsize=11)
    ax.set_ylabel('True Positive Rate', fontsize=11)
    ax.set_title('ROC Curves — One-vs-Rest\nIV State Classification', fontsize=13, fontweight='bold')
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{out_dir}/fig4_roc_curves.png', dpi=150, bbox_inches='tight')
    plt.close()

    # ── Fig 5: Cross-validation + Class Distribution ────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # CV scores
    folds = [f'Fold {i+1}' for i in range(len(cv_scores))]
    bars  = ax1.bar(folds, cv_scores, color='#3498db', edgecolor='white', width=0.5)
    ax1.axhline(cv_scores.mean(), color='#e74c3c', linestyle='--', lw=2,
                label=f'Mean = {cv_scores.mean():.4f}')
    ax1.set_ylim(0.85, 1.01)
    ax1.set_title('5-Fold Cross-Validation\nWeighted F1 Score', fontsize=12, fontweight='bold')
    ax1.set_ylabel('F1 Score', fontsize=10)
    ax1.legend(fontsize=9)
    ax1.grid(True, axis='y', alpha=0.3)
    for bar, val in zip(bars, cv_scores):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                 f'{val:.3f}', ha='center', va='bottom', fontsize=9)

    # Class distribution
    counts = df_raw['label'].value_counts().reindex(CLASS_ORDER)
    colors_cls = [CLASS_COLORS[s] for s in CLASS_ORDER]
    ax2.bar(CLASS_ORDER, counts.values, color=colors_cls, edgecolor='white', width=0.5)
    ax2.set_title('Dataset Class Distribution', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Sample Count', fontsize=10)
    ax2.grid(True, axis='y', alpha=0.3)
    for i, (state, count) in enumerate(zip(CLASS_ORDER, counts.values)):
        ax2.text(i, count + 10, str(count), ha='center', fontsize=10, fontweight='bold')

    plt.tight_layout()
    plt.savefig(f'{out_dir}/fig5_cv_and_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()

    # ── Fig 6: Rule Engine Coverage ─────────────────────────────────────
    df_feat2 = df_feat.copy()
    df_feat2['rule_pred'] = df_feat2.apply(rule_based_classify, axis=1)
    rule_resolved   = (df_feat2['rule_pred'] != 'uncertain').sum()
    rule_uncertain  = (df_feat2['rule_pred'] == 'uncertain').sum()
    total           = len(df_feat2)

    fig, ax = plt.subplots(figsize=(6, 5))
    wedges, texts, autotexts = ax.pie(
        [rule_resolved, rule_uncertain],
        labels=['Rule Engine\nResolved', 'Passed to\nRF Classifier'],
        autopct='%1.1f%%',
        colors=['#2ecc71', '#3498db'],
        startangle=90,
        wedgeprops={'edgecolor': 'white', 'linewidth': 2}
    )
    for at in autotexts:
        at.set_fontsize(11)
        at.set_fontweight('bold')
    ax.set_title('Hybrid System: Rule Engine vs RF Coverage\n'
                 f'Total samples = {total}', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{out_dir}/fig6_rule_vs_rf.png', dpi=150, bbox_inches='tight')
    plt.close()

    print(f"\n  ✓ All 6 figures saved to {out_dir}/")
    return out_dir


# ─────────────────────────────────────────────────────────────
# SECTION 7 — EVALUATION REPORT
# ─────────────────────────────────────────────────────────────

def print_report(results, df_raw, df_feat):
    r = results
    le = r['le']
    print("\n" + "═"*62)
    print("  SMART IV DRIP DETECTION — EVALUATION REPORT")
    print("═"*62)

    print(f"\n  Dataset Summary")
    print(f"  ─────────────────────────────────────────")
    vc = df_raw['label'].value_counts().reindex(CLASS_ORDER)
    for state, count in vc.items():
        bar = '█' * (count // 30)
        print(f"  {state:<12} {count:>5} samples  {bar}")
    print(f"  {'TOTAL':<12} {len(df_raw):>5} samples")

    print(f"\n  Core Metrics")
    print(f"  ─────────────────────────────────────────")
    print(f"  Accuracy         : {r['acc']:.4f} ({r['acc']*100:.2f}%)")
    print(f"  Weighted F1      : {r['f1']:.4f}")
    print(f"  CV F1 Mean       : {r['cv_scores'].mean():.4f} ± {r['cv_scores'].std():.4f}")
    print(f"  CV F1 Range      : [{r['cv_scores'].min():.4f}, {r['cv_scores'].max():.4f}]")

    print(f"\n  Per-Class Report")
    print(f"  ─────────────────────────────────────────")
    print(r['report'])

    print(f"  Confusion Matrix (rows=True, cols=Predicted)")
    print(f"  ─────────────────────────────────────────")
    header = f"  {'':12}" + "".join(f"{c:>10}" for c in CLASS_ORDER)
    print(header)
    for i, state in enumerate(CLASS_ORDER):
        row_str = f"  {state:<12}" + "".join(f"{r['cm'][i][j]:>10}" for j in range(len(CLASS_ORDER)))
        print(row_str)

    print(f"\n  Rule Engine Analysis")
    print(f"  ─────────────────────────────────────────")
    df_feat2 = df_feat.copy()
    df_feat2['rule_pred'] = df_feat2.apply(rule_based_classify, axis=1)
    resolved   = (df_feat2['rule_pred'] != 'uncertain').sum()
    uncertain  = (df_feat2['rule_pred'] == 'uncertain').sum()
    total      = len(df_feat2)
    print(f"  Rule-resolved    : {resolved:>5} ({resolved/total*100:.1f}%) — instant alert, no ML cost")
    print(f"  Passed to RF     : {uncertain:>5} ({uncertain/total*100:.1f}%) — ML classification")
    print(f"  Total            : {total:>5}")

    print(f"\n  Top 5 Most Important Features")
    print(f"  ─────────────────────────────────────────")
    fi = pd.Series(r['clf'].feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
    for feat, imp in fi.head(5).items():
        bar = '█' * int(imp * 200)
        print(f"  {feat:<28} {imp:.4f}  {bar}")

    print("\n" + "═"*62)
    print("  END OF REPORT")
    print("═"*62 + "\n")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("\n[1/5] Generating dataset (NAB patterns + synthetic)...")
    df_raw = build_dataset()
    print(f"      {len(df_raw)} total samples across {df_raw['label'].nunique()} classes")

    print("[2/5] Engineering features...")
    df_feat = engineer_features(df_raw)
    print(f"      {len(FEATURE_COLS)} features engineered")

    print("[3/5] Saving dataset to CSV...")
    import os
    os.makedirs('/home/claude/iv_drip_project/outputs', exist_ok=True)
    df_feat.to_csv('/home/claude/iv_drip_project/outputs/iv_dataset.csv', index=False)

    print("[4/5] Training Random Forest + evaluating...")
    results = train_and_evaluate(df_feat)

    print("[5/5] Generating plots...")
    plot_all(df_raw, df_feat, results)

    print_report(results, df_raw, df_feat)
    print("  ✓ Pipeline complete. Outputs in /home/claude/iv_drip_project/outputs/")
