"""
============================================================
  WEATHER PREDICTION — ML Model with OpenWeatherMap API
  Author  : Yarlagadda Hitesh Sai
  Models  : Random Forest, Gradient Boosting, Logistic Reg
  API     : OpenWeatherMap (Current + Forecast)
  Usage   : python weather_ml_api.py
============================================================
"""

import requests
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
import os
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from datetime import datetime

# ─────────────────────────────────────────────
#  CONFIG — paste your API key here
# ─────────────────────────────────────────────
API_KEY   = "YOUR_API_KEY_HERE"   # 🔑 replace with your key
CITIES    = [
    "Hyderabad", "Mumbai", "Delhi", "Chennai", "Bangalore",
    "Kolkata", "Pune", "Jaipur", "London", "New York",
    "Tokyo", "Paris", "Dubai", "Singapore", "Sydney"
]

BASE_URL       = "https://api.openweathermap.org/data/2.5/weather"
FORECAST_URL   = "https://api.openweathermap.org/data/2.5/forecast"

# ─────────────────────────────────────────────
#  1. FETCH REAL WEATHER DATA FROM API
# ─────────────────────────────────────────────
def fetch_current_weather(city, api_key):
    """Fetch current weather for a city."""
    try:
        res = requests.get(BASE_URL, params={
            "q": city, "appid": api_key,
            "units": "metric"
        }, timeout=10)
        if res.status_code == 200:
            d = res.json()
            return {
                "city"           : d["name"],
                "country"        : d["sys"]["country"],
                "temperature"    : d["main"]["temp"],
                "feels_like"     : d["main"]["feels_like"],
                "temp_min"       : d["main"]["temp_min"],
                "temp_max"       : d["main"]["temp_max"],
                "humidity"       : d["main"]["humidity"],
                "pressure"       : d["main"]["pressure"],
                "wind_speed"     : d["wind"]["speed"] * 3.6,   # m/s → km/h
                "wind_deg"       : d["wind"].get("deg", 0),
                "visibility"     : d.get("visibility", 10000) / 1000,
                "cloud_cover"    : d["clouds"]["all"],
                "weather_main"   : d["weather"][0]["main"],
                "weather_desc"   : d["weather"][0]["description"],
                "weather_id"     : d["weather"][0]["id"],
                "sunrise"        : d["sys"]["sunrise"],
                "sunset"         : d["sys"]["sunset"],
                "timestamp"      : datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
    except Exception as e:
        print(f"   ✗ Failed {city}: {e}")
    return None


def fetch_forecast(city, api_key):
    """Fetch 5-day / 3-hour forecast and return as rows."""
    rows = []
    try:
        res = requests.get(FORECAST_URL, params={
            "q": city, "appid": api_key,
            "units": "metric", "cnt": 40
        }, timeout=10)
        if res.status_code == 200:
            data = res.json()
            for item in data["list"]:
                rows.append({
                    "city"        : city,
                    "temperature" : item["main"]["temp"],
                    "feels_like"  : item["main"]["feels_like"],
                    "humidity"    : item["main"]["humidity"],
                    "pressure"    : item["main"]["pressure"],
                    "wind_speed"  : item["wind"]["speed"] * 3.6,
                    "cloud_cover" : item["clouds"]["all"],
                    "visibility"  : item.get("visibility", 10000) / 1000,
                    "weather_main": item["weather"][0]["main"],
                    "weather_id"  : item["weather"][0]["id"],
                    "dt_txt"      : item["dt_txt"]
                })
    except Exception as e:
        print(f"   ✗ Forecast failed {city}: {e}")
    return rows


def map_label(weather_main):
    """Simplify weather labels for classification."""
    mapping = {
        "Clear"         : "Sunny",
        "Clouds"        : "Cloudy",
        "Rain"          : "Rainy",
        "Drizzle"       : "Rainy",
        "Thunderstorm"  : "Stormy",
        "Snow"          : "Snowy",
        "Mist"          : "Foggy",
        "Fog"           : "Foggy",
        "Haze"          : "Foggy",
        "Smoke"         : "Foggy",
        "Dust"          : "Foggy",
        "Sand"          : "Foggy",
        "Ash"           : "Foggy",
        "Squall"        : "Stormy",
        "Tornado"       : "Stormy",
    }
    return mapping.get(weather_main, "Cloudy")


# ─────────────────────────────────────────────
#  2. BUILD DATASET
# ─────────────────────────────────────────────
def build_dataset(api_key):
    print("\n[1/6] Fetching real weather data from OpenWeatherMap API...")
    print(f"   Fetching current weather for {len(CITIES)} cities...")

    current_rows = []
    forecast_rows = []

    for city in CITIES:
        cw = fetch_current_weather(city, api_key)
        if cw:
            current_rows.append(cw)
            print(f"   ✓ {city:<15} {cw['weather_main']:<15} {cw['temperature']:.1f}°C")
        fc = fetch_forecast(city, api_key)
        forecast_rows.extend(fc)

    print(f"\n   ✓ Current records  : {len(current_rows)}")
    print(f"   ✓ Forecast records : {len(forecast_rows)}")

    # Build training dataframe from forecast (more data)
    if forecast_rows:
        df = pd.DataFrame(forecast_rows)
        df["label"] = df["weather_main"].apply(map_label)
    else:
        # Fallback: use current data only
        df = pd.DataFrame(current_rows)
        df["label"] = df["weather_main"].apply(map_label)

    # Also return current for live prediction display
    current_df = pd.DataFrame(current_rows) if current_rows else pd.DataFrame()
    if not current_df.empty:
        current_df["label"] = current_df["weather_main"].apply(map_label)

    return df, current_df


# ─────────────────────────────────────────────
#  3. TRAIN ML MODELS
# ─────────────────────────────────────────────
def train_models(df):
    print("\n[2/6] Preprocessing & training models...")

    feature_cols = ["temperature", "humidity", "pressure",
                    "wind_speed", "cloud_cover", "visibility", "feels_like"]

    # Drop rows with missing features
    df = df.dropna(subset=feature_cols + ["label"])

    # Remove rare classes
    vc = df["label"].value_counts()
    valid_classes = vc[vc >= 5].index
    df = df[df["label"].isin(valid_classes)]

    le = LabelEncoder()
    df["label_enc"] = le.fit_transform(df["label"])

    X = df[feature_cols]
    y = df["label_enc"]

    print(f"   ✓ Dataset shape   : {df.shape}")
    print(f"   ✓ Classes         : {dict(zip(le.classes_, le.transform(le.classes_)))}")
    print(f"   ✓ Label counts    :\n{df['label'].value_counts().to_string()}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42,
        stratify=y if len(y) > 10 else None
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    models = {
        "Random Forest"      : RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42),
        "Gradient Boosting"  : GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree"      : DecisionTreeClassifier(max_depth=8, random_state=42),
    }

    results = {}
    print("\n   Model Training Results:")
    print("   " + "-"*55)

    for name, model in models.items():
        if name == "Logistic Regression":
            model.fit(X_train_sc, y_train)
            y_pred = model.predict(X_test_sc)
            cv = cross_val_score(model, X_train_sc, y_train, cv=min(5, len(X_train)//2)).mean()
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            cv = cross_val_score(model, X_train, y_train, cv=min(5, len(X_train)//2)).mean()

        acc = accuracy_score(y_test, y_pred)
        results[name] = {
            "model": model, "y_pred": y_pred,
            "accuracy": acc, "cv": cv,
            "cm": confusion_matrix(y_test, y_pred),
        }
        print(f"   ✓ {name:<22} Acc: {acc*100:.2f}%  CV: {cv*100:.2f}%")

    best_name = max(results, key=lambda k: results[k]["accuracy"])
    print(f"\n   ★ Best Model: {best_name} ({results[best_name]['accuracy']*100:.2f}%)")

    return results, le, scaler, feature_cols, df, X_test, y_test, best_name


# ─────────────────────────────────────────────
#  4. LIVE PREDICTIONS ON CURRENT WEATHER
# ─────────────────────────────────────────────
def live_predictions(current_df, best_model, le, scaler, feature_cols, best_name):
    print(f"\n[3/6] Live predictions using {best_name}...")
    print("   " + "-"*65)
    print(f"   {'City':<15} {'Actual':<12} {'Predicted':<12} {'Confidence':<10} {'Temp'}")
    print("   " + "-"*65)

    if current_df.empty:
        print("   No current data available.")
        return

    for _, row in current_df.iterrows():
        try:
            features = [[
                row["temperature"], row["humidity"], row["pressure"],
                row["wind_speed"], row["cloud_cover"], row["visibility"], row["feels_like"]
            ]]
            pred     = best_model.predict(features)[0]
            proba    = best_model.predict_proba(features)[0].max() * 100
            label    = le.inverse_transform([pred])[0]
            actual   = row["label"]
            match    = "✓" if label == actual else "≈"
            print(f"   {row['city']:<15} {actual:<12} {label:<12} {proba:.1f}%{'':<5} {match} {row['temperature']:.1f}°C")
        except Exception as e:
            pass


# ─────────────────────────────────────────────
#  5. VISUALIZATIONS
# ─────────────────────────────────────────────
def generate_plots(results, le, df, current_df, feature_cols, best_name):
    print("\n[4/6] Generating visualizations...")

    plt.style.use("dark_background")
    fig = plt.figure(figsize=(22, 16), facecolor="#0d1117")
    fig.suptitle(
        "Weather Prediction ML Dashboard — Yarlagadda Hitesh Sai\n"
        f"Real Data: OpenWeatherMap API  •  Best Model: {best_name}  •  {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        fontsize=16, fontweight="bold", color="white", y=0.99
    )

    gs   = gridspec.GridSpec(3, 4, figure=fig, hspace=0.5, wspace=0.4)
    CLRS = ["#7c3aed", "#a855f7", "#06b6d4", "#10b981", "#f59e0b", "#ef4444"]

    # 1. Model accuracy
    ax1 = fig.add_subplot(gs[0, 0])
    names  = list(results.keys())
    accs   = [results[n]["accuracy"] * 100 for n in names]
    short  = ["RF", "GB", "LR", "DT"]
    bars   = ax1.bar(short, accs, color=CLRS[:4], width=0.6, edgecolor="none")
    ax1.set_ylim(0, 115)
    ax1.set_title("Model Accuracy", color="white", fontsize=11)
    ax1.set_ylabel("Accuracy (%)", color="#888", fontsize=9)
    ax1.tick_params(colors="#888")
    ax1.set_facecolor("#161b22")
    ax1.spines[:].set_color("#30363d")
    for b, a in zip(bars, accs):
        ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 1,
                 f"{a:.1f}%", ha="center", fontsize=8, color="white", fontweight="bold")

    # 2. CV Scores
    ax2 = fig.add_subplot(gs[0, 1])
    cvs  = [results[n]["cv"] * 100 for n in names]
    ax2.bar(short, cvs, color=[c + "99" for c in CLRS[:4]], width=0.6, edgecolor="none")
    ax2.plot(short, cvs, "o-", color="#f59e0b", linewidth=2, markersize=8, zorder=5)
    ax2.set_ylim(0, 115)
    ax2.set_title("5-Fold CV Scores", color="white", fontsize=11)
    ax2.set_ylabel("CV Score (%)", color="#888", fontsize=9)
    ax2.tick_params(colors="#888")
    ax2.set_facecolor("#161b22")
    ax2.spines[:].set_color("#30363d")

    # 3. Class distribution
    ax3 = fig.add_subplot(gs[0, 2])
    vc = df["label"].value_counts()
    ax3.pie(vc.values, labels=vc.index, autopct="%1.1f%%",
            colors=CLRS[:len(vc)], startangle=90,
            wedgeprops={"edgecolor": "#0d1117", "linewidth": 2},
            textprops={"color": "white", "fontsize": 8})
    ax3.set_title("Weather Distribution\n(API Data)", color="white", fontsize=11)

    # 4. Feature importance (RF)
    ax4 = fig.add_subplot(gs[0, 3])
    rf  = results["Random Forest"]["model"]
    fi  = pd.Series(rf.feature_importances_, index=feature_cols).sort_values()
    ax4.barh(fi.index, fi.values, color=CLRS[:len(fi)], edgecolor="none")
    ax4.set_title("Feature Importance (RF)", color="white", fontsize=11)
    ax4.tick_params(colors="#888", labelsize=8)
    ax4.set_facecolor("#161b22")
    ax4.spines[:].set_color("#30363d")

    # 5. Confusion matrix (best model)
    ax5    = fig.add_subplot(gs[1, 0:2])
    cm     = results[best_name]["cm"]
    labels = le.classes_
    sns.heatmap(cm, annot=True, fmt="d", cmap="RdPu",
                xticklabels=labels, yticklabels=labels,
                ax=ax5, linewidths=0.5, linecolor="#0d1117",
                cbar_kws={"shrink": 0.8})
    ax5.set_title(f"Confusion Matrix — {best_name}", color="white", fontsize=11)
    ax5.tick_params(colors="#888", labelsize=8)
    ax5.set_xlabel("Predicted", color="#888")
    ax5.set_ylabel("Actual", color="#888")

    # 6. Temperature by weather type (from API data)
    ax6 = fig.add_subplot(gs[1, 2:4])
    if "temperature" in df.columns and "label" in df.columns:
        order = df.groupby("label")["temperature"].median().sort_values().index
        clr_map = {l: CLRS[i % len(CLRS)] for i, l in enumerate(order)}
        for lbl in order:
            subset = df[df["label"] == lbl]["temperature"]
            ax6.hist(subset, bins=15, alpha=0.7, label=lbl, color=clr_map[lbl], edgecolor="none")
    ax6.set_title("Temperature Distribution by Weather Type", color="white", fontsize=11)
    ax6.set_xlabel("Temperature (°C)", color="#888")
    ax6.set_ylabel("Count", color="#888")
    ax6.tick_params(colors="#888")
    ax6.set_facecolor("#161b22")
    ax6.spines[:].set_color("#30363d")
    ax6.legend(fontsize=8, framealpha=0.2)

    # 7. Humidity vs Temperature scatter (API data)
    ax7 = fig.add_subplot(gs[2, 0:2])
    unique_labels = df["label"].unique()
    for i, lbl in enumerate(unique_labels):
        subset = df[df["label"] == lbl]
        ax7.scatter(subset["temperature"], subset["humidity"],
                    alpha=0.5, s=20, color=CLRS[i % len(CLRS)], label=lbl)
    ax7.set_title("Humidity vs Temperature (API Data)", color="white", fontsize=11)
    ax7.set_xlabel("Temperature (°C)", color="#888")
    ax7.set_ylabel("Humidity (%)", color="#888")
    ax7.tick_params(colors="#888")
    ax7.set_facecolor("#161b22")
    ax7.spines[:].set_color("#30363d")
    ax7.legend(fontsize=8, framealpha=0.2)

    # 8. Live city predictions bar chart
    ax8 = fig.add_subplot(gs[2, 2:4])
    if not current_df.empty:
        city_names = current_df["city"].tolist()[:10]
        temps      = current_df["temperature"].tolist()[:10]
        hums       = current_df["humidity"].tolist()[:10]
        x          = np.arange(len(city_names))
        w          = 0.35
        ax8.bar(x - w/2, temps, w, label="Temperature (°C)", color="#7c3aed", edgecolor="none")
        ax8.bar(x + w/2, hums,  w, label="Humidity (%)",     color="#06b6d4", edgecolor="none")
        ax8.set_xticks(x)
        ax8.set_xticklabels(city_names, rotation=35, ha="right", fontsize=8, color="#888")
        ax8.set_title("Live City Data (API)", color="white", fontsize=11)
        ax8.set_ylabel("Value", color="#888")
        ax8.tick_params(colors="#888")
        ax8.set_facecolor("#161b22")
        ax8.spines[:].set_color("#30363d")
        ax8.legend(fontsize=8, framealpha=0.2)

    plt.savefig("/home/claude/weather_ml_results.png", dpi=150,
                bbox_inches="tight", facecolor="#0d1117")
    print("   ✓ Saved → weather_ml_results.png")


# ─────────────────────────────────────────────
#  6. SUMMARY REPORT
# ─────────────────────────────────────────────
def print_summary(results, best_name, le, y_test, current_df):
    print("\n[5/6] Classification Report — Best Model:")
    print("   " + "="*55)
    best_pred = results[best_name]["y_pred"]
    report    = classification_report(y_test, best_pred, target_names=le.classes_)
    for line in report.split("\n"):
        print("   " + line)

    if not current_df.empty:
        print("\n[6/6] Live Weather Summary:")
        print("   " + "-"*55)
        for _, row in current_df.iterrows():
            print(f"   {row['city']:<15} {row['label']:<12} "
                  f"T:{row['temperature']:.1f}°C  H:{row['humidity']}%  "
                  f"P:{row['pressure']}hPa  W:{row['wind_speed']:.1f}km/h")


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  WEATHER PREDICTION ML — OpenWeatherMap API")
    print("  Author: Yarlagadda Hitesh Sai")
    print("=" * 60)

    key = API_KEY
    if key == "YOUR_API_KEY_HERE":
        key = input("\n🔑 Enter your OpenWeatherMap API key: ").strip()

    if not key:
        print("✗ No API key provided. Exiting.")
        return

    # Fetch data
    df, current_df = build_dataset(key)

    if df.empty:
        print("✗ Could not fetch data. Check your API key and internet connection.")
        return

    # Train
    results, le, scaler, feature_cols, df, X_test, y_test, best_name = train_models(df)

    # Live predictions
    best_model = results[best_name]["model"]
    live_predictions(current_df, best_model, le, scaler, feature_cols, best_name)

    # Plots
    generate_plots(results, le, df, current_df, feature_cols, best_name)

    # Summary
    print_summary(results, best_name, le, y_test, current_df)

    print("\n" + "="*60)
    print("  ✓ All done! Check weather_ml_results.png")
    print("="*60)


if __name__ == "__main__":
    main()
