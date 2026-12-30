from pathlib import Path
from typing import Literal, Optional

import joblib
import numpy as np
import pandas as pd
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

BASE = Path(__file__).parent
model = joblib.load(BASE / "titanic_model.pkl")
data = pd.read_csv(BASE / "titanic_custom.csv")
FEATURES = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
TYPICAL_FARE = data.groupby("pclass")["fare"].median().to_dict()

mcp = MCPServer("Titanic Survival")


def make_row(pclass, sex, age, sibsp, parch, fare, embarked):
    """Turn passenger details into a one-row table."""
    if pclass not in (1, 2, 3):
        raise ToolError("pclass must be 1, 2 or 3")
    if not 0 < age <= 100:
        raise ToolError("age must be between 0 and 100")
    if sibsp < 0 or parch < 0:
        raise ToolError("sibsp and parch cannot be negative")
    if fare is None:
        fare = TYPICAL_FARE[pclass]
    return pd.DataFrame([[pclass, sex, age, sibsp, parch, fare, embarked]], columns=FEATURES)


def chance(row):
    """Survival probability as a percentage."""
    return round(float(model.predict_proba(row)[0, 1]) * 100, 1)


@mcp.tool()
def predict_survival(pclass: int, sex: Literal["male", "female"], age: float,
                     sibsp: int = 0, parch: int = 0, fare: Optional[float] = None,
                     embarked: Literal["S", "C", "Q"] = "S") -> dict:
    """Predict the survival chance of one passenger."""
    p = chance(make_row(pclass, sex, age, sibsp, parch, fare, embarked))
    return {"survival_chance_percent": p,
            "prediction": "Survived" if p >= 50 else "Did not survive"}


@mcp.tool()
def explain_prediction(pclass: int, sex: Literal["male", "female"], age: float,
                       sibsp: int = 0, parch: int = 0, fare: Optional[float] = None,
                       embarked: Literal["S", "C", "Q"] = "S") -> dict:
    """Show which details raised or lowered the survival chance."""
    row = make_row(pclass, sex, age, sibsp, parch, fare, embarked)
    prep, clf = model.named_steps["prep"], model.named_steps["model"]
    values = prep.transform(row)
    if hasattr(values, "toarray"):
        values = values.toarray()
    effects = {}
    for name, effect in zip(prep.get_feature_names_out(), values[0] * clf.coef_[0]):
        feature = name.split("__")[1]
        if name.startswith("cat"):
            feature = feature.rsplit("_", 1)[0]
        effects[feature] = effects.get(feature, 0) + float(effect)
    ranked = sorted(effects.items(), key=lambda item: abs(item[1]), reverse=True)
    return {"survival_chance_percent": chance(row),
            "factors": [{"feature": f, "effect": round(e, 2),
                         "direction": "raises" if e > 0 else "lowers"} for f, e in ranked]}


@mcp.tool()
def what_if(pclass: int, sex: Literal["male", "female"], age: float,
            change_feature: Literal["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"],
            new_value: str, sibsp: int = 0, parch: int = 0, fare: Optional[float] = None,
            embarked: Literal["S", "C", "Q"] = "S") -> dict:
    """Compare the survival chance before and after changing one detail."""
    before = dict(pclass=pclass, sex=sex, age=age, sibsp=sibsp, parch=parch,
                  fare=fare, embarked=embarked)
    after = dict(before)
    if change_feature in ("pclass", "sibsp", "parch"):
        after[change_feature] = int(new_value)
    elif change_feature in ("age", "fare"):
        after[change_feature] = float(new_value)
    else:
        allowed = {"sex": ("male", "female"), "embarked": ("S", "C", "Q")}[change_feature]
        if new_value not in allowed:
            raise ToolError(f"{change_feature} must be one of {allowed}")
        after[change_feature] = new_value
    if change_feature == "pclass":
        after["fare"] = None  # a new class gets its typical fare
    old, new = chance(make_row(**before)), chance(make_row(**after))
    return {"before_percent": old, "after_percent": new, "difference": round(new - old, 1)}


@mcp.tool()
def batch_predict(csv_path: str) -> dict:
    """Predict for every passenger in a CSV file in the project folder."""
    path = (BASE / csv_path).resolve()
    if path.parent != BASE.resolve() or path.suffix != ".csv":
        raise ToolError("Only CSV files in the project folder are allowed")
    table = pd.read_csv(path)
    missing = [c for c in FEATURES if c not in table.columns]
    if missing:
        raise ToolError(f"Missing columns: {missing}")
    table["survival_chance_percent"] = (model.predict_proba(table[FEATURES])[:, 1] * 100).round(1)
    out = path.with_name(path.stem + "_predictions.csv")
    table.to_csv(out, index=False)
    return {"passengers": len(table),
            "predicted_survivors": int((table["survival_chance_percent"] >= 50).sum()),
            "saved_to": out.name}


@mcp.tool()
def dataset_stats(group_by: Literal["sex", "pclass", "embarked"] = "sex") -> dict:
    """Survival rate (%) for each group in the dataset."""
    rates = data.groupby(group_by)["survived"].mean() * 100
    return {str(k): round(float(v), 1) for k, v in rates.items()}


@mcp.tool()
def model_info() -> dict:
    """Model name and test scores."""
    X, y = data[FEATURES], data["survived"]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    pred = model.predict(X_test)
    return {"model": "Logistic Regression",
            "data": "Synthetic Titanic-style data, 1500 rows",
            "test_accuracy": round(float(accuracy_score(y_test, pred)), 3),
            "test_f1": round(float(f1_score(y_test, pred)), 3)}


def true_chance(table):
    """Survival probability (%) from the rules used to create the dataset."""
    age = table["age"].fillna(30)
    family = table["sibsp"] + table["parch"]
    score = (-1.2 + 2.5 * (table["sex"] == "female") + 1.2 * (table["pclass"] == 1)
             + 0.4 * (table["pclass"] == 2) - 1.0 * (table["pclass"] == 3)
             + 1.3 * (age < 12) - 0.02 * (age - 30)
             - 0.35 * (family - 2).clip(lower=0))
    return 100 / (1 + np.exp(-score))


@mcp.tool()
def truth_check(pclass: int, sex: Literal["male", "female"], age: float,
                sibsp: int = 0, parch: int = 0) -> dict:
    """Compare the model's answer with the true rule that created the data."""
    row = make_row(pclass, sex, age, sibsp, parch, None, "S")
    guess = chance(row)
    truth = round(float(true_chance(row).iloc[0]), 1)
    gap = round(abs(guess - truth), 1)
    all_gaps = abs(model.predict_proba(data[FEATURES])[:, 1] * 100 - true_chance(data))
    verdict = "Reliable" if gap <= 5 else "Use with caution" if gap <= 15 else "Unreliable"
    return {"model_percent": guess, "true_percent": truth, "gap": gap,
            "verdict": verdict, "average_gap_all_passengers": round(float(all_gaps.mean()), 1)}


@mcp.tool()
def improve_chance(pclass: int, sex: Literal["male", "female"], age: float,
                   sibsp: int = 0, parch: int = 0,
                   embarked: Literal["S", "C", "Q"] = "S") -> dict:
    """Find which single changeable detail (class, port, family size) would raise the chance most."""
    base = dict(pclass=pclass, sex=sex, age=age, sibsp=sibsp, parch=parch,
                fare=None, embarked=embarked)
    now = chance(make_row(**base))
    changes = [("pclass", v) for v in (1, 2, 3)] + [("embarked", v) for v in ("S", "C", "Q")]
    changes += [("sibsp", 0), ("parch", 0)]
    options = []
    for feature, value in changes:
        if base[feature] != value:
            new = chance(make_row(**{**base, feature: value}))
            if new > now:
                options.append({"change": f"{feature} to {value}", "new_percent": new,
                                "gain": round(new - now, 1)})
    options.sort(key=lambda o: o["gain"], reverse=True)
    return {"current_percent": now, "best_options": options[:3]}


@mcp.tool()
def lifeboat_simulator(seats: int = 500) -> dict:
    """Compare who gets a lifeboat seat under four different boarding rules."""
    if not 1 <= seats <= len(data):
        raise ToolError(f"seats must be between 1 and {len(data)}")
    people = data.sample(frac=1, random_state=7).reset_index(drop=True)
    child = people["age"] < 12
    score = pd.Series(model.predict_proba(people[FEATURES])[:, 1], index=people.index)
    priority = {"random_order": pd.Series(0, index=people.index),
                "women_and_children_first": ((people["sex"] == "female") | child).astype(int),
                "first_class_first": -people["pclass"],
                "ai_model_picks": score}
    result = {}
    for rule, value in priority.items():
        chosen = people.loc[value.sort_values(ascending=False, kind="stable").index[:seats]]
        result[rule] = {"women_percent": round(float((chosen["sex"] == "female").mean()) * 100, 1),
                        "children": int((chosen["age"] < 12).sum()),
                        "third_class_percent": round(float((chosen["pclass"] == 3).mean()) * 100, 1)}
    return {"seats": seats, "passengers": len(people), "rules": result}


@mcp.tool()
def fairness_audit(group_by: Literal["sex", "pclass"] = "sex") -> dict:
    """Check whether the model treats groups differently, using test data."""
    X, y = data[FEATURES], data["survived"]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    pred = pd.Series(model.predict(X_test), index=X_test.index)
    result = {}
    for group, rows in X_test.groupby(group_by):
        actual, guess = y_test[rows.index], pred[rows.index]
        died, lived = guess[actual == 0], guess[actual == 1]
        result[str(group)] = {
            "passengers": len(rows),
            "actual_survival_percent": round(float(actual.mean()) * 100, 1),
            "predicted_survival_percent": round(float(guess.mean()) * 100, 1),
            "accuracy_percent": round(float((actual == guess).mean()) * 100, 1),
            "survivors_missed_percent": round(float((lived == 0).mean()) * 100, 1),
            "false_hope_percent": round(float((died == 1).mean()) * 100, 1)}
    return result


@mcp.tool()
def similar_passengers(pclass: int, sex: Literal["male", "female"], age: float) -> dict:
    """Show what happened to the most similar passengers in the dataset."""
    make_row(pclass, sex, age, 0, 0, None, "S")  # checks the inputs
    group = data[(data["pclass"] == pclass) & (data["sex"] == sex)].dropna(subset=["age"])
    nearest = group.loc[(group["age"] - age).abs().sort_values(kind="stable").index[:10]]
    return {"compared_with": len(nearest), "survived": int(nearest["survived"].sum()),
            "ages": [int(a) for a in nearest["age"]]}


if __name__ == "__main__":
    mcp.run()
