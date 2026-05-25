import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb
import pickle
import csv
import os


# -----------------------------
# Base path fix
# -----------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")


def path(file_name):
    return os.path.join(DATA_DIR, file_name)


# -----------------------------
# Safe loaders
# -----------------------------

def load_csv_header():
    file_path = path("model_for_com.csv")

    if not os.path.exists(file_path):
        st.error(f"Missing file: {file_path}")
        st.stop()

    with open(file_path, "r") as f:
        return list(csv.reader(f))[0]


def load_pickle(file_name):
    file_path = path(file_name)

    if not os.path.exists(file_path):
        st.error(f"Missing model: {file_path}")
        st.stop()

    with open(file_path, "rb") as f:
        return pickle.load(f)


# -----------------------------
# Core logic
# -----------------------------

def replacement(store_list):
    store = store_list.copy()
    store[0] = 0
    var = 0
    txt_flag = [False, 1]

    i = 0
    while i < len(store):
        if 19 < i < 26:
            if not txt_flag[0]:
                store[i + var] = "@:V" + str(txt_flag[1]) + " fibrinous"

                store.insert(i + var, "#-V" + str(txt_flag[1]) + " Slough")
                store.insert(i + var, "#-V" + str(txt_flag[1]) + " Hypergranulation")
                store.insert(i + var, "#+V" + str(txt_flag[1]) + " re-epithelialisation")
                store.insert(i + var, "#+V" + str(txt_flag[1]) + " Granulation")

                var += 4
                txt_flag[0] = True
                txt_flag[1] += 1
            else:
                txt_flag[0] = False
                if (i + var + 1) < len(store):
                    store.pop(i + var + 1)

        elif i > 0:
            if (i + var) < len(store):
                store[i + var] = ",," + str(store[i + var])

        i += 1

    return store


def verify_p1(data_array, dat1):
    length = 33
    d_list = dat1.to_numpy().tolist()
    outside = 0

    for i in range(length - 1):
        try:
            val = d_list[0][i + 1]

            if val == 0 or pd.isna(val):
                continue

            var = round(((val - float(data_array[0][i])) / val) * 100, 3)

            if var > 150:
                outside += float((1 - float(data_array[2 if var > 250 else 4][i])))
            elif var < -150:
                outside += float((1 - float(data_array[5 if var < -250 else 3][i])))

        except Exception:
            continue

    return outside, (outside > 0.13)


# -----------------------------
# XGBoost data preparation
# -----------------------------

def clean_numeric_frame(X):
    """
    Makes sure all data going into XGBoost is numeric.
    Streamlit text inputs are strings by default, so they must be converted.
    """

    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X)

    X = X.copy()

    # Convert column names to strings to avoid feature name issues
    X.columns = [str(col) for col in X.columns]

    # Convert all values to numeric
    X = X.apply(pd.to_numeric, errors="coerce")

    # Replace invalid values
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(0)

    # XGBoost works safely with float values
    return X.astype(float)


def get_expected_feature_count(clf):
    """
    Gets the number of features expected by the model.
    Works for different XGBoost versions.
    """

    try:
        return int(clf.n_features_in_)
    except Exception:
        pass

    try:
        return int(clf.get_booster().num_features())
    except Exception:
        pass

    return None


def align_features(X, clf):
    """
    Aligns the input DataFrame to the exact structure expected by the XGBoost model.

    Handles:
    - string values from Streamlit
    - missing columns
    - extra columns
    - wrong column order
    - models trained with or without feature names
    """

    X = clean_numeric_frame(X)

    booster = clf.get_booster()
    expected_features = booster.feature_names

    # If the model was trained with named columns
    if expected_features is not None:
        expected_features = [str(col) for col in expected_features]
        X.columns = [str(col) for col in X.columns]

        # If no column names match but the column count is correct,
        # rename columns to match the model's expected names.
        common_cols = set(expected_features).intersection(set(X.columns))

        if len(common_cols) == 0 and X.shape[1] == len(expected_features):
            X.columns = expected_features

        else:
            # Add missing columns as 0
            for col in expected_features:
                if col not in X.columns:
                    X[col] = 0.0

            # Remove extra columns and reorder
            X = X[expected_features]

        return X.astype(float)

    # If the model was trained without feature names, use NumPy array
    expected_count = get_expected_feature_count(clf)

    if expected_count is not None:
        if X.shape[1] < expected_count:
            for i in range(expected_count - X.shape[1]):
                X[f"missing_feature_{i}"] = 0.0

        elif X.shape[1] > expected_count:
            X = X.iloc[:, :expected_count]

    return X.to_numpy(dtype=np.float32)


# -----------------------------
# XGBoost model functions
# -----------------------------

def class1_1(X):
    clf = load_pickle("xgb_class1_1.pkl")
    X_aligned = align_features(X, clf)
    return clf.predict_proba(X_aligned), clf.predict(X_aligned)


def class2_1(X):
    clf = load_pickle("xgb_class2_1.pkl")
    X_aligned = align_features(X, clf)
    return clf.predict_proba(X_aligned), clf.predict(X_aligned)


def VoteClass_1(treatment, Out, out_pred):
    """
    Runs the secondary treatment recommendation models.
    """

    treatment = clean_numeric_frame(treatment)

    # Keep your original slicing logic
    if len(treatment.columns) > 31:
        X_test = treatment.iloc[:, 1:31]
    else:
        X_test = treatment.iloc[:, 1:]

    # Run secondary models
    _, res1 = class1_1(X_test)
    _, res2 = class2_1(X_test)

    # Preserve original treatment row and add secondary prediction results
    dat2 = treatment.iloc[[0]].reset_index(drop=True)
    dat2["class1_result"] = float(res1[0])
    dat2["class2_result"] = float(res2[0])

    # Original logic skips first column
    X_final = dat2.iloc[:, 1:]

    clf = load_pickle("xgb_class3_1.pkl")
    X_final_aligned = align_features(X_final, clf)

    y_pred = clf.predict(X_final_aligned)
    pred_prob = clf.predict_proba(X_final_aligned)

    y_value = int(y_pred[0])

    if y_value == 0:
        res_text = f"atrauman ({round(float(pred_prob[0][0]), 3)}%)"
    else:
        res_text = f"Complex treatment ({round(float(pred_prob[0][1]), 3)}%)"

    outcome = "Healing" if int(Out) == 0 else "Non healing"

    return f"{res_text} | Outcome: {outcome} ({out_pred}%)"


# -----------------------------
# Streamlit UI setup
# -----------------------------

st.set_page_config(page_title="Wound Healing AI", layout="wide")

if "auth" not in st.session_state:
    st.session_state.auth = False

if "post" not in st.session_state:
    st.session_state.post = -2

if "dat1" not in st.session_state:
    st.session_state.dat1 = pd.DataFrame()

if "store" not in st.session_state:
    st.session_state.store = []


# -----------------------------
# Login
# -----------------------------

if not st.session_state.auth:
    st.title("Admin Login")

    with st.form("login"):
        user = st.text_input("Username")
        pas = st.text_input("Password", type="password")

        if st.form_submit_button("Login"):
            if user == "admin" and pas == "password":
                st.session_state.auth = True
                st.rerun()
            else:
                st.error("Invalid credentials")


# -----------------------------
# Main app flow
# -----------------------------

else:
    if st.session_state.post == -2:
        st.title("Data Input Mode")

        if st.button("Manual Input"):
            names = load_csv_header()
            st.session_state.store = replacement(names)
            st.session_state.post = 1
            st.session_state.dat1 = pd.DataFrame()
            st.rerun()

    elif st.session_state.post < len(st.session_state.store):
        idx = st.session_state.post
        prompt = st.session_state.store[idx]

        # Clean label for display
        if prompt.startswith(",,") or prompt.startswith("@:"):
            label = prompt[2:]
        elif prompt.startswith("#-") or prompt.startswith("#+"):
            label = prompt[3:]
        else:
            label = prompt

        st.progress(idx / max(len(st.session_state.store) - 1, 1))
        st.subheader(f"Step {idx}: {label}")

        val = st.text_input("Enter Value", key=f"step_{idx}")

        if st.button("Continue"):

            # Safe numeric conversion
            try:
                if val.strip() == "":
                    num = float("nan")
                else:
                    num = float(val)
            except ValueError:
                st.error("Please enter a numeric value.")
                st.stop()

            names = load_csv_header()

            try:
                offset = int(st.session_state.store[0])
                col_name = names[idx - offset]
            except Exception:
                col_name = label

            new_col = pd.DataFrame({col_name: [num]})
            st.session_state.dat1 = pd.concat(
                [st.session_state.dat1, new_col],
                axis=1
            )

            st.session_state.post += 1
            st.rerun()

    else:
        st.title("Predictive Outcome")

        # Load verification reference data
        try:
            with open(path("model_for_com.csv"), "r") as f:
                ref = np.array(list(csv.reader(f)))[1:, 1:].tolist()

            penalty, failed = verify_p1(ref, clean_numeric_frame(st.session_state.dat1))

            if failed:
                st.warning(f"Deviation detected: {round(penalty, 2)}%")

        except Exception as e:
            st.warning("Verification check could not be completed.")
            st.exception(e)

        if st.button("Run XGBoost Analysis"):
            try:
                # Load main healing/non-healing model
                clf = load_pickle("xgb_class1_3.pkl")

                # Copy and clean collected user data
                treatment_data = st.session_state.dat1.copy()
                treatment_data = clean_numeric_frame(treatment_data)

                # Keep your original idea of skipping first column
                if len(treatment_data.columns) > 1:
                    X = treatment_data.iloc[:, 1:]
                else:
                    X = treatment_data.copy()

                # Align data to the model
                X_input = align_features(X, clf)

                # Main prediction
                y_pred = clf.predict(X_input)
                prob = clf.predict_proba(X_input)

                y_value = int(y_pred[0])
                probability = round(float(prob[0][y_value]), 3)

                # Treatment recommendation prediction
                report = VoteClass_1(
                    treatment_data,
                    y_value,
                    probability
                )

                st.success(report)

            except Exception as e:
                st.error("XGBoost prediction failed.")
                st.exception(e)

        if st.button("Reset"):
            st.session_state.post = -2
            st.session_state.dat1 = pd.DataFrame()
            st.session_state.store = []
            st.rerun()