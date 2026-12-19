from flask import Flask, render_template, request
import pandas as pd
import pickle
import os

app = Flask(__name__)

# =====================================================
# 1. FIND PROJECT FOLDER
# =====================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

csv_path = os.path.join(
    BASE_DIR,
    "chocolate_factoryy_dataset.csv"
)

model_path = os.path.join(
    BASE_DIR,
    "model.pkl"
)

columns_path = os.path.join(
    BASE_DIR,
    "columns.pkl"
)


# =====================================================
# 2. LOAD DATASET
# =====================================================

df = pd.read_csv(csv_path)

print("Dataset loaded successfully!")
print("Number of machines:", len(df))


# =====================================================
# 3. LOAD AI MODEL
# =====================================================

model = pickle.load(
    open(model_path, "rb")
)

columns = pickle.load(
    open(columns_path, "rb")
)

print("AI model loaded successfully!")


# =====================================================
# 4. AI PREDICTION
# =====================================================

def predict_machine(row):

    data = {}

    # Create all required model columns
    for column in columns:
        data[column] = 0

    # Numerical inputs
    data["Temperature_C"] = float(
        row["Temperature_C"]
    )

    data["Vibration_mm_s"] = float(
        row["Vibration_mm_s"]
    )

    data["Motor_Current_A"] = float(
        row["Motor_Current_A"]
    )

    data["Pressure_bar"] = float(
        row["Pressure_bar"]
    )

    data["Speed_RPM"] = float(
        row["Speed_RPM"]
    )

    data["Production_Hours"] = float(
        row["Production_Hours"]
    )

    data["Product_Output_Kg"] = float(
        row["Product_Output_Kg"]
    )

    data["Power_Consumption_kWh"] = float(
        row["Power_Consumption_kWh"]
    )

    data["Maintenance_Hours_Ago"] = float(
        row["Maintenance_Hours_Ago"]
    )

    data["Machine_Age_Years"] = float(
        row["Machine_Age_Years"]
    )

    data["Failure_History"] = float(
        row["Failure_History"]
    )

    data["Availability_Percent"] = float(
        row["Availability_Percent"]
    )

    input_data = pd.DataFrame(
        [data],
        columns=columns
    )

    prediction = model.predict(
        input_data
    )[0]

    if prediction == 1:
        return "Maintenance Required"
    else:
        return "No Maintenance Required"


# =====================================================
# 5. PRIORITY CALCULATION
# =====================================================

def calculate_priority(row, prediction):

    score = 0

    # AI prediction
    if prediction == "Maintenance Required":
        score += 40

    # Risk
    risk = str(
        row["Risk_Level"]
    ).lower()

    if risk == "critical":
        score += 35

    elif risk == "high":
        score += 25

    elif risk == "medium":
        score += 15

    else:
        score += 5

    # Operation criticality
    criticality = str(
        row["Operation_Criticality"]
    ).lower()

    if criticality == "critical":
        score += 20

    elif criticality == "high":
        score += 15

    else:
        score += 8

    # Maintenance recency
    hours = float(
        row["Maintenance_Hours_Ago"]
    )

    if hours >= 180:
        score += 20

    elif hours >= 120:
        score += 15

    elif hours >= 60:
        score += 10

    else:
        score += 3

    # Availability
    availability = float(
        row["Availability_Percent"]
    )

    if availability < 70:
        score += 15

    elif availability < 85:
        score += 10

    else:
        score += 3

    # Priority level
    if score >= 80:
        priority = "CRITICAL"

    elif score >= 60:
        priority = "HIGH"

    elif score >= 40:
        priority = "MEDIUM"

    else:
        priority = "LOW"

    return score, priority


# =====================================================
# 6. PROCESS ALL MACHINES
# =====================================================

def process_data(dataframe):

    machines = []

    for _, row in dataframe.iterrows():

        prediction = predict_machine(row)

        score, priority = calculate_priority(
            row,
            prediction
        )

        machine = {

            "machine_id":
                row["Machine_ID"],

            "machine_name":
                row["Machine_Name"],

            "risk":
                row["Risk_Level"],

            "criticality":
                row["Operation_Criticality"],

            "availability":
                row["Availability_Percent"],

            "maintenance_hours":
                row["Maintenance_Hours_Ago"],

            "prediction":
                prediction,

            "priority":
                priority,

            "score":
                score,

            "required_part":
                row.get(
                    "Required_Part",
                    "Not specified"
                ),

            "spare_available":
                row.get(
                    "Spare_Part_Available",
                    "Unknown"
                )
        }

        machines.append(machine)

    # Highest priority first
    machines.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    return machines


# =====================================================
# 7. HOME PAGE
# =====================================================

@app.route("/")
def home():

    machines = process_data(df)

    return render_template(
        "index.html",
        machines=machines
    )


# =====================================================
# 8. SEARCH
# =====================================================

@app.route("/search")
def search():

    query = request.args.get(
        "query",
        ""
    ).lower().strip()

    if query == "":

        filtered = df

    else:

        filtered = df[
            df["Machine_ID"]
            .astype(str)
            .str.lower()
            .str.contains(
                query,
                na=False
            )
            |
            df["Machine_Name"]
            .astype(str)
            .str.lower()
            .str.contains(
                query,
                na=False
            )
        ]

    machines = process_data(filtered)

    return render_template(
        "index.html",
        machines=machines,
        search_query=query
    )


# =====================================================
# 9. START SERVER
# =====================================================

if __name__ == "__main__":

    app.run(
        debug=True
    )
