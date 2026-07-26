
import numpy as np
import pandas as pd


SERVICE_COLUMNS = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies"
]


def create_features(df):
    data = df.copy()

    # 1. Number of services used
    data["TotalServices"] = sum(
        (data[column] == "Yes").astype(int)
        for column in SERVICE_COLUMNS
    )

    data["TotalServices"] += (
        data["InternetService"] != "No"
    ).astype(int)

    # 2. Historical average monthly spending
    data["AverageMonthlySpend"] = np.where(
        data["tenure"] > 0,
        data["TotalCharges"] / data["tenure"],
        0
    )

    # 3. Customer tenure group
    data["TenureGroup"] = pd.cut(
        data["tenure"],
        bins=[-1, 12, 36, np.inf],
        labels=["New", "Established", "LongTerm"]
    )

    # 4. Internet customer without security or technical support
    data["SupportGap"] = (
        (data["InternetService"] != "No") &
        (data["OnlineSecurity"] != "Yes") &
        (data["TechSupport"] != "Yes")
    ).astype(int)

    # 5. Interaction between contract and payment method
    data["MonthToMonthElectronicCheck"] = (
        (data["Contract"] == "Month-to-month") &
        (data["PaymentMethod"] == "Electronic check")
    ).astype(int)

    return data
