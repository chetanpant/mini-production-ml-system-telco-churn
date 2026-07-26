
def run_data_quality_checks(data):
    required_columns = [
        "customerID",
        "tenure",
        "Contract",
        "MonthlyCharges",
        "TotalCharges"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in data.columns
    ]

    available_columns = [
        column for column in required_columns
        if column in data.columns
    ]

    missing_values = int(
        data[available_columns].isna().sum().sum()
    )

    duplicate_customer_ids = (
        int(data["customerID"].duplicated().sum())
        if "customerID" in data.columns
        else 0
    )

    invalid_tenure = (
        int((data["tenure"] < 0).sum())
        if "tenure" in data.columns
        else 0
    )

    invalid_monthly_charges = (
        int((data["MonthlyCharges"] < 0).sum())
        if "MonthlyCharges" in data.columns
        else 0
    )

    invalid_total_charges = (
        int((data["TotalCharges"] < 0).sum())
        if "TotalCharges" in data.columns
        else 0
    )

    allowed_contracts = [
        "Month-to-month",
        "One year",
        "Two year"
    ]

    invalid_contract_values = (
        int((~data["Contract"].isin(allowed_contracts)).sum())
        if "Contract" in data.columns
        else 0
    )

    passed = (
        len(missing_columns) == 0
        and missing_values == 0
        and duplicate_customer_ids == 0
        and invalid_tenure == 0
        and invalid_monthly_charges == 0
        and invalid_total_charges == 0
        and invalid_contract_values == 0
    )

    return {
        "status": "PASS" if passed else "FAIL",
        "missing_required_columns": missing_columns,
        "missing_values": missing_values,
        "duplicate_customer_ids": duplicate_customer_ids,
        "invalid_tenure_values": invalid_tenure,
        "invalid_monthly_charges": invalid_monthly_charges,
        "invalid_total_charges": invalid_total_charges,
        "invalid_contract_values": invalid_contract_values
    }


def check_contract_drift(
    reference_data,
    current_data,
    threshold_percentage_points=10
):
    reference_share = (
        reference_data["Contract"] == "Month-to-month"
    ).mean()

    current_share = (
        current_data["Contract"] == "Month-to-month"
    ).mean()

    difference_percentage_points = abs(
        current_share - reference_share
    ) * 100

    drift_detected = (
        difference_percentage_points
        > threshold_percentage_points
    )

    return {
        "reference_month_to_month_percent": round(
            reference_share * 100, 2
        ),
        "current_month_to_month_percent": round(
            current_share * 100, 2
        ),
        "difference_percentage_points": round(
            difference_percentage_points, 2
        ),
        "drift_threshold_percentage_points":
            threshold_percentage_points,
        "drift_detected": bool(drift_detected)
    }
