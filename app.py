
import gradio as gr
import pandas as pd
import joblib
import json
import matplotlib.pyplot as plt
import os

# --------------------------------
# 1. LOAD PROJECT FILES
# --------------------------------

model = joblib.load("salary_pipeline.joblib")

df = pd.read_csv("employee_salary.csv")
df = df.dropna(subset=["experience", "job_role"])

with open("metrics.json", "r") as file:
    metrics = json.load(file)

mae = metrics["mae_inr"]
r2 = metrics["r2_score"]

job_roles = [
    "Software Engineer",
    "Data Analyst",
    "Data Scientist",
    "Web Developer",
    "DevOps Engineer",
    "UI UX Designer",
    "QA Engineer",
    "Cloud Engineer"
]

# --------------------------------
# 2. SALARY PREDICTION
# --------------------------------

def predict_salary(experience, job_role):

    if experience is None:
        return "Please enter years of experience."

    if experience < 0 or experience > 50:
        return "Experience must be between 0 and 50 years."

    if job_role not in job_roles:
        return "Please select a valid job role."

    input_data = pd.DataFrame({
        "experience": [float(experience)],
        "job_role": [job_role]
    })

    prediction = model.predict(input_data)[0]

    return f"₹{prediction:,.2f} per year"


# --------------------------------
# 3. AVERAGE SALARY CHART
# --------------------------------

def create_average_salary_chart():

    average_salary = (
        df.groupby("job_role")["annual_salary_inr"]
        .mean()
        .sort_values(ascending=False)
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    average_salary.plot(
        kind="bar",
        ax=ax,
        color="steelblue",
        edgecolor="black"
    )

    ax.set_title("Average Salary by Job Role")
    ax.set_xlabel("Job Role")
    ax.set_ylabel("Annual Salary (INR)")
    ax.tick_params(axis="x", rotation=35)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    return fig


# --------------------------------
# 4. ACTUAL VS PREDICTED CHART
# --------------------------------

def create_prediction_chart():

    X = df[["experience", "job_role"]]

    actual = df["annual_salary_inr"]
    predicted = model.predict(X)

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.scatter(actual, predicted, alpha=0.6)

    minimum = min(actual.min(), predicted.min())
    maximum = max(actual.max(), predicted.max())

    ax.plot(
        [minimum, maximum],
        [minimum, maximum],
        "--"
    )

    ax.set_title("Actual vs Predicted Salary")
    ax.set_xlabel("Actual Salary (INR)")
    ax.set_ylabel("Predicted Salary (INR)")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    return fig


# --------------------------------
# 5. DASHBOARD DESIGN
# --------------------------------

css = """
.gradio-container {
    max-width: 1150px !important;
    margin: auto !important;
}

#main-title {
    text-align: center;
    color: #174ea6;
}

#predict-button {
    background: #2563eb;
    color: white;
    font-weight: bold;
}
"""

with gr.Blocks(
    theme=gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="indigo"
    ),
    css=css,
    title="SmartSalary AI"
) as demo:

    gr.Markdown("""
    # 💼 SmartSalary AI
    ### Employee Salary Estimation System

    Estimate annual employee salaries using Machine Learning.
    """, elem_id="main-title")

    gr.Markdown("---")

    gr.Markdown("## 👤 Employee Details")

    with gr.Row():

        experience_input = gr.Number(
            label="Years of Experience",
            value=3,
            minimum=0,
            maximum=50
        )

        role_input = gr.Dropdown(
            choices=job_roles,
            value="Software Engineer",
            label="Select Job Role"
        )

    predict_button = gr.Button(
        "🚀 Predict Salary",
        variant="primary",
        elem_id="predict-button"
    )

    salary_output = gr.Textbox(
        label="Predicted Annual Salary",
        interactive=False
    )

    predict_button.click(
        fn=predict_salary,
        inputs=[experience_input, role_input],
        outputs=salary_output
    )

    gr.Markdown("---")
    gr.Markdown("## 📊 Model Performance")

    with gr.Row():

        gr.Number(
            value=mae,
            label="Mean Absolute Error (INR)",
            interactive=False
        )

        gr.Number(
            value=r2,
            label="R² Score",
            interactive=False
        )

    gr.Markdown("---")
    gr.Markdown("## 📈 Salary Analytics")

    with gr.Row():

        gr.Plot(
            value=create_average_salary_chart(),
            label="Average Salary by Job Role"
        )

        gr.Plot(
            value=create_prediction_chart(),
            label="Actual vs Predicted Salary"
        )

    gr.Markdown("""
    ---
    **Disclaimer:** Salary predictions are estimates, not official
    salary offers. This model uses synthetic demonstration data.
    """)


# --------------------------------
# 6. RUN DASHBOARD
# --------------------------------

if __name__ == "__main__":
    demo.launch()
